"""CLI budget handling and JSON input/output contracts."""

import json
import sys
from io import StringIO

import pytest

from legroom.integration.cli import compress_stdin, main


def _input(monkeypatch, messages):
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps(messages)))


def test_cli_budget_reaches_target_and_preserves_query_record(monkeypatch, capsys):
    messages = [
        {"role": "assistant", "content": "\n".join(
            f"Background observation {index} describes the archived experiment and measured outcomes."
            for index in range(2000)
        )},
        {"role": "user", "content": "What did observation 1999 describe?"},
    ]
    _input(monkeypatch, messages)
    monkeypatch.setattr(sys, "argv", ["legroom", "compress", "--budget", "200", "--no-ccr"])
    main()
    output = json.loads(capsys.readouterr().out)
    assert output["budget"] == 200
    assert output["budget_met"] is True
    assert output["tokens_after"] <= 200
    assert "Background observation 1999 describes the archived experiment and measured outcomes." in output["messages"][0]["content"]
    assert output["messages"][-1] == messages[-1]
    assert len(output["metadata"]["budget_attempts"]) <= 3


def test_cli_reports_unmet_budget_with_exact_protected_messages(monkeypatch, capsys):
    messages = [{"role": "system", "content": "Never discard this deployment policy. " * 100}]
    _input(monkeypatch, messages)
    compress_stdin(target_budget=10)
    output = json.loads(capsys.readouterr().out)
    assert output["messages"] == messages
    assert output["budget_met"] is False
    assert "budget unmet" in output["warnings"][-1]


def test_cli_default_command_uses_legacy_output_shape(monkeypatch, capsys):
    _input(monkeypatch, [{"role": "user", "content": "Hello"}])
    monkeypatch.setattr(sys, "argv", ["legroom"])
    main()
    output = json.loads(capsys.readouterr().out)
    assert set(output) == {
        "messages", "tokens_before", "tokens_after", "tokens_saved",
        "transforms_applied", "warnings",
    }


def test_cli_budget_file_output_and_iteration_limit(tmp_path, monkeypatch):
    messages = [{"role": "system", "content": "policy " * 100}]
    source = tmp_path / "source.json"
    target = tmp_path / "result.json"
    source.write_text(json.dumps(messages))
    monkeypatch.setattr(sys, "argv", [
        "legroom", "compress", str(source), "-o", str(target),
        "--target-budget", "10", "--min-budget", "20", "--max-iterations", "1",
    ])
    main()
    output = json.loads(target.read_text())
    assert output["budget"] == 20
    assert output["budget_met"] is False
    assert output["metadata"]["iterations"] == 1


@pytest.mark.parametrize("value", [{}, ["not a message"], 17, None])
def test_cli_rejects_invalid_message_shapes(monkeypatch, capsys, value):
    _input(monkeypatch, value)
    with pytest.raises(SystemExit, match="1"):
        compress_stdin()
    captured = capsys.readouterr()
    assert not captured.out
    assert "JSON array of message objects" in captured.err


@pytest.mark.parametrize("options", [
    {"target_budget": 0}, {"target_budget": -1},
    {"target_budget": 10, "min_budget": 0},
    {"target_budget": 10, "max_iterations": 0},
])
def test_cli_budget_errors_have_clean_stderr(monkeypatch, capsys, options):
    _input(monkeypatch, [])
    with pytest.raises(SystemExit, match="1"):
        compress_stdin(**options)
    captured = capsys.readouterr()
    assert not captured.out
    assert "Error:" in captured.err
    assert "Traceback" not in captured.err


def test_proxy_cli_passes_budget_settings(monkeypatch):
    from legroom.integration import cli

    calls = []
    monkeypatch.setattr(cli, "run_proxy", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", [
        "legroom", "proxy", "--budget", "8000", "--max-iterations", "5", "--budget-policy", "reject",
        "--compression-concurrency", "3", "--compression-timeout", "2.5",
    ])
    main()
    assert calls[0]["target_budget"] == 8000
    assert calls[0]["budget_max_iterations"] == 5
    assert calls[0]["budget_policy"] == "reject"
    assert calls[0]["max_compression_concurrency"] == 3
    assert calls[0]["compression_timeout"] == 2.5
