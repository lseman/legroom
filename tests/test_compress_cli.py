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


def test_cli_compress_output_shape(monkeypatch, capsys):
    _input(monkeypatch, [{"role": "user", "content": "Hello"}])
    monkeypatch.setattr(sys, "argv", ["legroom", "compress"])
    main()
    output = json.loads(capsys.readouterr().out)
    assert set(output) == {
        "messages", "tokens_before", "tokens_after", "tokens_saved",
        "transforms_applied", "warnings",
    }


def test_cli_requires_an_explicit_subcommand(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["legroom"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "command" in capsys.readouterr().err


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


@pytest.mark.parametrize('raw', [
    '[{"role":"user","content":"first","content":"second"}]',
    '[{"role":"user","content":"query","metadata":{"key":1,"key":2}}]',
    '[{"role":"user","content":"query","metadata":NaN}]',
    '[{"role":"user","content":"query","metadata":Infinity}]',
    '[{"role":"user","content":"query","metadata":1e999}]',
])
def test_ambiguous_conversation_json_fails_before_compression_or_output(tmp_path, monkeypatch, capsys, raw):
    import importlib

    module = importlib.import_module('legroom.runtime.compress')

    def unexpected(*args, **kwargs):
        pytest.fail('invalid conversation JSON must not enter compression')

    monkeypatch.setattr(module, 'compress', unexpected)
    monkeypatch.setattr(sys, 'stdin', StringIO(raw))
    output = tmp_path / 'result.json'
    output.write_text('Existing exact artifact.')
    with pytest.raises(SystemExit) as error:
        compress_stdin(output_file=str(output))
    assert error.value.code == 1
    assert output.read_text() == 'Existing exact artifact.'
    captured = capsys.readouterr()
    assert captured.out == ''
    assert 'Error:' in captured.err and 'Traceback' not in captured.err


@pytest.mark.parametrize('failure', ['missing_input', 'invalid_utf8', 'write_failure'])
def test_compression_cli_io_errors_are_clean_and_preserve_output(tmp_path, monkeypatch, capsys, failure):
    import legroom.integration.cli as module

    source = tmp_path / 'source.json'
    if failure == 'invalid_utf8':
        source.write_bytes(b'\xff')
    elif failure == 'write_failure':
        source.write_text('[{"role":"user","content":"query"}]')

        def fail(*args, **kwargs):
            raise OSError('Simulated replacement failure')

        monkeypatch.setattr(module.os, 'replace', fail)
    output = tmp_path / 'result.json'
    output.write_text('Existing exact artifact.')
    with pytest.raises(SystemExit) as error:
        compress_stdin(input_file=str(source), output_file=str(output))
    assert error.value.code == 1
    assert output.read_text() == 'Existing exact artifact.'
    assert list(tmp_path.glob('.legroom-*.tmp')) == []
    captured = capsys.readouterr()
    assert captured.out == ''
    assert 'Error:' in captured.err and 'Traceback' not in captured.err


def test_json_looking_literal_text_remains_valid_conversation_content(monkeypatch, capsys):
    literal = 'NaN Infinity and {"key":1,"key":2} are quoted source evidence.'
    _input(monkeypatch, [{'role': 'user', 'content': literal}])
    compress_stdin()
    result = json.loads(capsys.readouterr().out)
    assert result['messages'] == [{'role': 'user', 'content': literal}]


def test_proxy_cli_maps_cache_and_compression_options(monkeypatch, tmp_path):
    from legroom.integration import cli

    options = {}
    monkeypatch.setattr(cli, "run_proxy", lambda **kwargs: options.update(kwargs))
    path = tmp_path / "savings.db"
    monkeypatch.setattr(sys, "argv", [
        "legroom", "proxy", "--no-compress", "--provider-cache", "explicit",
        "--prompt-cache-key", "project", "--prompt-cache-ttl", "24h",
        "--savings-db", str(path),
    ])
    main()
    assert options["compress_context"] is False
    assert options["provider_cache_mode"] == "explicit"
    assert options["provider_cache_key"] == "project"
    assert options["provider_cache_ttl"] == "24h"
    assert options["savings_db"] == path
