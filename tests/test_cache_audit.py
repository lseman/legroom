import json
import sys
from copy import deepcopy
from io import StringIO

import pytest

from legroom import CacheFinding, audit_cache
from legroom.integration.cli import main
from legroom.runtime.pipeline import CacheAligner


def test_audit_redacts_and_groups_by_text_block():
    messages = [
        {"content": "é req-ABCDEF12 req-1234abcd /tmp/app.pid4321"},
        {"content": [{"image_url": "req-12345678"}, {"text": "2026-01-01T00:00:00Z"}]},
        {"tool_calls": []},
    ]
    original = deepcopy(messages)
    report = audit_cache(messages)
    assert report.findings == (
        CacheFinding(0, None, "hex_prefix", 2, 2),
        CacheFinding(0, None, "pid", 36, 1),
        CacheFinding(1, 1, "timestamp", 0, 1),
    )
    assert report.shared_prefix_messages is None
    assert "ABCDEF12" not in repr(report)
    assert messages == original


def test_audit_prefix_includes_opaque_fields_and_json_types():
    old = [{"content": "req-deadbeef"}, {"tool_calls": [{"value": 1}]}]
    new = [old[0], {"tool_calls": [{"value": True}]}]
    assert audit_cache(new, previous=old).shared_prefix_messages == 1
    assert audit_cache([*old, {}], previous=old).shared_prefix_messages == 2
    assert audit_cache(old, previous=[]).shared_prefix_messages == 0
    assert audit_cache([], previous=old).previous_message_count == 2


def test_alignment_only_replaces_scoped_ids_and_complete_pid_suffixes():
    text = "req-abcd1234 deadbeef 12345678 .pid .pid3456 session:1234ABCD"
    aligner = CacheAligner()
    messages = [{"content": text}, {"tool_calls": []}]
    assert aligner.apply(messages) == [
        {"content": "req-[HEXPREF] deadbeef 12345678 .pid [PID] session:[HEXPREF]"},
        {"tool_calls": []},
    ]
    assert aligner.get_metrics()["detected"] == 2
    assert messages[0]["content"] == text
    assert CacheAligner(enabled=False).apply(messages) == messages


def test_audit_and_alignment_agree_on_overlapping_patterns():
    text = "req-550E8400-E29B-41D4-A716-446655440000 " + "a" * 32 + " 1700000000"
    messages = [{"content": text}]
    assert [item.kind for item in audit_cache(messages).findings] == ["uuid", "hex_id", "epoch"]
    assert CacheAligner().apply(messages)[0]["content"] == "req-[UUID] [HEXID] [EPOCH]"


def test_cli_comparison(tmp_path, monkeypatch, capsys):
    previous = tmp_path / "old.json"
    previous.write_text('[{"content":"old"}]')
    monkeypatch.setattr(sys, "argv", ["legroom", "audit-cache", "--previous", str(previous)])
    monkeypatch.setattr(sys, "stdin", StringIO('[{"content":"new req-deadbeef"}]'))
    main()
    output = capsys.readouterr().out
    assert "deadbeef" not in output
    assert json.loads(output)["shared_prefix_messages"] == 0


@pytest.mark.parametrize("raw", ["null", "{}", "[1]", '[{"secret":0,"secret":1}]'])
def test_cli_rejects_invalid_messages_without_echoing_input(raw, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["legroom", "audit-cache"])
    monkeypatch.setattr(sys, "stdin", StringIO(raw))
    with pytest.raises(SystemExit, match="2"):
        main()
    captured = capsys.readouterr()
    assert not captured.out
    assert "secret" not in captured.err
