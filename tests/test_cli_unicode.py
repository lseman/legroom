import json
import sys
from io import StringIO

import pytest

from legroom.integration.cli import main


@pytest.mark.parametrize("args", [["compress"], ["audit-cache"], ["expand", "--message-index", "0"]])
@pytest.mark.parametrize("message", [
    {"content": "\ud800"},
    {"content": "a" * 60 + "\udfff"},
    {"content": "ok", "metadata": [{"\ud800": "value"}]},
])
def test_invalid_unicode_is_a_cli_input_error(args, message, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["legroom", *args])
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps([message])))
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code in (1, 2)
    captured = capsys.readouterr()
    assert not captured.out
    assert "error" in captured.err.lower()


def test_unicode_pairs_and_literal_escapes_survive_selection(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["legroom", "expand", "--message-index", "0"])
    text = "😀 " + r"\ud800"
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps([{"content": text}])))
    main()
    assert capsys.readouterr().out == text
