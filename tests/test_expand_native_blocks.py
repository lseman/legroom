import json

import pytest

from legroom.integration.cli import expand_stdin


def test_expand_native_output_text_block(tmp_path):
    source = tmp_path / "messages.json"
    dest = tmp_path / "result"
    source.write_text(json.dumps([{"type": "function_call_output", "output": [
        {"type": "input_image", "text": "opaque"},
        {"type": "input_text", "text": "é\r\nend"},
    ]}]))
    expand_stdin(str(source), str(dest), message_index=0, block_index=1)
    assert dest.read_bytes() == "é\r\nend".encode()
    with pytest.raises(SystemExit, match="1"):
        expand_stdin(str(source), str(dest), message_index=0, block_index=0)
    assert dest.read_bytes() == "é\r\nend".encode()
