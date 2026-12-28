from legroom import CacheFinding, audit_cache


def test_native_output_audit_respects_message_type_and_redacts_values():
    report = audit_cache([
        {"type": "function_call_output", "output": "é req-deadbeef"},
        {"type": "function_call_output", "output": [{"type": "input_text", "text": "req-12345678"}]},
        {"output": "req-deadbeef"},
    ])
    assert report.findings == (
        CacheFinding(0, None, "hex_prefix", 2, 1),
        CacheFinding(1, 0, "hex_prefix", 0, 1),
    )
    assert "deadbeef" not in repr(report)
