"""Tests for Read Lifecycle — stale/superseded Read compression."""

import json

from legroom import (
    CompressConfig,
    ReadLifecycleConfig,
    classify_reads,
    compress,
)

# ---------------------------------------------------------------------------
# OpenAI format tests
# ---------------------------------------------------------------------------


def test_read_lifecycle_stale_read():
    """A Read followed by an Edit should be classified as STALE."""
    messages = [
        {"role": "assistant", "content": "Let me read the file."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,  # Simulated file content
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Now I'll edit the file."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_edit_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps({"file_path": "src/main.py", "old_text": "old", "new_text": "new"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tool_edit_1", "content": "File edited."},
    ]

    config = ReadLifecycleConfig()
    result = classify_reads(messages, config)

    assert result.reads_total == 1
    assert result.reads_stale == 1
    assert result.reads_fresh == 0
    # The stale read should be replaced with a marker
    tool_msg = result.messages[2]
    assert "stale" in tool_msg["content"].lower()


def test_read_lifecycle_superseded_read():
    """A Read followed by a later full Read of the same file should be SUPERSEDED."""
    messages = [
        {"role": "assistant", "content": "Reading file first."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Reading file again."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_2",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "y" * 200,
            "tool_call_id": "tool_read_2",
        },
    ]

    config = ReadLifecycleConfig()
    result = classify_reads(messages, config)

    assert result.reads_total == 2
    assert result.reads_superseded == 1
    assert result.reads_fresh == 1


def test_read_lifecycle_fresh_read():
    """A Read with no subsequent Edit or re-Read should be FRESH."""
    messages = [
        {"role": "assistant", "content": "Let me read the file."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "File read, now processing."},
    ]

    config = ReadLifecycleConfig()
    result = classify_reads(messages, config)

    assert result.reads_total == 1
    assert result.reads_fresh == 1


def test_read_lifecycle_disabled():
    """When disabled, messages should pass through unchanged."""
    messages = [
        {"role": "assistant", "content": "Reading."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Editing."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_edit_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "edit_result",
            "tool_call_id": "tool_edit_1",
        },
    ]

    config = ReadLifecycleConfig(enabled=False)
    result = classify_reads(messages, config)

    assert result.reads_total == 0
    assert result.messages == messages


def test_read_lifecycle_min_size():
    """Tiny Read outputs should not be replaced."""
    messages = [
        {"role": "assistant", "content": "Reading."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "tiny",  # Only 4 bytes
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Editing."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_edit_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "edit_result",
            "tool_call_id": "tool_edit_1",
        },
    ]

    config = ReadLifecycleConfig(min_size_bytes=50)
    result = classify_reads(messages, config)

    assert result.reads_total == 1
    assert result.reads_stale == 1
    # But the content should NOT be replaced (too small)
    assert result.messages[2]["content"] == "tiny"


# ---------------------------------------------------------------------------
# Anthropic format tests
# ---------------------------------------------------------------------------


def test_read_lifecycle_anthropic_format():
    """Read lifecycle should work with Anthropic content blocks."""
    messages = [
        {"role": "assistant", "content": "Reading."},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tool_read_1",
                    "name": "Read",
                    "input": {"file_path": "src/main.py"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_read_1",
                    "content": "x" * 200,
                }
            ],
        },
        {"role": "assistant", "content": "Editing."},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tool_edit_1",
                    "name": "Edit",
                    "input": {"file_path": "src/main.py"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_edit_1",
                    "content": "edit_result",
                }
            ],
        },
    ]

    config = ReadLifecycleConfig()
    result = classify_reads(messages, config)

    assert result.reads_total == 1
    assert result.reads_stale == 1
    # The stale read's content block should be replaced
    tool_result = result.messages[2]["content"][0]
    assert "stale" in tool_result["content"].lower()


# ---------------------------------------------------------------------------
# Partial read coverage tests
# ---------------------------------------------------------------------------


def test_read_lifecycle_partial_read_not_superseded():
    """A partial read should NOT be superseded by a different partial read."""
    messages = [
        {"role": "assistant", "content": "Reading lines 1-100."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py", "offset": 0, "limit": 100}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Reading lines 50-150."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_2",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py", "offset": 50, "limit": 100}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "y" * 200,
            "tool_call_id": "tool_read_2",
        },
    ]

    config = ReadLifecycleConfig()
    result = classify_reads(messages, config)

    # First read is NOT superseded because the second read doesn't fully cover it
    assert result.reads_total == 2
    assert result.reads_fresh == 2  # Neither is stale, and first is not fully covered


def test_read_lifecycle_partial_read_superseded():
    """A partial read should be superseded by a full-file read."""
    messages = [
        {"role": "assistant", "content": "Reading lines 1-100."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py", "offset": 0, "limit": 100}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Reading entire file."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_2",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),  # No offset/limit = full file
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "y" * 200,
            "tool_call_id": "tool_read_2",
        },
    ]

    config = ReadLifecycleConfig()
    result = classify_reads(messages, config)

    assert result.reads_total == 2
    assert result.reads_superseded == 1  # First read fully covered by second
    assert result.reads_fresh == 1


# ---------------------------------------------------------------------------
# Pipeline integration tests
# ---------------------------------------------------------------------------


def test_read_lifecycle_in_pipeline():
    """Read Lifecycle should integrate with the full pipeline."""
    messages = [
        {"role": "assistant", "content": "Reading."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": json.dumps([{"id": i} for i in range(50)], indent=2),
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Editing."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_edit_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "ok",
            "tool_call_id": "tool_edit_1",
        },
        {"role": "user", "content": "Recent message"},
    ]

    result = compress(messages, model="gpt-4o", config=CompressConfig(protect_recent=1))
    assert result.tokens_saved >= 0


def test_read_lifecycle_disabled_in_pipeline():
    """read_lifecycle_enabled=False should skip the phase."""
    messages = [
        {"role": "assistant", "content": "Reading."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Editing."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_edit_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "ok",
            "tool_call_id": "tool_edit_1",
        },
    ]

    result = compress(
        messages,
        model="gpt-4o",
        config=CompressConfig(read_lifecycle_enabled=False),
    )
    assert "read_lifecycle" not in result.transforms_applied


def test_read_lifecycle_compress_stale_false():
    """compress_stale=False prevents stale classification and replacement."""
    messages = [
        {"role": "assistant", "content": "Reading."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Editing."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_edit_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "ok",
            "tool_call_id": "tool_edit_1",
        },
    ]

    config = ReadLifecycleConfig(compress_stale=False)
    result = classify_reads(messages, config)

    # When compress_stale=False, no stale classification happens
    assert result.reads_total == 1
    assert result.reads_fresh == 1
    # Content should NOT be replaced
    assert result.messages[2]["content"] == "x" * 200


def test_read_lifecycle_compress_superseded_false():
    """compress_superseded=False prevents superseded classification."""
    messages = [
        {"role": "assistant", "content": "Reading."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "x" * 200,
            "tool_call_id": "tool_read_1",
        },
        {"role": "assistant", "content": "Reading again."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_read_2",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/main.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "y" * 200,
            "tool_call_id": "tool_read_2",
        },
    ]

    config = ReadLifecycleConfig(compress_superseded=False)
    result = classify_reads(messages, config)

    # When compress_superseded=False, no superseded classification happens
    assert result.reads_total == 2
    assert result.reads_fresh == 2
    # Neither read should be replaced
    assert result.messages[2]["content"] == "x" * 200


def test_malformed_tool_metadata_does_not_disable_valid_fresh_read_protection():
    malformed = [
        3,
        {'id': 'bad', 'function': None},
        {'id': 'bad', 'function': {'name': 'Read', 'arguments': '[]'}},
        {'id': 'bad', 'function': {'name': 'Read', 'arguments': '{"file_path":["bad"]}'}},
        {'id': 'bad', 'function': {'name': 'Read', 'arguments': '{"file_path":"bad","offset":"unknown"}'}},
        {'id': 'bad', 'function': {'name': 'Read', 'arguments': '{"file_path":"bad","limit":false}'}},
        {'id': [], 'function': {'name': 'Read', 'arguments': '{}'}},
    ]
    payload = 'Fresh source must remain byte exact.\n' * 50
    for bad in malformed:
        messages = [
            {'role': 'assistant', 'tool_calls': bad if isinstance(bad, int) else [bad]},
            {'role': 'assistant', 'tool_calls': [{'id': 'good', 'function': {'name': 'Read', 'arguments': '{"file_path":"source.py"}'}}]},
            {'role': 'tool', 'tool_call_id': 'good', 'content': payload},
            {'role': 'user', 'content': 'Continue.'},
        ]
        classified = classify_reads(messages, ReadLifecycleConfig(protect_recent=0))
        assert classified.reads_fresh == 1
        assert 'good' in classified.fresh_tool_call_ids
        result = compress(messages, config=CompressConfig(protect_recent=0, ccr_enabled=False))
        assert result.messages[2]['content'] == payload
        assert next(p for p in result.metadata['phase_reports'] if p['name'] == 'read_lifecycle')['status'] != 'failed'


def test_native_responses_read_lifecycle_retrieval_and_fresh_protection():
    from legroom.ccr.compression_store import CompressionStore
    from legroom.ccr.tool_injection import CCRToolInjector
    from legroom.runtime.pipeline import (
        _restore_read_results,
        _snapshot_read_results,
    )

    old_source = 'Previous exact source with literal spaces  and tabs\t.\n' * 40
    current_source = 'Current exact source with literal spaces  and tabs\t.\n' * 40
    messages = [
        {'type': 'function_call', 'call_id': 'read_old', 'name': 'Read', 'arguments': '{"file_path":"source.py"}'},
        {'type': 'function_call_output', 'call_id': 'read_old', 'output': old_source},
        {'type': 'function_call', 'call_id': 'read_new', 'name': 'Read', 'arguments': '{"file_path":"source.py"}'},
        {'type': 'function_call_output', 'call_id': 'read_new', 'output': current_source},
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Continue.'}]},
    ]
    store = CompressionStore()
    result = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1), store)
    assert result.reads_superseded == result.reads_fresh == 1
    assert result.fresh_tool_call_ids == {'read_new'}
    assert result.messages[0] == messages[0]
    assert result.messages[2:] == messages[2:]
    assert 'content' not in result.messages[1] and 'role' not in result.messages[1]
    assert len(result.ccr_hashes) == 1
    assert store.retrieve(result.ccr_hashes[0]) == old_source
    assert CCRToolInjector().scan_for_markers(result.messages, store=store) == result.ccr_hashes
    snapshots = _snapshot_read_results(result.messages, result.fresh_tool_call_ids)
    candidate = [*result.messages[:3], {**messages[3], 'output': 'corrupted'}, messages[4]]
    assert _restore_read_results(candidate, snapshots)[3] == messages[3]
    pipeline = compress(messages, config=CompressConfig(
        protect_recent=0, compress_enabled=False, min_read_lifecycle_bytes=1,
    ), compression_store=store)
    outputs = {message['call_id']: message for message in pipeline.messages if message.get('type') == 'function_call_output'}
    assert outputs['read_new'] == messages[3]
    assert 'Retrieve original:' in outputs['read_old']['output']
    assert 'role' not in outputs['read_old'] and 'content' not in outputs['read_old']
    assert pipeline.tokens_saved > 0
    assert 'ccr_tool_injection' in pipeline.transforms_applied


def test_explicit_failed_reads_and_edits_do_not_invalidate_usable_source():
    source = 'Usable exact source with quoted whitespace  and tabs\t.\n' * 40
    for operation in ('Read', 'Edit'):
        for protocol in ('chat', 'responses', 'anthropic'):
            if protocol == 'chat':
                def call(identifier, name):
                    return {'role': 'assistant', 'tool_calls': [{'id': identifier, 'function': {
                        'name': name, 'arguments': '{"file_path":"source.py"}',
                    }}]}

                def result(identifier, text, failed=False):
                    return {'role': 'tool', 'tool_call_id': identifier, 'content': text, 'is_error': failed}
            elif protocol == 'responses':
                def call(identifier, name):
                    return {'type': 'function_call', 'call_id': identifier, 'name': name, 'arguments': '{"file_path":"source.py"}'}

                def result(identifier, text, failed=False):
                    return {'type': 'function_call_output', 'call_id': identifier, 'output': text, 'is_error': failed}
            else:
                def call(identifier, name):
                    return {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': identifier, 'name': name, 'input': {'file_path': 'source.py'}}]}

                def result(identifier, text, failed=False):
                    return {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': identifier, 'content': text, 'is_error': failed}]}

            messages = [call('working', 'Read'), result('working', source),
                        call('failed', operation), result('failed', 'Operation failed.', True),
                        {'role': 'user', 'content': 'Continue.'}]
            lifecycle = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
            assert lifecycle.reads_fresh == 1
            assert lifecycle.reads_stale == lifecycle.reads_superseded == 0
            assert lifecycle.fresh_tool_call_ids == {'working'}
            assert lifecycle.messages == messages
            compressed = compress(messages, config=CompressConfig(protect_recent=0, ccr_enabled=False))
            assert compressed.messages[1] == messages[1]


def test_file_operation_index_uses_bounded_conversation_passes():
    from legroom.analysis.read_lifecycle import _build_file_operation_index, _build_tool_metadata

    class CountingMessages(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    messages = CountingMessages([
        {'type': 'function_call', 'call_id': f'read_{i}', 'name': 'Read',
         'arguments': json.dumps({'file_path': f'file_{i}.py'})}
        for i in range(300)
    ])
    messages.extend({'type': 'function_call_output', 'call_id': f'read_{i}', 'output': 'source'}
                    for i in range(300))
    metadata = _build_tool_metadata(messages)
    messages.scans = 0
    operations = _build_file_operation_index(messages, metadata)
    assert messages.scans <= 3
    assert len(operations) == 300
    for i in range(300):
        assert operations[f'file_{i}.py'][0].msg_index == i


def test_call_position_index_preserves_first_occurrences_across_provider_formats():
    from legroom.analysis.read_lifecycle import _tool_call_message_indices

    messages = [
        {'type': 'function_call', 'call_id': 'native'},
        {'role': 'user', 'content': 'context'},
        {'role': 'assistant', 'tool_calls': [{'id': 'chat'}]},
        {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'anthropic'}]},
        {'role': 'assistant', 'tool_calls': 3},
        {'type': 'function_call', 'call_id': 'native'},
    ]
    assert _tool_call_message_indices(messages) == {'native': 0, 'chat': 2, 'anthropic': 3}


def test_unknown_partial_read_limits_do_not_prove_superseding_coverage():
    for older, newer in [
        ({'offset': 100, 'limit': 100}, {'offset': 0}),
        ({'offset': 10}, {'offset': 0, 'limit': 5000}),
    ]:
        old_source = 'Earlier exact file range must remain available.\n' * 40
        new_source = 'Later partial file range with different evidence.\n' * 40
        messages = [
            {'type': 'function_call', 'call_id': 'older', 'name': 'Read', 'arguments': json.dumps({'file_path': 'source.py', **older})},
            {'type': 'function_call_output', 'call_id': 'older', 'output': old_source},
            {'type': 'function_call', 'call_id': 'newer', 'name': 'Read', 'arguments': json.dumps({'file_path': 'source.py', **newer})},
            {'type': 'function_call_output', 'call_id': 'newer', 'output': new_source},
            {'role': 'user', 'content': 'Continue.'},
        ]
        result = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
        assert result.reads_fresh == 2
        assert result.reads_superseded == 0
        assert result.fresh_tool_call_ids == {'older', 'newer'}
        assert result.messages == messages
        pipeline = compress(messages, config=CompressConfig(protect_recent=0, ccr_enabled=False))
        assert pipeline.messages[1]['output'] == old_source
        assert pipeline.messages[3]['output'] == new_source


def test_interval_classification_matches_naive_oracle():
    import random

    from legroom.analysis.read_lifecycle import (
        FileOperation,
        ReadState,
        _classify_reads,
    )

    def _read_covers(later: FileOperation, earlier: FileOperation) -> bool:
        if later.read_offset is None and later.read_limit is None:
            return True
        if later.read_limit is None or earlier.read_limit is None:
            return False
        start, other = later.read_offset or 0, earlier.read_offset or 0
        return start <= other and start + later.read_limit >= other + earlier.read_limit

    randomizer = random.Random(924)
    for _ in range(200):
        ops = [FileOperation(
            msg_index=randomizer.randrange(20), tool_call_id=str(i), tool_name='Read',
            file_path='source.py', operation=randomizer.choice(['read', 'read', 'edit']),
            read_offset=randomizer.choice([None, 0, 1, 10, 30]),
            read_limit=randomizer.choice([None, 1, 10, 50]),
        ) for i in range(60)]
        for op in ops:
            op.completed_at = randomizer.choice([None, op.msg_index + randomizer.randrange(10)])
        protected_from = randomizer.choice([None, 0, 10, 25])
        config = ReadLifecycleConfig(compress_stale=randomizer.choice([True, False]),
                                     compress_superseded=randomizer.choice([True, False]))
        expected = []
        for read in (op for op in ops if op.operation == 'read'):
            completed_at = read.completed_at if read.completed_at is not None else read.msg_index
            if protected_from is not None and completed_at >= protected_from:
                state = ReadState.FRESH
            elif config.compress_stale and any(op.operation == 'edit' and op.msg_index > completed_at for op in ops):
                state = ReadState.STALE
            elif config.compress_superseded and any(op.operation == 'read' and op.msg_index > completed_at and _read_covers(op, read) for op in ops):
                state = ReadState.SUPERSEDED
            else:
                state = ReadState.FRESH
            expected.append((read.tool_call_id, state))
        actual = _classify_reads({'source.py': ops}, config, protected_from)
        assert [(item.tool_call_id, item.state) for item in actual] == expected


def test_read_classification_does_not_scan_every_later_read():
    from legroom.analysis.read_lifecycle import FileOperation, _classify_reads

    class CountedOperation(FileOperation):
        accesses = 0

        def __getattribute__(self, name):
            if name == 'msg_index':
                type(self).accesses += 1
            return super().__getattribute__(name)

    reads = [CountedOperation(i, str(i), 'Read', 'source.py', 'read',
                              read_offset=i * 10, read_limit=5) for i in range(300)]
    result = _classify_reads({'source.py': reads}, ReadLifecycleConfig())
    assert len(result) == 300
    assert CountedOperation.accesses < 30 * len(reads)


def test_pending_operations_do_not_invalidate_completed_reads():
    for name in ('Read', 'Edit', 'Write'):
        source = 'Exact evidence from the completed read.\n' * 40
        arguments = json.dumps({'file_path': 'source.py'})
        for provider in ('chat', 'responses', 'anthropic'):
            if provider == 'chat':
                messages = [
                    {'role': 'assistant', 'tool_calls': [{'id': 'old', 'function': {'name': 'Read', 'arguments': arguments}}]},
                    {'role': 'tool', 'tool_call_id': 'old', 'content': source},
                    {'role': 'assistant', 'tool_calls': [{'id': 'pending', 'function': {'name': name, 'arguments': arguments}}]},
                ]
            elif provider == 'responses':
                messages = [
                    {'type': 'function_call', 'call_id': 'old', 'name': 'Read', 'arguments': arguments},
                    {'type': 'function_call_output', 'call_id': 'old', 'output': source},
                    {'type': 'function_call', 'call_id': 'pending', 'name': name, 'arguments': arguments},
                ]
            else:
                messages = [
                    {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'old', 'name': 'Read', 'input': {'file_path': 'source.py'}}]},
                    {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'old', 'content': source}]},
                    {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'pending', 'name': name, 'input': {'file_path': 'source.py'}}]},
                ]
            result = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
            assert result.reads_total == result.reads_fresh == 1
            assert result.reads_stale == result.reads_superseded == 0
            assert result.fresh_tool_call_ids == {'old'}
            assert result.messages == messages


def test_reused_call_ids_do_not_prove_file_invalidation():
    from legroom.analysis.read_lifecycle import _build_file_operation_index, _build_tool_metadata

    source = 'Exact completed evidence for file A.\n' * 40
    for duplicate in (
        {'type': 'function_call', 'call_id': 'reused', 'name': 'Read', 'arguments': json.dumps({'file_path': 'a.py'})},
        {'role': 'assistant', 'tool_calls': [{'id': 'reused', 'function': {'name': 'Read', 'arguments': json.dumps({'file_path': 'a.py'})}}]},
        {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'reused', 'name': 'Read', 'input': {'file_path': 'a.py'}}]},
        # Even a malformed duplicate makes the result's association ambiguous.
        {'role': 'assistant', 'tool_calls': [{'id': 'reused', 'function': None}]},
    ):
        messages = [
            {'type': 'function_call', 'call_id': 'original', 'name': 'Read', 'arguments': json.dumps({'file_path': 'a.py'})},
            {'type': 'function_call_output', 'call_id': 'original', 'output': source},
            {'type': 'function_call', 'call_id': 'reused', 'name': 'Read', 'arguments': json.dumps({'file_path': 'b.py'})},
            {'type': 'function_call_output', 'call_id': 'reused', 'output': 'Evidence for B.'},
            duplicate,
        ]
        operations = _build_file_operation_index(messages, _build_tool_metadata(messages))
        assert list(operations) == ['a.py']
        assert [op.tool_call_id for op in operations['a.py']] == ['original']
        result = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
        assert result.reads_fresh == 1
        assert result.reads_stale == result.reads_superseded == 0
        assert result.messages == messages


def test_ambiguous_or_out_of_order_results_do_not_supersede_evidence():
    from copy import deepcopy

    arguments = json.dumps({'file_path': 'source.py'})
    source = 'Earlier exact evidence remains available.\n' * 40
    base = [
        {'type': 'function_call', 'call_id': 'old', 'name': 'Read', 'arguments': arguments},
        {'type': 'function_call_output', 'call_id': 'old', 'output': source},
        {'type': 'function_call', 'call_id': 'new', 'name': 'Read', 'arguments': arguments},
    ]
    result = {'type': 'function_call_output', 'call_id': 'new', 'output': 'Later different evidence.'}
    cases = [
        [*base, result, deepcopy(result)],
        [*base, result, {'role': 'tool', 'tool_call_id': 'new', 'content': 'Conflicting result.'}],
        [*base, result, {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'new', 'content': 'Conflicting result.'}]}],
        [*base[:2], result, *base[2:]],
    ]
    for name in ('Read', 'Edit', 'Write'):
        for case in cases:
            messages = deepcopy(case)
            for message in messages:
                if message.get('type') == 'function_call' and message.get('call_id') == 'new':
                    message['name'] = name
            classified = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
            assert classified.reads_fresh == classified.reads_total == 1
            assert classified.reads_superseded == classified.reads_stale == 0
            assert classified.messages == messages


def test_overlapping_operations_do_not_invalidate_read_results():
    arguments = json.dumps({'file_path': 'source.py'})
    source = 'Evidence from a read that may finish last.\n' * 40
    for name in ('Read', 'Edit', 'Write'):
        for results_reversed in (False, True):
            first = {'type': 'function_call_output', 'call_id': 'old', 'output': source}
            second = {'type': 'function_call_output', 'call_id': 'overlapping', 'output': 'Other result.'}
            messages = [
                {'type': 'function_call', 'call_id': 'old', 'name': 'Read', 'arguments': arguments},
                {'type': 'function_call', 'call_id': 'overlapping', 'name': name, 'arguments': arguments},
                *([second, first] if results_reversed else [first, second]),
            ]
            result = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
            assert result.reads_superseded == result.reads_stale == 0
            assert result.reads_fresh == (2 if name == 'Read' else 1)
            assert result.messages == messages


def test_recent_read_protection_uses_result_arrival_not_call_start():
    arguments = json.dumps({'file_path': 'source.py'})
    source = 'Recently returned exact evidence must stay available.\n' * 40
    messages = [
        {'type': 'function_call', 'call_id': 'slow', 'name': 'Read', 'arguments': arguments},
        *[{'role': 'assistant', 'content': f'Unrelated progress {i}.'} for i in range(6)],
        {'type': 'function_call_output', 'call_id': 'slow', 'output': source},
        {'type': 'function_call', 'call_id': 'later', 'name': 'Read', 'arguments': arguments},
        {'type': 'function_call_output', 'call_id': 'later', 'output': source},
        {'role': 'user', 'content': 'Continue.'},
    ]
    unprotected = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
    assert unprotected.reads_superseded == 1
    protected = classify_reads(messages, ReadLifecycleConfig(protect_recent=4, min_size_bytes=1))
    assert protected.reads_fresh == 2
    assert protected.reads_stale == protected.reads_superseded == 0
    assert protected.fresh_tool_call_ids == {'slow', 'later'}
    assert protected.messages == messages
    pipeline = compress(messages, config=CompressConfig(
        protect_recent=4, compress_enabled=False, cross_turn_dedup_enabled=False,
        ccr_enabled=False, min_read_lifecycle_bytes=1,
    ))
    assert pipeline.messages == messages


def test_ambiguous_json_arguments_cannot_invalidate_completed_evidence():
    source = 'Exact original source must remain available.\n' * 40
    for arguments in (
        '{"file_path":"other.py","file_path":"source.py"}',
        '{"file_path":"source.py","offset":50,"offset":0,"limit":100}',
        '{"file_path":"source.py","limit":1,"limit":100}',
        '{"file_path":"source.py","extra":NaN}',
        '{"file_path":"source.py","extra":Infinity}',
    ):
        for provider in ('chat', 'responses'):
            for name in ('Read', 'Edit', 'Write'):
                if provider == 'responses':
                    call = {'type': 'function_call', 'call_id': 'ambiguous', 'name': name, 'arguments': arguments}
                    output = {'type': 'function_call_output', 'call_id': 'ambiguous', 'output': 'Other result.'}
                else:
                    call = {'role': 'assistant', 'tool_calls': [{'id': 'ambiguous', 'function': {'name': name, 'arguments': arguments}}]}
                    output = {'role': 'tool', 'tool_call_id': 'ambiguous', 'content': 'Other result.'}
                messages = [
                    {'type': 'function_call', 'call_id': 'original', 'name': 'Read',
                     'arguments': '{"file_path":"source.py","offset":10,"limit":10}'},
                    {'type': 'function_call_output', 'call_id': 'original', 'output': source},
                    call, output,
                ]
                result = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
                assert result.reads_total == result.reads_fresh == 1
                assert result.reads_stale == result.reads_superseded == 0
                assert result.messages == messages


def test_historical_query_evidence_survives_lifecycle_before_content_compression():
    old_source = 'OLD_CHECKSUM = "digest_7192"\n' + '# Background implementation detail.\n' * 80
    messages = [
        {'role': 'assistant', 'tool_calls': [{'id': 'original', 'function': {'name': 'Read', 'arguments': '{"file_path":"source.py"}'}}]},
        {'role': 'tool', 'tool_call_id': 'original', 'content': old_source},
        {'role': 'assistant', 'tool_calls': [{'id': 'edit', 'function': {'name': 'Edit', 'arguments': '{"file_path":"source.py"}'}}]},
        {'role': 'tool', 'tool_call_id': 'edit', 'content': 'Edit completed.'},
        {'role': 'user', 'content': 'What was OLD_CHECKSUM before the edit?'},
    ]
    settings = dict(protect_recent=0, ccr_enabled=False, cross_turn_dedup_enabled=False, min_read_lifecycle_bytes=1)
    result = compress(messages, config=CompressConfig(**settings))
    assert result.messages[1] == messages[1]
    disabled = compress(messages, config=CompressConfig(**settings, query_aware=False))
    assert 'Read content stale' in disabled.messages[1]['content']
    unrelated = [*messages[:-1], {'role': 'user', 'content': 'Continue with unrelated deployment.'}]
    assert 'Read content stale' in compress(unrelated, config=CompressConfig(**settings)).messages[1]['content']


def test_native_and_anthropic_historical_query_reads_remain_exact():
    source = 'OLD_CHECKSUM = "digest_7192"\n' + '# Exact source spacing  and tabs\t.\n' * 50
    for provider in ('responses', 'anthropic'):
        for later_name in ('Edit', 'Read'):
            if provider == 'responses':
                messages = [
                    {'type': 'function_call', 'call_id': 'old', 'name': 'Read', 'arguments': '{"file_path":"source.py"}'},
                    {'type': 'function_call_output', 'call_id': 'old', 'output': source},
                    {'type': 'function_call', 'call_id': 'later', 'name': later_name, 'arguments': '{"file_path":"source.py"}'},
                    {'type': 'function_call_output', 'call_id': 'later', 'output': 'Different current evidence.\n' * 40},
                ]
            else:
                messages = [
                    {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'old', 'name': 'Read', 'input': {'file_path': 'source.py'}}]},
                    {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'old', 'content': [{'type': 'text', 'text': source}]}]},
                    {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'later', 'name': later_name, 'input': {'file_path': 'source.py'}}]},
                    {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'later', 'content': 'Different current evidence.\n' * 40}]},
                ]
            messages.append({'role': 'user', 'content': 'What was OLD_CHECKSUM before the change?'})
            result = compress(messages, config=CompressConfig(protect_recent=0, ccr_enabled=False,
                                                               min_read_lifecycle_bytes=1))
            assert result.messages[1] == messages[1]
            classified = classify_reads(messages, ReadLifecycleConfig(
                protect_recent=0, min_size_bytes=1, query_terms=frozenset({'old_checksum'}),
            ))
            assert classified.reads_stale == classified.reads_superseded == 0
            assert 'old' in classified.fresh_tool_call_ids


def test_classification_only_reports_stale_reads_without_rewriting_or_storage():
    messages = [
        {'type': 'function_call', 'call_id': 'old', 'name': 'Read', 'arguments': '{"file_path":"source.py"}'},
        {'type': 'function_call_output', 'call_id': 'old', 'output': 'Exact original source.\n' * 40},
        {'type': 'function_call', 'call_id': 'edit', 'name': 'Edit', 'arguments': '{"file_path":"source.py"}'},
        {'type': 'function_call_output', 'call_id': 'edit', 'output': 'Edit completed.'},
    ]
    class UnexpectedStore:
        calls = 0

        def store(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError('classification must not store content')

    store = UnexpectedStore()
    result = classify_reads(messages, ReadLifecycleConfig(replace_reads=False), store)
    assert store.calls == 0
    assert result.messages == messages
    assert result.reads_total == result.reads_stale == 1
    assert result.reads_fresh == result.reads_superseded == 0
    assert result.fresh_tool_call_ids == set()
    assert result.transforms_applied == result.ccr_hashes == []


def test_query_protection_does_not_rescan_already_fresh_reads(monkeypatch):
    import legroom.analysis.read_lifecycle as module

    source = 'Fresh exact source with checksum evidence.\n' * 200
    messages = [
        {'type': 'function_call', 'call_id': 'fresh', 'name': 'Read', 'arguments': '{"file_path":"source.py"}'},
        {'type': 'function_call_output', 'call_id': 'fresh', 'output': source},
        {'role': 'user', 'content': 'What checksum is in this source?'},
    ]

    def unexpected(*args, **kwargs):
        raise AssertionError('already protected fresh content must not be rescored')

    monkeypatch.setattr(module, 'has_query_evidence', unexpected)
    result = compress(messages, config=CompressConfig(protect_recent=0, ccr_enabled=False))
    assert result.messages[1] == messages[1]
    assert all(report['status'] != 'failed' for report in result.metadata['phase_reports'])


def test_conflicting_file_path_aliases_cannot_invalidate_earlier_reads():
    source = 'Exact earlier evidence for source.py.\n' * 40

    def operation(provider, identifier, name, arguments, content):
        if provider == 'responses':
            return [
                {'type': 'function_call', 'call_id': identifier, 'name': name, 'arguments': json.dumps(arguments)},
                {'type': 'function_call_output', 'call_id': identifier, 'output': content},
            ]
        if provider == 'chat':
            return [
                {'role': 'assistant', 'tool_calls': [{'id': identifier, 'function': {'name': name, 'arguments': json.dumps(arguments)}}]},
                {'role': 'tool', 'tool_call_id': identifier, 'content': content},
            ]
        return [
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': identifier, 'name': name, 'input': arguments}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': identifier, 'content': content}]},
        ]

    for provider in ('responses', 'chat', 'anthropic'):
        for name in ('Read', 'Edit', 'Write'):
            for alias_path in ('other.py', 'source.py'):
                messages = [
                    *operation(provider, 'original', 'Read', {'file_path': 'source.py'}, source),
                    *operation(provider, 'later', name, {'file_path': 'source.py', 'path': alias_path}, 'Later result.\n' * 40),
                ]
                result = classify_reads(messages, ReadLifecycleConfig(protect_recent=0, min_size_bytes=1))
                if alias_path != 'source.py':
                    assert result.reads_total == result.reads_fresh == 1
                    assert result.reads_stale == result.reads_superseded == 0
                    assert result.messages == messages
                else:
                    assert result.reads_superseded == (1 if name == 'Read' else 0)
                    assert result.reads_stale == (0 if name == 'Read' else 1)
