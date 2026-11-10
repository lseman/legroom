"""Retrieval markers must resolve exactly and remain bounded under pressure."""

import json
from copy import deepcopy

import pytest

from legroom import CompressConfig, compress
from legroom.analysis.read_lifecycle import ReadLifecycleConfig, classify_reads
from legroom.ccr.compression_store import CompressionStore
from legroom.ccr.marker_resolution import parse_markers
from legroom.ccr.tool_injection import CCRToolInjector


def _stale_reads(count=2):
    messages = [{"role": "system", "content": "Caller-owned exact policy."}]
    for i in range(count):
        messages.extend([
            {"role": "assistant", "tool_calls": [{"id": f"read_{i}", "type": "function", "function": {
                "name": "Read", "arguments": json.dumps({"file_path": f"archive_{i}.py"}),
            }}]},
            {"role": "tool", "tool_call_id": f"read_{i}", "content": f"Original evidence {i}: 東京 archive\n" * 100},
            {"role": "assistant", "tool_calls": [{"id": f"edit_{i}", "type": "function", "function": {
                "name": "Edit", "arguments": json.dumps({"file_path": f"archive_{i}.py"}),
            }}]},
            {"role": "tool", "tool_call_id": f"edit_{i}", "content": "Edit completed."},
        ])
    messages.append({"role": "user", "content": "Review the changes."})
    return messages


def test_store_is_byte_bounded_and_counts_utf8_bytes():
    store = CompressionStore(max_bytes=9)
    key = store.store("東京", "東")
    stats = store.get_stats()
    assert stats["total_bytes_before"] == 6
    assert stats["total_bytes_after"] == 3
    assert stats["total_bytes"] == 9
    store.store("x", "")
    assert store.retrieve(key) is None
    assert store.get_stats()["total_bytes"] <= 9
    assert store.get_stats()["evictions"] == 1
    with pytest.raises(ValueError, match="capacity"):
        store.store("x" * 10, "")


def test_retrieval_and_cache_checks_refresh_lru_entries():
    store = CompressionStore(max_entries=2)
    first = store.store("first", "")
    second = store.store("second", "")
    assert store.retrieve(first) == "first"
    third = store.store("third", "")
    assert store.retrieve(second) is None
    assert store.contains_all((first,))
    store.store("fourth", "")
    assert store.retrieve(third) is None
    assert store.retrieve(first) == "first"


def test_explicit_hash_cannot_overwrite_a_different_original():
    store = CompressionStore()
    store.store("original", "", explicit_hash="abc123")
    with pytest.raises(ValueError, match="different original"):
        store.store("different", "", explicit_hash="abc123")
    assert store.retrieve("abc123") == "original"


def test_read_lifecycle_rolls_back_when_one_request_exceeds_store_capacity():
    messages = _stale_reads()
    result = classify_reads(messages, ReadLifecycleConfig(), CompressionStore(max_entries=1))
    assert result.messages == messages
    assert result.ccr_hashes == []
    assert result.transforms_applied == []
    assert "retrieval could not be verified" in result.warnings[0]


def test_read_markers_without_store_do_not_promise_unavailable_retrieval():
    result = classify_reads(_stale_reads(1), ReadLifecycleConfig())
    assert result.reads_stale == 1
    assert result.ccr_hashes == []
    assert all("Retrieve original:" not in str(message.get("content")) for message in result.messages)


def test_pipeline_retrieval_is_exact_and_does_not_mutate_caller_policy():
    messages = _stale_reads()
    original = deepcopy(messages)
    store = CompressionStore()
    result = compress(messages, config=CompressConfig(
        protect_recent=0, compress_enabled=False, cross_turn_dedup_enabled=False,
    ), compression_store=store)
    assert messages == original
    assert original[0] in result.messages
    assert result.tokens_saved > 0
    assert "ccr_tool_injection" in result.transforms_applied
    assert len(result.metadata["ccr_hashes"]) == 2
    for message in result.messages:
        call_id = message.get("tool_call_id")
        if isinstance(call_id, str) and call_id.startswith("read_"):
            expected = next(item["content"] for item in original if item.get("tool_call_id") == call_id)
            hashes = parse_markers(message["content"])
            assert len(hashes) == 1
            assert store.retrieve(hashes[0]) == expected


def test_marker_parsing_and_injection_use_hashes_not_item_counts_in_source_order():
    text = "<<ccr:abc123>> [25 items compressed. hash=def456] Retrieve original: hash=abc123"
    assert parse_markers(text) == ["abc123", "def456"]
    injector = CCRToolInjector()
    messages = [{"role": "tool", "content": text}]
    updated, tools = injector.process_request(messages)
    assert injector.detected_hashes == ["abc123", "def456"]
    assert tools[0]["function"]["name"] == "ccr_retrieve"
    assert messages == [{"role": "tool", "content": text}]
    assert "25" not in injector.detected_hashes
    assert updated[0]["role"] == "system"


@pytest.mark.parametrize("options", [{"max_entries": 0}, {"max_entries": True}, {"max_bytes": 0}])
def test_invalid_store_capacities_rejected(options):
    with pytest.raises(ValueError):
        CompressionStore(**options)


def test_storage_adapter_must_return_the_exact_original_before_replacement():
    class CorruptStore:
        def store(self, **kwargs):
            return kwargs["explicit_hash"]

        def retrieve(self, key):
            return "incorrect content"

    messages = _stale_reads(1)
    result = classify_reads(messages, ReadLifecycleConfig(), CorruptStore())
    assert result.messages == messages
    assert result.ccr_hashes == []


def test_oversized_original_is_retained_when_store_rejects_it():
    messages = _stale_reads(1)
    result = classify_reads(messages, ReadLifecycleConfig(), CompressionStore(max_bytes=64))
    assert result.messages == messages
    assert result.ccr_hashes == []


def test_provider_insertion_requires_explicit_opt_in_and_preserves_frozen_history():
    from legroom.integration.provider_adapters import OpenAIChatAdapter
    from legroom.runtime.ir import Conversation

    body = {"messages": [
        {"role": "system", "content": "Frozen policy", "vendor_field": "retain"},
        {"role": "user", "content": "Frozen history"},
        {"role": "tool", "tool_call_id": "live", "content": "original"},
    ]}
    original = deepcopy(body)
    adapted = OpenAIChatAdapter().parse(body, cache_mode=True)
    candidate = Conversation.from_mappings([
        {"role": "system", "content": "Retrieval instructions"},
        {"role": "tool", "tool_call_id": "live", "content": "compact"},
    ])
    with pytest.raises(ValueError, match="message count"):
        adapted.apply(body, candidate)
    assert body == original
    assert adapted.apply(body, candidate, allow_system_prefix=True)
    assert body["messages"][:2] == original["messages"][:2]
    assert body["messages"][-1]["tool_call_id"] == "live"


def test_provider_insertion_rejects_unrelated_added_messages():
    from legroom.integration.provider_adapters import OpenAIChatAdapter
    from legroom.runtime.ir import Conversation

    original = {"messages": [{"role": "user", "content": "Current request"}]}
    prefixes = [
        [{"role": "user", "content": "unexpected"}],
        [{"role": "system", "content": "unexpected", "vendor_field": "opaque"}],
        [{"role": "system", "content": "one"}, {"role": "system", "content": "two"}],
    ]
    for prefix in prefixes:
        body = deepcopy(original)
        adapted = OpenAIChatAdapter().parse(body)
        candidate = Conversation.from_mappings([*prefix, *original["messages"]])
        with pytest.raises(ValueError):
            adapted.apply(body, candidate, allow_system_prefix=True)
        assert body == original


def test_anthropic_tool_blocks_have_verified_retrieval():
    original = "Original Unicode evidence 東京\n" * 100
    messages = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "read", "name": "Read",
                                           "input": {"file_path": "source.py"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "read", "content": original}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "edit", "name": "Edit",
                                           "input": {"file_path": "source.py"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "edit", "content": "Edit completed."}]},
    ]
    store = CompressionStore()
    result = classify_reads(messages, ReadLifecycleConfig(), store)
    key, = result.ccr_hashes
    assert key in result.messages[1]["content"][0]["content"]
    assert store.retrieve(key) == original


def test_store_fork_isolates_writes_and_publishes_selected_references():
    store = CompressionStore(max_entries=3)
    original = store.store("original", "short")
    staged = store.fork()
    selected = staged.store("selected evidence", "summary")
    unused = staged.store("discarded experiment", "summary")
    assert store.retrieve(selected) is None
    assert staged.retrieve(original) == "original"
    assert store.publish(staged, (selected,))
    assert store.retrieve(selected) == "selected evidence"
    assert store.retrieve(unused) is None
    assert store.retrieve(original) == "original"


def test_failed_store_publication_preserves_all_live_state():
    store = CompressionStore(max_entries=1)
    key = store.store("live evidence", "short")
    staged = CompressionStore(max_entries=3)
    first = staged.store("first new evidence", "short")
    second = staged.store("second new evidence", "short")
    before = store.get_stats()
    assert not store.publish(staged, (first, second))
    assert store.get_stats() == before
    assert store.retrieve(key) == "live evidence"
    assert store.retrieve(first) is None
    assert store.retrieve(second) is None


def test_store_publication_rejects_missing_references_and_collisions():
    store = CompressionStore()
    key = store.store("live", "short", explicit_hash="abcdef1234567890")
    staged = CompressionStore()
    staged.store("different", "short", explicit_hash=key)
    assert not store.publish(staged, (key,))
    assert not store.publish(staged, ("missing",))
    assert store.retrieve(key) == "live"


def test_store_publication_preserves_all_selected_entries_under_eviction():
    store = CompressionStore(max_entries=2)
    old = store.store("old", "short")
    staged = CompressionStore()
    first = staged.store("first", "short")
    second = staged.store("second", "short")
    assert store.publish(staged, (first, second))
    assert store.contains_all((first, second))
    assert store.retrieve(old) is None
    assert store.get_stats()["evictions"] == 1


def test_retrieval_leases_block_eviction_until_all_holders_release():
    store = CompressionStore(max_entries=1)
    key = store.store("active original", "short")
    first = store.acquire((key, key))
    second = store.acquire((key,))
    assert first is not None and second is not None
    assert store.get_stats()["leased_references"] == 2
    before = store.get_stats()
    with pytest.raises(ValueError, match="active leases"):
        store.store("new original", "short")
    assert store.get_stats() == before
    first.close()
    first.close()
    assert store.get_stats()["leased_references"] == 1
    with pytest.raises(ValueError, match="active leases"):
        store.store("new original", "short")
    second.close()
    store.store("new original", "short")
    assert store.retrieve(key) is None
    assert store.get_stats()["leased_entries"] == 0


def test_retrieval_lease_acquisition_is_all_or_nothing():
    store = CompressionStore()
    key = store.store("original", "short")
    assert store.acquire((key, "missing")) is None
    assert store.get_stats()["leased_entries"] == 0


def test_publication_cannot_evict_leased_data_or_exceed_capacity():
    store = CompressionStore(max_entries=1, max_bytes=100)
    key = store.store("live original", "short")
    lease = store.acquire((key,))
    staged = store.fork()
    new = staged.store("new original", "short")
    before = store.get_stats()
    assert not store.publish(staged, (new,))
    assert store.get_stats() == before
    assert store.retrieve(key) == "live original"
    lease.close()
    assert store.publish(staged, (new,))
    assert store.retrieve(new) == "new original"


def test_failed_byte_admission_keeps_live_entries_and_exact_accounting():
    store = CompressionStore(max_entries=3, max_bytes=10)
    first = store.store("one", "1")
    second = store.store("two", "2")
    lease = store.acquire((first,))
    before = store.get_stats()
    with pytest.raises(ValueError, match="active leases"):
        store.store("third", "333")
    assert store.get_stats() == before
    assert store.retrieve(first) == "one"
    assert store.retrieve(second) == "two"
    lease.close()
    third = store.store("third", "333")
    assert store.retrieve(third) == "third"
    assert store.get_stats()["total_bytes"] == 8
    assert store.get_stats()["evictions"] == 2


def test_marker_scanning_covers_native_and_block_form_tool_text():
    messages = [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Retrieve original: hash=abc123'}]},
        {'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Retrieve original: hash=def456'}]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'read', 'content': [
            {'type': 'text', 'text': 'Retrieve original: hash=abc123'},
            {'type': 'text', 'text': 'Retrieve original: hash=123abc'},
            {'type': 'image', 'text': 'Retrieve original: hash=000000'},
        ]}]},
    ]
    assert CCRToolInjector().scan_for_markers(messages) == ['abc123', 'def456', '123abc']


@pytest.mark.parametrize('parts', [None, 17, True, {'text': 'hash=000000'}, 'hash=000000'])
@pytest.mark.parametrize('block_type', [[], {}, None, 17])
def test_malformed_provider_extensions_do_not_hide_valid_retrieval_markers(parts, block_type):
    messages = [
        {'role': 'assistant', 'content': [
            {'type': block_type, 'text': 'Retrieve original: hash=000000'},
            {'type': 'tool_result', 'tool_use_id': 'read', 'content': [
                {'type': block_type, 'text': 'Retrieve original: hash=000000'},
                {'type': 'text', 'text': 'Retrieve original: hash=abc123'},
            ]},
            {'type': 'output_text', 'text': 'Retrieve original: hash=def456'},
        ], 'parts': parts},
        {'role': 'model', 'parts': [None, {'text': 'Retrieve original: hash=123abc'}]},
    ]
    original = deepcopy(messages)
    injector = CCRToolInjector()
    assert injector.scan_for_markers(messages) == ['abc123', 'def456', '123abc']
    assert messages == original
    assert injector.scan_for_markers([{'role': 'assistant', 'content': 'No markers.'}]) == []


@pytest.mark.parametrize('key', ['', 'ABC123', 'hash-key', 'abc123\n', 'a' * 65, True, 123, [], {}])
def test_invalid_explicit_keys_do_not_evict_existing_retrieval_content(key):
    store = CompressionStore(max_entries=1)
    existing = store.store('Existing exact original.', 'short')
    before = store.get_stats()
    with pytest.raises(ValueError, match='explicit_hash'):
        store.store('New original.', '', explicit_hash=key)
    assert store.get_stats() == before
    assert store.retrieve(existing) == 'Existing exact original.'


@pytest.mark.parametrize('key', ['a', 'abc123', 'a' * 64])
@pytest.mark.parametrize('template', ['<<ccr:{}>>', '[2 items compressed. hash={}]', 'Retrieve original: hash={}'])
def test_explicit_keys_roundtrip_through_marker_parsing_and_storage(key, template):
    store = CompressionStore()
    stored = store.store('Exact original.', '', explicit_hash=key)
    assert stored == key
    assert parse_markers(template.format(stored)) == [key]
    assert store.retrieve(stored) == 'Exact original.'


@pytest.mark.parametrize('key', ['abc123xyz', 'abc123ABC', 'abc123_name', 'abc123é', 'a' * 65])
@pytest.mark.parametrize('template', ['<<ccr:{}>>', '[2 items compressed. hash={}]', 'Retrieve original: hash={}'])
def test_malformed_marker_keys_cannot_resolve_a_valid_prefix(key, template):
    store = CompressionStore()
    store.store('Unrelated existing evidence.', '', explicit_hash='abc123')
    marker = template.format(key)
    assert parse_markers(marker) == []
    assert CCRToolInjector().scan_for_markers([{'role': 'assistant', 'content': marker}], store=store) == []


@pytest.mark.parametrize('suffix', ['', '.', ',', ']', ')', '\n', ' next instruction'])
def test_complete_lifecycle_marker_keys_allow_normal_prose_delimiters(suffix):
    assert parse_markers('Retrieve original: hash=abc123' + suffix) == ['abc123']


def test_retrieval_argument_length_boundary_preserves_valid_keys():
    from legroom.ccr.marker_resolution import parse_retrieval_arguments

    arguments = '{"hash":"abc123"}'
    assert parse_retrieval_arguments(arguments.ljust(4096)) == 'abc123'
    assert parse_retrieval_arguments(arguments.ljust(4097)) is None
    assert parse_retrieval_arguments(None) is None
