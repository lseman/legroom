from __future__ import annotations

import pytest

from legroom.integration.provider_adapters import OpenAIChatAdapter, OpenAIResponsesAdapter
from legroom.runtime.ir import Conversation
from legroom.runtime.phases import CallablePhase, PhaseContext, PhaseRunner


def test_chat_adapter_round_trips_unknown_fields():
    body = {
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": "long text",
                "provider_extension": {"future": True},
            }
        ],
        "top_level_extension": 7,
    }
    adapted = OpenAIChatAdapter().parse(body)
    assert adapted is not None
    message = adapted.conversation.messages[0].with_text("short")
    assert adapted.apply(body, Conversation((message,)))
    assert body["messages"][0]["provider_extension"] == {"future": True}
    assert body["top_level_extension"] == 7


def test_responses_adapter_preserves_opaque_items_and_blocks():
    function_call = {"type": "function_call", "call_id": "1", "arguments": "{}"}
    image = {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
    body = {
        "input": [
            function_call,
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello", "x": 1}, image],
            },
        ]
    }
    adapted = OpenAIResponsesAdapter().parse(body)
    assert adapted is not None
    assert not adapted.apply(body, adapted.conversation)
    assert body["input"][0] == function_call
    assert body["input"][1]["content"][1] == image


def test_phase_runner_reports_contract_metrics():
    messages = [{"role": "user", "content": "word " * 100}]
    phase = CallablePhase(
        "truncate_for_test",
        lambda current: [{**current[0], "content": "word"}],
        reversible=True,
        confidence=0.9,
    )
    outcome = PhaseRunner().run(phase, messages, PhaseContext(model="gpt-4o"))
    assert outcome.report.status == "applied"
    assert outcome.report.token_delta < 0
    assert outcome.report.reversible
    assert outcome.report.confidence == 0.9
    assert outcome.report.latency_ms >= 0


def test_phase_runner_rejects_inflation():
    messages = [{"role": "user", "content": "short"}]
    phase = CallablePhase(
        "inflate",
        lambda current: [{**current[0], "content": "long " * 100}],
    )
    outcome = PhaseRunner().run(phase, messages, PhaseContext(model="gpt-4o"))
    assert outcome.messages == messages
    assert outcome.report.status == "rejected"
    assert outcome.report.error == "token count increased"


def test_phase_runner_standardizes_fail_open_errors():
    messages = [{"role": "user", "content": "short"}]

    def fail(current):
        raise RuntimeError("backend unavailable")

    outcome = PhaseRunner().run(
        CallablePhase("learned_compression", fail),
        messages,
        PhaseContext(model="gpt-4o", protected_spans=("message:0",)),
    )
    assert outcome.messages == messages
    assert outcome.report.status == "failed"
    assert outcome.report.error == "RuntimeError: backend unavailable"
    assert outcome.report.protected_spans == ("message:0",)
    assert outcome.warnings == (
        "learned_compression failed: RuntimeError: backend unavailable",
    )


def test_pipeline_exposes_standard_report_for_each_enabled_phase():
    from legroom import CompressConfig, compress

    result = compress(
        [{"role": "user", "content": "hello"}],
        config=CompressConfig(
            read_lifecycle_enabled=False,
            cache_align_enabled=True,
            cross_turn_dedup_enabled=True,
            semantic_dedup_enabled=True,
            kv_cache_optimization_enabled=True,
            output_shaping=True,
            thinking_compact_enabled=True,
            ccr_enabled=True,
        ),
    )
    reports = result.metadata["phase_reports"]
    assert {report["name"] for report in reports} == {
        "read_lifecycle",
        "output_shaper",
        "cache_aligner",
        "cross_turn_dedup",
        "semantic_dedup",
        "kv_cache_optimization",
        "tool_schema_compression",
        "Compression",
        "thinking_compactor",
        "ccr_tool_injection",
    }
    required = {
        "token_delta",
        "protected_spans",
        "reversible",
        "latency_ms",
        "confidence",
        "status",
        "error",
    }
    assert all(required <= report.keys() for report in reports)


def test_kv_cache_optimization_disabled_for_llama_cpp_backend():
    """The prefix-pointer rewrite breaks byte-identical prefix matching that
    llama.cpp's real KV cache relies on, so it must never run against that
    backend even when the flag is explicitly enabled."""
    from legroom import CompressConfig, compress

    shared_prefix = "You are a helpful assistant. " * 20
    messages = [
        {"role": "system", "content": shared_prefix},
        {"role": "user", "content": shared_prefix + "hi"},
        {"role": "user", "content": shared_prefix + "bye"},
    ]
    config = CompressConfig(
        kv_cache_optimization_enabled=True,
        backend="llama_cpp",
        compress_enabled=False,
        cross_turn_dedup_enabled=False,
        semantic_dedup_enabled=False,
        thinking_compact_enabled=False,
        ccr_enabled=False,
        risk_policy_enabled=False,
        read_lifecycle_enabled=False,
    )

    result = compress(messages, config=config)

    assert "kv_cache_optimization" not in result.transforms_applied
    # Alignment transforms (whitespace canonicalization) may still run
    # when backend="llama_cpp" even with compress_enabled=False.
    # The test only verifies that kv_cache_optimization is disabled.


def test_pipeline_skips_phase_disabled_by_calibration():
    from legroom import CompressConfig, compress

    result = compress(
        [{"role": "assistant", "content": "verbose " * 100}],
        config=CompressConfig(
            read_lifecycle_enabled=False,
            output_shaping=False,
            cache_align_enabled=False,
            cross_turn_dedup_enabled=False,
            semantic_dedup_enabled=False,
            kv_cache_optimization_enabled=False,
            thinking_compact_enabled=False,
            ccr_enabled=False,
            disabled_phases=("compress",),
        ),
    )

    report = next(
        phase for phase in result.metadata["phase_reports"] if phase["name"] == "Compression"
    )
    assert report["status"] == "skipped"
    assert report["metadata"]["disabled_by_calibration"] is True


def test_in_place_inflation_is_rejected_without_modifying_input():
    messages = [{"role": "assistant", "content": "short", "extension": {"nested": [1, 2]}}]

    def inflate(current):
        current[0]["content"] = "long " * 100
        current[0]["extension"]["nested"].clear()
        return current

    outcome = PhaseRunner().run(CallablePhase("inflate", inflate), messages, PhaseContext("gpt-4o"))
    assert outcome.report.status == "rejected"
    assert outcome.report.error == "token count increased"
    assert messages == [{"role": "assistant", "content": "short", "extension": {"nested": [1, 2]}}]
    assert outcome.messages == messages
    assert outcome.report.token_delta == 0


def test_in_place_mutation_then_failure_rolls_back():
    import pytest

    messages = [{"role": "assistant", "content": [{"type": "image", "source": {"data": "original"}}]}]

    def fail(current):
        current[0]["content"][0]["source"]["data"] = "corrupted"
        current.clear()
        raise RuntimeError("failed after mutation")

    for strict in (False, True):
        runner = PhaseRunner(strict=strict)
        if strict:
            with pytest.raises(RuntimeError, match="failed after mutation"):
                runner.run(CallablePhase("mutate", fail), messages, PhaseContext("gpt-4o"))
        else:
            outcome = runner.run(CallablePhase("mutate", fail), messages, PhaseContext("gpt-4o"))
            assert outcome.report.status == "failed"
            assert outcome.messages == messages
        assert messages[0]["content"][0]["source"]["data"] == "original"


def test_successful_in_place_transform_reports_change_and_leaves_input_intact():
    messages = [{"role": "assistant", "content": "verbose " * 100}]

    def shorten(current):
        current[0]["content"] = "short"
        return current

    outcome = PhaseRunner().run(CallablePhase("shorten", shorten), messages, PhaseContext("gpt-4o"))
    assert outcome.report.status == "applied"
    assert outcome.messages[0]["content"] == "short"
    assert messages[0]["content"] == "verbose " * 100
    assert outcome.report.token_delta < 0


def test_malformed_proposal_fails_open_even_when_inflation_allowed():
    messages = [{"role": "assistant", "content": "source"}]
    phase = CallablePhase("malformed", lambda current: [None], allow_inflation=True)
    outcome = PhaseRunner().run(phase, messages, PhaseContext("gpt-4o"))
    assert outcome.messages == messages
    assert outcome.report.status == "failed"
    assert outcome.report.error == "TypeError: phase messages must be a list of dictionaries"
    assert outcome.report.token_delta == 0


def test_invalid_apply_result_fails_open_and_strict_mode_raises():
    import pytest

    class InvalidApply(CallablePhase):
        def apply(self, proposal):
            return {"role": "assistant", "content": "wrong container"}

    messages = [{"role": "assistant", "content": "source"}]
    phase = InvalidApply("bad_apply", lambda current: current)
    outcome = PhaseRunner().run(phase, messages, PhaseContext("gpt-4o"))
    assert outcome.messages == messages
    assert outcome.report.status == "failed"
    with pytest.raises(TypeError, match="list of dictionaries"):
        PhaseRunner(strict=True).run(phase, messages, PhaseContext("gpt-4o"))


def test_final_token_accounting_failure_rolls_back():
    class UnserializableApply(CallablePhase):
        def apply(self, proposal):
            return [{"role": "assistant", "content": [{"type": "opaque", "data": object()}]}]

    messages = [{"role": "assistant", "content": "source"}]
    phase = UnserializableApply("invalid_payload", lambda current: current)
    outcome = PhaseRunner().run(phase, messages, PhaseContext("gpt-4o"))
    assert outcome.messages == messages
    assert outcome.report.status == "failed"
    assert outcome.report.error.startswith("TypeError:")
    assert outcome.report.token_delta == 0


def test_runner_rejects_changes_to_protected_messages():
    messages = [{"role": "system", "content": "trusted " * 50}, {"role": "assistant", "content": "verbose " * 50}]

    def rewrite(current):
        current[0]["content"] = "different"
        current[1]["content"] = "short"
        return current

    outcome = PhaseRunner().run(CallablePhase("rewrite", rewrite), messages,
                                PhaseContext("gpt-4o", ("message:0",)))
    assert outcome.report.status == "rejected"
    assert outcome.report.error == "protected message changed: message:0"
    assert outcome.messages == messages
    assert outcome.report.token_delta == 0


def test_protected_message_insertion_preserves_occurrences_and_order():
    messages = [{"role": "system", "content": "trusted"}, {"role": "user", "content": "request"}]
    context = PhaseContext("gpt-4o", ("message:0", "message:1"))
    runner = PhaseRunner()
    phase = CallablePhase("insert", lambda current: [{"role": "system", "content": "retrieval"}, *current],
                          preserve_message_count=False, allow_inflation=True)
    outcome = runner.run(phase, messages, context)
    assert outcome.report.status == "applied"
    assert outcome.messages[1:] == messages

    reordered = CallablePhase("reorder", lambda current: [current[1], current[0], {"role": "assistant", "content": "extra"}],
                              preserve_message_count=False, allow_inflation=True)
    assert runner.run(reordered, messages, context).report.status == "rejected"

    duplicate = [messages[0], messages[0]]
    remove = CallablePhase("remove", lambda current: current[:1], preserve_message_count=False)
    outcome = runner.run(remove, duplicate, context)
    assert outcome.report.status == "rejected"
    assert outcome.messages == duplicate


def test_custom_apply_cannot_bypass_protected_message_check():
    class RewritingApply(CallablePhase):
        def apply(self, proposal):
            proposal.messages[0]["content"] = "rewritten"
            return proposal.messages

    messages = [{"role": "system", "content": "trusted policy"}]
    outcome = PhaseRunner().run(
        RewritingApply("late_rewrite", lambda current: current), messages,
        PhaseContext("gpt-4o", ("message:0",)),
    )
    assert outcome.report.status == "rejected"
    assert outcome.messages == messages


def test_tool_result_protection_covers_provider_shapes():
    from copy import deepcopy

    originals = [
        {"role": "tool", "tool_call_id": "read_1", "content": "exact source " * 20},
        {"type": "function_call_output", "call_id": "read_1", "output": "exact source " * 20},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "read_1", "content": "exact source " * 20}]},
    ]
    for original in originals:
        def change(current):
            if current[0].get("type") == "function_call_output":
                current[0]["output"] = "short"
            elif isinstance(current[0].get("content"), list):
                current[0]["content"][0]["content"] = "short"
            else:
                current[0]["content"] = "short"
            return current

        source = [deepcopy(original)]
        outcome = PhaseRunner().run(CallablePhase("rewrite_read", change), source,
                                    PhaseContext("gpt-4o", ("tool_call:read_1",)))
        assert outcome.report.status == "rejected"
        assert outcome.report.error == "protected tool result changed, missing, or reordered"
        assert outcome.messages == [original]


def test_tool_protection_keeps_duplicate_occurrences_and_allows_sibling_text_changes():
    block = {"type": "tool_result", "tool_use_id": "read_1", "content": "exact"}
    messages = [{"role": "user", "content": [block, dict(block), {"type": "text", "text": "verbose " * 20}]}]
    context = PhaseContext("gpt-4o", ("tool_call:read_1",))

    def remove_duplicate(current):
        del current[0]["content"][1]
        return current

    outcome = PhaseRunner().run(CallablePhase("remove", remove_duplicate), messages, context)
    assert outcome.report.status == "rejected"
    assert outcome.messages == messages

    def shorten_sibling(current):
        current[0]["content"][-1]["text"] = "short"
        return current

    outcome = PhaseRunner().run(CallablePhase("shorten", shorten_sibling), messages, context)
    assert outcome.report.status == "applied"
    assert outcome.messages[0]["content"][:2] == messages[0]["content"][:2]


def test_ir_round_trips_native_items_without_inventing_role_fields():
    from copy import deepcopy

    items = [
        {'type': 'function_call', 'call_id': 'lookup_1', 'name': 'lookup', 'arguments': '{}'},
        {'type': 'function_call_output', 'call_id': 'lookup_1', 'output': {'opaque': ['evidence']}},
        {'type': 'reasoning', 'encrypted_content': 'opaque'},
        {'type': 'item_reference', 'id': 'previous_item'},
        {'role': None, 'content': {'future_payload': True}},
        {'role': 7, 'content': 'provider extension'},
    ]
    original = deepcopy(items)
    rendered = Conversation.from_mappings(items).to_mappings()
    assert rendered == original
    rendered[1]['output']['opaque'].clear()
    assert items == original


def test_ir_explicit_role_edit_still_updates_provider_mapping():
    from dataclasses import replace

    from legroom.runtime.ir import Message

    for source in ({'content': 'source'}, {'role': None, 'content': 'source'}, {'role': 'user', 'content': 'source'}):
        message = Message.from_mapping(source)
        edited = replace(message, role='assistant')
        assert edited.to_mapping() == {**source, 'role': 'assistant'}


def test_responses_adapter_compresses_native_lookup_outputs_reversibly():
    import json
    from copy import deepcopy

    from legroom import CompressConfig, compress
    from legroom.compressors.smart_crusher import expand_records

    records = [{'account': i, 'policy': 'Complete audit review is required before deployment approval.'} for i in range(100)]
    source = json.dumps(records)
    call = {'type': 'function_call', 'call_id': 'lookup_1', 'name': 'lookup', 'arguments': '{}'}
    body = {'input': [call, {'type': 'function_call_output', 'call_id': 'lookup_1', 'output': source},
                      {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Find account 73.'}]}],
            'provider_extension': {'opaque': True}}
    original = deepcopy(body)
    adapted = OpenAIResponsesAdapter().parse(body)
    result = compress(adapted.conversation.to_mappings(), config=CompressConfig(protect_recent=0, ccr_enabled=False))
    assert result.tokens_saved > 0
    assert adapted.apply(body, Conversation.from_mappings(result.messages))
    assert body['input'][0] == call
    assert 'role' not in body['input'][1] and 'content' not in body['input'][1]
    assert json.loads(expand_records(body['input'][1]['output'])) == records
    assert body['input'][-1] == original['input'][-1]
    assert body['provider_extension'] == original['provider_extension']


def test_responses_cache_tail_retains_read_metadata_and_skips_fresh_inference(monkeypatch):
    from copy import deepcopy

    from legroom import CompressConfig, compress
    from legroom.compressors.content_router import ContentRouter

    source = 'Fresh file source with literal whitespace  and tabs\t.\n' * 60
    call = {'type': 'function_call', 'call_id': 'read_1', 'name': 'Read', 'arguments': '{"file_path":"source.py"}'}
    body = {'input': [{'role': 'user', 'content': 'Read the file.'}, call,
                      {'type': 'function_call_output', 'call_id': 'read_1', 'output': source}]}
    original = deepcopy(body)
    adapted = OpenAIResponsesAdapter().parse(body, cache_mode=True)
    assert adapted.indices == (1, 2)
    seen = []
    original_compress = ContentRouter.compress

    def record(self, content, *args, **kwargs):
        seen.append(content)
        return original_compress(self, content, *args, **kwargs)

    monkeypatch.setattr(ContentRouter, 'compress', record)
    result = compress(adapted.conversation.to_mappings(), config=CompressConfig(protect_recent=0, read_lifecycle_enabled=False, ccr_enabled=False))
    assert source not in seen
    assert not adapted.apply(body, Conversation.from_mappings(result.messages))
    assert body == original


@pytest.mark.parametrize('insert', [False, True])
@pytest.mark.parametrize('protection', ['message:0', 'tool_call:read_1'])
@pytest.mark.parametrize('before,after', [(True, 1), (1, True), (1, 1.0), (0.0, -0.0), (-0.0, 0.0)])
def test_runtime_protection_rejects_nested_value_type_changes(insert, protection, before, after):
    messages = [{'role': 'tool', 'tool_call_id': 'read_1', 'content': 'Exact evidence. ' * 30,
                 'metadata': {'nested': [{'approved': before}]}}]

    def rewrite(current):
        current[0]['metadata']['nested'][0]['approved'] = after
        if insert:
            current.insert(0, {'role': 'assistant', 'content': 'Inserted note.'})
        return current

    phase = CallablePhase('typed_protected', rewrite, preserve_message_count=not insert, allow_inflation=True)
    outcome = PhaseRunner().run(phase, messages, PhaseContext('gpt-4o', (protection,)))
    assert outcome.report.status == 'rejected'
    assert type(outcome.messages[0]['metadata']['nested'][0]['approved']) is type(before)
    if isinstance(before, float):
        assert outcome.messages[0]['metadata']['nested'][0]['approved'].hex() == before.hex()
    assert outcome.messages == messages


@pytest.mark.parametrize('opaque', [
    {'role': [], 'content': 'opaque role'}, {'role': {}, 'content': 'opaque role'},
    {'type': [], 'role': 'assistant', 'content': 'opaque type'},
    {'type': {}, 'role': 'assistant', 'content': 'opaque type'},
])
def test_responses_adapter_keeps_unrecognized_role_and_type_shapes_opaque(opaque):
    from copy import deepcopy

    body = {'input': [opaque, {'role': 'user', 'content': 'Current question.'}]}
    original = deepcopy(body)
    adapted = OpenAIResponsesAdapter().parse(body)
    assert adapted.indices == (1,)
    assert adapted.conversation.to_mappings() == [body['input'][1]]
    assert adapted.apply(body, adapted.conversation) is False
    assert body == original
