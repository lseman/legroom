"""Check work avoided by the pipeline without relying on wall-clock thresholds."""

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import pytest

from legroom import CompressConfig, compress
from legroom.analysis.tokenizer import count_tokens_messages
from legroom.compressors import text_compressor
from legroom.compressors.tool_schema_compressor import ToolSchemaCompressor
from legroom.runtime import phases, pipeline


def test_unchanged_conversation_counted_once(monkeypatch):
    counts = []

    def count(messages, model):
        counts.append(count_tokens_messages(messages, model))
        return counts[-1]

    monkeypatch.setattr(pipeline, "count_tokens_messages", count)
    monkeypatch.setattr(phases, "count_tokens_messages", count)
    result = compress([{"role": "user", "content": "Question?"}])
    assert counts == [result.tokens_before]
    assert result.tokens_after == result.tokens_before
    reports = result.metadata["phase_reports"]
    assert len(reports) == 6
    assert all(report["status"] == "skipped" for report in reports)
    assert all(report["tokens_after"] == result.tokens_before for report in reports)


def test_counts_follow_changed_and_rejected_proposals(monkeypatch):
    def inflate(self, messages, model):
        messages[0]["content"] *= 100
        return messages

    monkeypatch.setattr(pipeline.TransformPipeline, "_compress_tool_schemas", inflate)
    messages = [
        {"role": "assistant", "content": "<think>" + "reasoning " * 50 + '</think>{"tools":[]}'}
    ]
    result = compress(messages, config=CompressConfig(compress_enabled=False, protect_recent=0))
    reports = result.metadata["phase_reports"]
    assert (
        next(r for r in reports if r["name"] == "tool_schema_compression")["status"] == "rejected"
    )
    assert result.messages[0]["content"] == '{"tools":[]}'
    assert result.tokens_before == count_tokens_messages(messages)
    assert result.tokens_after == count_tokens_messages(result.messages) < result.tokens_before
    assert all(a["tokens_after"] == b["tokens_before"] for a, b in pairwise(reports))


@pytest.mark.parametrize("schema", ['{"tools": [ ]}', '[ { "name": "long" } ]'])
def test_schema_candidates_allow_both_formats(schema):
    assert ToolSchemaCompressor.has_candidates([{"content": "prefix " * 20 + schema}])


def test_local_small_batch_inline_and_parallel_output_order(monkeypatch):
    pools = []

    def pool(**kwargs):
        pools.append(kwargs)
        return ThreadPoolExecutor(**kwargs)

    monkeypatch.setattr(pipeline, "ThreadPoolExecutor", pool)
    phase = pipeline.CompressPhase()
    config = CompressConfig(protect_recent=0)
    messages = [{"role": "tool", "content": str(i)} for i in range(12)]
    assert phase.apply(messages[:3], config) == messages[:3]
    assert pools == []
    assert phase.apply(messages, config) == messages
    assert len(pools) == 1


@pytest.mark.parametrize("strategy", ["tfidf", "mmr"])
def test_no_ranking_when_evidence_fills_budget(monkeypatch, strategy):
    def unexpected_ranking(sentences):
        pytest.fail("No room for ranked sentences")

    monkeypatch.setattr(text_compressor, "_score_sentences", unexpected_ranking)
    source = "\n".join([f"Routine task {i} finished normally." for i in range(20)])
    evidence = "Zephyr requires explicit approval."
    compressor = text_compressor.TextCompressor(
        min_sentences=1, max_sentences=1, selection_strategy=strategy
    )
    result = compressor.compress(source + "\n" + evidence, query_terms={"zephyr"})
    assert evidence in result.compressed
    assert result.tokens_saved > 0


def test_llama_pipeline_reuses_shared_prefix_without_retokenizing_for_diagnostics():
    from legroom.runtime.stable_prefix import StablePrefixCache

    cache = StablePrefixCache(maxsize=2)
    config = CompressConfig(backend="llama_cpp", stable_prefix_cache_enabled=True)
    system = {"role": "system", "content": "Keep  this\tspacing."}
    for prompt in ("First question", "Next question"):
        messages = [system, {"role": "user", "content": prompt}]
        result = compress(messages, config=config, shared_prefix_cache=cache)
        assert result.messages == messages
        names = {report["name"] for report in result.metadata["phase_reports"]}
        assert "json_canonicalization" in names
        assert names.isdisjoint({"token_normalization", "token_boundary_alignment"})
    assert cache.metrics.misses == cache.metrics.hits == 1


def test_repeated_provider_fields_counted_once_per_request(monkeypatch):
    from legroom.analysis import tokenizer

    calls = []
    original = tokenizer.count_tokens

    def count(text, model):
        calls.append(text)
        return original(text, model)

    monkeypatch.setattr(tokenizer, "count_tokens", count)
    messages = [
        {"role": "user", "content": [{"type": "text", "text": str(i)}]}
        for i in range(10)
    ]
    messages[0]["content"][0]["extra"] = True
    for model in ("gpt-4o", "gpt-4"):
        calls.clear()
        total = count_tokens_messages(messages, model)
        assert calls.count("user") == calls.count('{"type":"text"}') == 1
        assert calls.count('{"extra":true,"type":"text"}') == 1
        assert total == 33 + 10 * original("user", model) + sum(
            original(str(i), model) for i in range(10)
        ) + 9 * original('{"type":"text"}', model) + original('{"extra":true,"type":"text"}', model)


@pytest.mark.parametrize("nested_first", [False, True])
def test_phase_snapshot_preserves_shared_messages(nested_first):
    flat = {"role": "user", "content": "hello"}
    nested = {"role": "assistant", "metadata": [flat]}
    messages = [flat, flat, nested]
    if nested_first:
        messages.reverse()
    snapshot = phases._copy_messages(messages)
    if nested_first:
        snapshot.reverse()
    assert snapshot[0] is snapshot[1] is snapshot[2]["metadata"][0]
    snapshot[0]["content"] = "changed"
    snapshot[2]["metadata"].clear()
    assert flat["content"] == "hello"
    assert nested["metadata"] == [flat]


def test_sparse_phase_recounts_only_changed_items(monkeypatch):
    messages = [{"role": "user", "content": str(i)} for i in range(100)]
    messages[-1] = {"type": "function_call_output", "output": "unchanged"}
    candidate = list(messages)
    candidate[1] = {"role": "user", "content": "changed content"}
    counted = []

    def count(items, model, *, protocol):
        counted.append((len(items), protocol))
        return count_tokens_messages(items, model, protocol=protocol)

    monkeypatch.setattr(phases, "count_tokens_messages", count)
    result = phases._proposal_count(messages, candidate, "gpt-4o", count_tokens_messages(messages))
    assert result == (False, count_tokens_messages(candidate))
    assert counted == [(1, "openai_responses")] * 2


def test_sparse_protocol_change_recounts_unchanged_items():
    messages = [{"role": "assistant", "type": "reasoning", "summary": "details"}] * 8
    candidate = list(messages)
    candidate[0] = {"type": "function_call_output", "output": "result"}
    for before, after in ((messages, candidate), (candidate, messages)):
        assert phases._proposal_count(before, after, "gpt-4o", count_tokens_messages(before)) == (
            False, count_tokens_messages(after)
        )


def test_prefix_hit_preserves_later_system_message_order_and_skips_recount(monkeypatch):
    from legroom.runtime.stable_prefix import StablePrefixCache

    cache = StablePrefixCache()
    config = CompressConfig(backend="llama_cpp", stable_prefix_cache_enabled=True)
    messages = [
        {"role": "system", "content": "First instruction"},
        {"role": "user", "content": "Start"},
        {"role": "system", "content": "Later instruction"},
        {"role": "user", "content": "Continue"},
    ]
    compress(messages, config=config, shared_prefix_cache=cache)
    count = []
    def track(items, model):
        count.append(len(items))
        return count_tokens_messages(items, model)

    monkeypatch.setattr(pipeline, "count_tokens_messages", track)
    result = compress(messages, config=config, shared_prefix_cache=cache)
    assert cache.metrics.hits == 1
    assert result.messages == messages
    assert count == [len(messages)]


def test_compression_and_dedup_share_one_isolated_snapshot(monkeypatch):
    snapshots = []
    original_copy = phases._copy_messages

    def track(items):
        snapshots.append(len(items))
        return original_copy(items)

    monkeypatch.setattr(phases, "_copy_messages", track)
    messages = [
        {"role": "assistant", "content": "OK", "metadata": {"ids": [i]}}
        for i in range(50)
    ]
    result = compress(messages, config=CompressConfig(protect_recent=0, ccr_enabled=False))
    assert snapshots == [len(messages)]
    assert result.messages == messages
    result.messages[0]["metadata"]["ids"].clear()
    assert messages[0]["metadata"]["ids"] == [0]


def test_custom_compression_mutation_then_failure_rolls_back(monkeypatch):
    def mutate(self, msg, *args, **kwargs):
        msg["metadata"]["ids"].clear()
        raise RuntimeError("custom compressor failed")

    monkeypatch.setattr(pipeline.CompressPhase, "_compress_single", mutate)
    messages = [{"role": "assistant", "content": "hello", "metadata": {"ids": [1]}}]
    result = compress(messages, config=CompressConfig(protect_recent=0))
    assert messages[0]["metadata"]["ids"] == [1]
    assert result.messages == messages
    assert any("custom compressor failed" in warning for warning in result.warnings)


def test_block_rewrite_copies_only_changed_path():
    phase = pipeline.CompressPhase()
    text = "repeated content " * 100
    phase._cache.put(text, "short", namespace=phase._result_namespace(text, set(), "gpt-4o", None))
    opaque = {"type": "opaque", "data": [1, 2]}
    message = {"role": "assistant", "content": [opaque, {"type": "text", "text": text}]}
    result = phase._compress_single(message, set(), "gpt-4o")
    assert result["content"][0] is opaque
    assert result["content"][1]["text"] == "short"
    assert message["content"][1]["text"] == text
    assert phase._compress_single(result, set(), "gpt-4o") is result
