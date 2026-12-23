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
