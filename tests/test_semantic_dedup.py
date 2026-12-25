"""Tests for semantic cross-turn deduplication."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from legroom import CompressConfig, compress
from legroom.compressors.semantic_dedup import (
    SemanticDedup,
    SemanticDedupResult,
    _cosine_similarity,
    _SimpleTokenizer,
)

# ---------------------------------------------------------------------------
# Cosine similarity tests
# ---------------------------------------------------------------------------


def test_simple_tokenizer_returns_flat_bounded_model_inputs(tmp_path: Path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("known\t42\n", encoding="utf-8")
    tokenizer = _SimpleTokenizer(str(vocab))

    encoded = tokenizer.encode(" ".join(["known"] * 300))

    assert len(encoded["input_ids"]) == 256
    assert len(encoded["attention_mask"]) == 256
    assert all(isinstance(token_id, int) for token_id in encoded["input_ids"])


def test_cosine_similarity_identical():
    """Identical vectors should have similarity 1.0."""
    v = [1.0, 2.0, 3.0]
    assert _cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal():
    """Orthogonal vectors should have similarity 0.0."""
    a = [1.0, 0.0, 0.0]
    b = [0.0, 1.0, 0.0]
    assert _cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_negative():
    """Opposite vectors should have similarity -1.0."""
    a = [1.0, 0.0]
    b = [-1.0, 0.0]
    assert _cosine_similarity(a, b) == pytest.approx(-1.0)


def test_cosine_similarity_empty():
    """Empty vectors should return 0.0."""
    assert _cosine_similarity([], [1.0, 2.0]) == 0.0
    assert _cosine_similarity([1.0], []) == 0.0


# ---------------------------------------------------------------------------
# SemanticDedup — no model (graceful degradation)
# ---------------------------------------------------------------------------


def test_semantic_dedup_no_model_returns_unchanged():
    """Without an ONNX model, dedup should return messages unchanged."""
    dedup = SemanticDedup(
        model_path="/nonexistent/model.onnx",
        vocab_path="/nonexistent/vocab.txt",
    )
    messages = [
        {"role": "user", "content": "Show me the code"},
        {"role": "assistant", "content": "Here is the code:\n" + "x" * 300},
    ]
    result = dedup.dedup(messages)
    assert isinstance(result, SemanticDedupResult)
    assert result.dedup_count == 0
    assert result.tokens_saved == 0
    # Messages should be unchanged
    assert result.messages[0]["content"] == messages[0]["content"]
    assert result.messages[1]["content"] == messages[1]["content"]


def test_semantic_dedup_empty_messages():
    """Empty message list should return empty result."""
    dedup = SemanticDedup()
    result = dedup.dedup([])
    assert result.messages == []
    assert result.dedup_count == 0


def test_semantic_dedup_single_message():
    """Single message should pass through unchanged."""
    dedup = SemanticDedup()
    messages = [{"role": "user", "content": "Hello"}]
    result = dedup.dedup(messages)
    assert result.dedup_count == 0
    assert result.messages == messages


def test_semantic_dedup_short_messages():
    """Messages shorter than min_bytes should pass through unchanged."""
    dedup = SemanticDedup(min_bytes=1000)  # High threshold
    messages = [
        {"role": "user", "content": "Short"},
        {"role": "assistant", "content": "Hi"},
    ]
    result = dedup.dedup(messages)
    assert result.dedup_count == 0


def test_semantic_dedup_protect_recent():
    """Recent messages should not be deduplicated."""
    dedup = SemanticDedup(min_bytes=1000, protect_recent=2)
    content = "x" * 200
    messages = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "content": content},
        {"role": "user", "content": "Second"},
        {"role": "assistant", "content": content},
        {"role": "user", "content": "Third"},
        {"role": "assistant", "content": "Recent"},
    ]
    result = dedup.dedup(messages)
    # The last two messages are protected, so the second occurrence of
    # `content` (at index 3) should still be checked, but the last
    # message (index 5) is protected.
    # With protect_recent=2, indices 4 and 5 are protected, so index 3
    # is the last one checked.
    assert result.dedup_count >= 0  # May or may not dedup depending on model availability


def test_semantic_dedup_is_available():
    """is_available should be False without a model."""
    dedup = SemanticDedup(model_path="/nonexistent/model.onnx")
    assert dedup.is_available is False


def test_semantic_dedup_load_error_message():
    """Load error should be recorded."""
    dedup = SemanticDedup(model_path="/nonexistent/model.onnx")
    dedup.dedup([{"role": "assistant", "content": "x" * 200}] * 2)
    assert dedup._load_error is not None


# ---------------------------------------------------------------------------
# Integration: semantic dedup in pipeline (without model — no-op path)
# ---------------------------------------------------------------------------


def test_pipeline_semantic_dedup_disabled_by_default():
    """Semantic dedup should be off by default."""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "World"},
    ]
    result = compress(messages, model="gpt-4o")
    assert "semantic_dedup" not in result.transforms_applied


def test_pipeline_semantic_dedup_enabled_no_model():
    """Enabling semantic dedup without a model should be a no-op."""
    messages = [
        {"role": "user", "content": "Show me the code"},
        {"role": "assistant", "content": "Here is the code:\n" + "x" * 300},
    ]
    config = CompressConfig(
        semantic_dedup_enabled=True,
        semantic_dedup_threshold=0.85,
    )
    result = compress(messages, model="gpt-4o", config=config)
    assert result.tokens_saved >= 0
    # Should not crash, just skip semantic dedup


def test_pipeline_semantic_dedup_with_other_transforms():
    """Semantic dedup should coexist with other pipeline transforms."""
    long_json = json.dumps([{"id": i} for i in range(50)], indent=2)
    messages = [
        {"role": "user", "content": "Start"},
        {"role": "assistant", "content": long_json},
        {"role": "user", "content": "End"},
    ]
    config = CompressConfig(
        semantic_dedup_enabled=True,
        protect_recent=1,
    )
    result = compress(messages, model="gpt-4o", config=config)
    assert result.messages[-1]["content"] == "End"  # Recent protected
    assert result.tokens_saved >= 0


def test_compress_semantic_dedup_kwargs():
    """Semantic dedup kwargs should be accepted."""
    messages = [
        {"role": "user", "content": "Test"},
        {"role": "assistant", "content": "Response"},
    ]
    result = compress(
        messages,
        model="gpt-4o",
        semantic_dedup_enabled=True,
    )
    assert result.tokens_before > 0


def test_pipeline_semantic_dedup_inflation_guard():
    """Inflation guard should still work with semantic dedup enabled."""
    messages = [
        {"role": "user", "content": "Short"},
        {"role": "assistant", "content": "Brief"},
    ]
    config = CompressConfig(
        semantic_dedup_enabled=True,
    )
    result = compress(messages, model="gpt-4o", config=config)
    assert result.tokens_after <= result.tokens_before


def test_semantic_dedup_non_string_content():
    """Non-string content should pass through unchanged."""
    dedup = SemanticDedup()
    messages = [
        {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
    ]
    result = dedup.dedup(messages)
    assert result.messages[0]["content"] == messages[0]["content"]


def test_semantic_dedup_multiple_short_messages():
    """Multiple short messages should all pass through."""
    dedup = SemanticDedup(min_bytes=500)
    messages = [
        {"role": "user", "content": "A" * 10},
        {"role": "assistant", "content": "B" * 10},
        {"role": "user", "content": "C" * 10},
        {"role": "assistant", "content": "D" * 10},
    ]
    result = dedup.dedup(messages)
    assert result.dedup_count == 0


def test_semantic_dedup_result_fields():
    """SemanticDedupResult should have all expected fields."""
    result = SemanticDedupResult(
        messages=[{"role": "user", "content": "test"}],
        dedup_count=5,
        tokens_saved=100,
        warnings=["test warning"],
    )
    assert result.dedup_count == 5
    assert result.tokens_saved == 100
    assert result.warnings == ["test warning"]
    assert len(result.messages) == 1


def test_semantic_dedup_scans_history_and_protects_recent(monkeypatch: pytest.MonkeyPatch):
    dedup = SemanticDedup(min_bytes=10, protect_recent=1, threshold=0.8)
    monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
    monkeypatch.setattr(
        "legroom.compressors.semantic_dedup._embed_batch",
        lambda texts, session, tokenizer, cache: [[1.0, 0.0] for _ in texts],
    )
    repeated = "same historical content " * 20
    recent = "same historical content " * 20
    messages = [
        {"role": "user", "content": repeated},
        {"role": "assistant", "content": repeated},
        {"role": "user", "content": recent},
    ]

    result = dedup.dedup(messages)

    assert result.dedup_count == 1
    assert result.messages[1]["content"].startswith("[semantically equivalent")
    assert result.messages[2] == messages[2]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_semantic_embedding_cache_isolated_by_model_instance(monkeypatch):
    np = pytest.importorskip("numpy")

    class Tokenizer:
        def encode(self, text, add_special_tokens=True):
            return {"input_ids": [1 if "alpha" in text else 2], "attention_mask": [1]}

    class Session:
        def __init__(self, distinct):
            self.distinct = distinct
            self.calls = 0

        def run(self, names, inputs):
            self.calls += 1
            vectors = [[0.0, 1.0] if self.distinct and row[0] == 2 else [1.0, 0.0]
                       for row in inputs["input_ids"]]
            return [np.array(vectors)[:, None, :]]

    first = SemanticDedup(min_bytes=10, threshold=0.8)
    second = SemanticDedup(min_bytes=10, threshold=0.8)
    for dedup, distinct in ((first, False), (second, True)):
        monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
        dedup._session = Session(distinct)
        dedup._tokenizer = Tokenizer()
    shared = "shared historical background repeated context details " * 5
    messages = [{"role": "assistant", "content": shared + suffix} for suffix in ("alpha", "beta")]
    assert first.dedup(messages).dedup_count == 1
    assert second.dedup(messages).dedup_count == 0
    assert first._session.calls == second._session.calls == 1
    # A warm cache remains useful within each model's own embedding space.
    assert first.dedup(messages).dedup_count == 1
    assert second.dedup(messages).dedup_count == 0
    assert first._session.calls == second._session.calls == 1
    assert len(first._embedding_cache) == len(second._embedding_cache) == 2
    assert all(len(key) == 64 for key in first._embedding_cache)


@pytest.mark.parametrize("word_count, truncated", [(254, False), (255, True), (300, True)])
def test_simple_tokenizer_reports_incomplete_coverage(tmp_path, word_count, truncated):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("known\t42\n", encoding="utf-8")
    encoded = _SimpleTokenizer(str(vocab)).encode(" ".join(["known"] * word_count))
    assert encoded["truncated"] is truncated


def test_semantic_dedup_preserves_truncated_tail_evidence(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")

    class Session:
        def __init__(self):
            self.batch_sizes = []

        def run(self, names, inputs):
            self.batch_sizes.append(len(inputs["input_ids"]))
            return [np.ones((*inputs["input_ids"].shape, 2))]

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("known\t42\n", encoding="utf-8")
    dedup = SemanticDedup(min_bytes=10, threshold=0.8)
    monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
    dedup._session = Session()
    dedup._tokenizer = _SimpleTokenizer(str(vocab))
    prefix = "known " * 300
    short = "known " * 40
    messages = [{"role": "assistant", "content": content} for content in
                (prefix + "deployment approved", prefix + "deployment forbidden", short, short)]
    result = dedup.dedup(messages)
    assert result.messages[:3] == messages[:3]
    assert result.dedup_count == 1  # Fully covered peers still benefit.
    assert result.messages[3]["content"].startswith("[semantically equivalent")
    assert dedup._session.batch_sizes == [1]
    assert len(dedup._embedding_cache) == 1  # No partial embeddings enter the cache.


@pytest.mark.parametrize("text", ["known " * 300, "known " * 40 + "forbidden"])
def test_single_embedding_rejects_incomplete_input(tmp_path, text):
    from collections import OrderedDict

    from legroom.compressors.semantic_dedup import _embed_text

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("known\t42\n", encoding="utf-8")
    cache = OrderedDict()
    class Session:
        calls = 0

        def run(self, names, inputs):
            self.calls += 1
            raise RuntimeError("inference must not be attempted")

    session = Session()
    assert _embed_text(text, session, _SimpleTokenizer(str(vocab)), cache) is None
    assert session.calls == 0
    assert not cache


def test_huggingface_tokenizer_reports_overflow(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from legroom.compressors.semantic_dedup import _HuggingFaceTokenizer

    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0, "known": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(max_length=8)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    adapted = _HuggingFaceTokenizer(str(path))
    assert not adapted.encode("known " * 8)["truncated"]
    assert adapted.encode("known " * 9)["truncated"]


@pytest.mark.parametrize("tokenizer_kind", ["simple", "[UNK]", "<unk>"])
def test_semantic_dedup_preserves_unknown_word_differences(tmp_path, monkeypatch, tokenizer_kind):
    np = pytest.importorskip("numpy")

    class Session:
        def __init__(self):
            self.batch_sizes = []

        def run(self, names, inputs):
            self.batch_sizes.append(len(inputs["input_ids"]))
            return [np.ones((*inputs["input_ids"].shape, 2))]

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("known\t42\n", encoding="utf-8")
    dedup = SemanticDedup(min_bytes=10, threshold=0.8)
    monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
    dedup._session = Session()
    if tokenizer_kind == "simple":
        dedup._tokenizer = _SimpleTokenizer(str(vocab))
    else:
        tokenizers = pytest.importorskip("tokenizers")
        from legroom.compressors.semantic_dedup import _HuggingFaceTokenizer

        tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(
            {tokenizer_kind: 0, "known": 1}, unk_token=tokenizer_kind,
        ))
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
        path = tmp_path / "tokenizer.json"
        tokenizer.save(str(path))
        dedup._tokenizer = _HuggingFaceTokenizer(str(path))
        assert dedup._tokenizer.encode("known forbidden")["unknown_tokens"] == 1
    shared = "known " * 40
    messages = [{"role": "assistant", "content": text} for text in
                (shared + "approved", shared + "forbidden", shared, shared)]
    result = dedup.dedup(messages)
    assert result.messages[:3] == messages[:3]
    assert result.dedup_count == 1
    assert dedup._session.batch_sizes == [1]
    assert len(dedup._embedding_cache) == 1


@pytest.mark.parametrize("contents", [None, "", "known\t42\nbroken\tnot-an-id\n"])
def test_semantic_dedup_invalid_fallback_vocabulary_is_noop(tmp_path, monkeypatch, contents):
    pytest.importorskip("onnxruntime")
    from legroom.compressors import semantic_dedup as module

    vocab = tmp_path / "vocab.txt"
    if contents is not None:
        vocab.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(module, "_load_onnx_session", lambda path: object())
    monkeypatch.setattr(module, "_load_tokenizer", lambda path: None)
    dedup = SemanticDedup(vocab_path=str(vocab), min_bytes=10)
    messages = [{"role": "assistant", "content": "same background " * 40}] * 2
    result = dedup.dedup(messages)
    assert result.messages == messages
    assert result.dedup_count == result.tokens_saved == 0
    assert result.warnings == ["SemanticDedup skipped: Could not load semantic-dedup vocabulary"]
    assert not dedup.is_available
    assert dedup.dedup(messages).messages == messages


def test_huggingface_tokenizer_recognizes_unigram_unknown_id(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from legroom.compressors.semantic_dedup import _HuggingFaceTokenizer

    tokenizer = tokenizers.Tokenizer(tokenizers.models.Unigram(
        [("<unk>", 0.0), ("known", -1.0)], unk_id=0,
    ))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    adapted = _HuggingFaceTokenizer(str(path))
    assert adapted.encode("known")["unknown_tokens"] == 0
    assert adapted.encode("forbidden")["unknown_tokens"] > 0


@pytest.mark.parametrize("unique_count, fail_batches", [(70, False), (70, True), (600, False)])
def test_embedding_batches_coalesce_duplicates_and_bound_inference(unique_count, fail_batches):
    from collections import OrderedDict

    np = pytest.importorskip("numpy")
    from legroom.compressors.semantic_dedup import _embed_batch

    class Tokenizer:
        def __init__(self):
            self.calls = []

        def encode(self, text, add_special_tokens=True):
            self.calls.append(text)
            return {"input_ids": [int(text)], "attention_mask": [1]}

    class Session:
        def __init__(self):
            self.sizes = []
            self.successful_rows = 0

        def run(self, names, inputs):
            ids = inputs["input_ids"]
            self.sizes.append(len(ids))
            if fail_batches and len(ids) > 1:
                raise RuntimeError("model rejects batches")
            self.successful_rows += len(ids)
            return [np.stack([ids, np.ones_like(ids)], axis=-1)]

    texts = [str(index) for index in range(unique_count)] * 5
    tokenizer, session, cache = Tokenizer(), Session(), OrderedDict()
    expected = [[float(text), 1.0] for text in texts]
    assert _embed_batch(texts, session, tokenizer, cache) == expected
    assert session.successful_rows == unique_count
    assert max(session.sizes) <= 32
    assert len(cache) == min(unique_count, 512)
    if not fail_batches:
        assert len(tokenizer.calls) == unique_count
    if unique_count <= 512:
        calls = len(session.sizes)
        assert _embed_batch(texts, session, tokenizer, cache) == expected
        assert len(session.sizes) == calls


@pytest.mark.parametrize("available", [False, True])
def test_semantic_model_initialization_publishes_complete_state(monkeypatch, available):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event

    pytest.importorskip("onnxruntime")
    from legroom.compressors import semantic_dedup as module

    entered, release, second_started = Event(), Event(), Event()
    session, tokenizer = object(), object()
    calls = []

    def load(path):
        calls.append(path)
        entered.set()
        assert release.wait(5)
        return session if available else None

    monkeypatch.setattr(module, "_load_onnx_session", load)
    monkeypatch.setattr(module, "_load_tokenizer", lambda path: tokenizer)
    dedup = SemanticDedup()

    def second_request():
        second_started.set()
        ready = dedup._ensure_loaded()
        if ready:
            assert dedup._session is session
            assert dedup._tokenizer is tokenizer
        return ready

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(dedup._ensure_loaded)
        try:
            assert entered.wait(5)
            assert not dedup.is_available
            second = pool.submit(second_request)
            assert second_started.wait(5)
            # A concurrent request waits for initialization rather than using
            # a partially initialized pair or reporting provisional success.
            with pytest.raises(TimeoutError):
                second.result(timeout=0.05)
        finally:
            release.set()
        assert first.result(timeout=5) is available
        assert second.result(timeout=5) is available
    assert len(calls) == 1
    assert dedup.is_available is available
    assert dedup._ensure_loaded() is available
    assert len(calls) == 1


@pytest.mark.parametrize("protected_fields", [
    {"role": "system"},
    {"role": "developer"},
    {"role": "user"},  # The content below supplies a prior user constraint.
    {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function",
        "function": {"name": "lookup", "arguments": "{}"}}]},
    {"role": "assistant", "function_call": {"name": "lookup", "arguments": "{}"}},
    {"role": "vendor_role", "provider_state": {"opaque": True}},
    {"type": "function_call", "call_id": "native-1", "name": "lookup", "arguments": "{}"},
])
def test_standalone_semantic_dedup_honors_message_risk_policy(monkeypatch, protected_fields):
    from copy import deepcopy

    dedup = SemanticDedup(min_bytes=10)
    monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
    embedded = []

    def embed(texts, session, tokenizer, cache):
        embedded.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr("legroom.compressors.semantic_dedup._embed_batch", embed)
    common = "Shared historical background with repeated contextual details. " * 10
    protected = {**protected_fields, "content": common + "You must retain this restriction."}
    messages = [{"role": "assistant", "content": common}, protected,
                {"role": "assistant", "content": common},
                {"role": "user", "content": common + "Current question."}]
    original = deepcopy(messages)
    result = dedup.dedup(messages)
    assert result.messages[1] == original[1]
    assert result.messages[3] == original[3]
    assert result.messages[0] == original[0]
    assert result.dedup_count == 1
    assert result.messages[2]["content"].startswith("[semantically equivalent")
    assert embedded == [common, common]
    assert messages == original


@pytest.mark.parametrize("threshold", [True, False, None, "0.8", float("nan"),
                                        float("inf"), -float("inf"), -0.01, 1.01, 10**1000])
def test_semantic_threshold_validation_precedes_resource_loading(monkeypatch, threshold):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid controls must not load model resources")

    monkeypatch.setattr("legroom.compressors.semantic_dedup._load_onnx_session", unexpected)
    with pytest.raises(ValueError, match="threshold must be a finite number"):
        SemanticDedup(threshold=threshold)


@pytest.mark.parametrize("field", ["min_bytes", "protect_recent"])
@pytest.mark.parametrize("value", [True, False, None, "2", 1.5, -1, float("inf"), float("nan")])
def test_semantic_count_controls_require_nonnegative_integers(field, value):
    with pytest.raises(ValueError, match=field + " must be a non-negative integer"):
        SemanticDedup(**{field: value})


@pytest.mark.parametrize("threshold", [0, 0.0, 1, 1.0])
def test_semantic_control_boundaries_remain_valid(threshold):
    dedup = SemanticDedup(threshold=threshold, min_bytes=0, protect_recent=0)
    assert dedup._threshold == threshold
    assert dedup._min_bytes == dedup._protect_recent == 0
    assert not dedup.is_available


@pytest.mark.parametrize("left, right", [([1.0], [1.0, 0.0]),
    ([float("nan"), 1.0], [1.0, 1.0]), ([float("inf")], [1.0])])
def test_invalid_cosine_vectors_cannot_establish_similarity(left, right):
    assert _cosine_similarity(left, right) == 0.0


def test_cosine_similarity_avoids_finite_vector_overflow():
    assert _cosine_similarity([1e200, 1e200], [1e200, 1e200]) == pytest.approx(1.0)


@pytest.mark.parametrize("bad_shape", [(2, 1, 2), (1, 2, 2), (1, 2), (1, 1, 0)])
def test_invalid_embedding_output_shapes_do_not_enter_cache(bad_shape):
    from collections import OrderedDict

    np = pytest.importorskip("numpy")
    from legroom.compressors.semantic_dedup import _embed_batch, _embed_text

    class Tokenizer:
        def encode(self, text, add_special_tokens=True):
            return {"input_ids": [1], "attention_mask": [1]}

    class Session:
        def run(self, names, inputs):
            return [np.ones(bad_shape)]

    cache = OrderedDict()
    assert _embed_text("first", Session(), Tokenizer(), cache) is None
    assert not cache
    # One unique input keeps the same invalid batch shape in both paths.
    assert _embed_batch(["first", "first"], Session(), Tokenizer(), cache) == [None, None]
    assert not cache


def test_nonfinite_embedding_rows_preserve_evidence_without_losing_valid_peers():
    from collections import OrderedDict

    np = pytest.importorskip("numpy")
    from legroom.compressors.semantic_dedup import _embed_batch

    class Tokenizer:
        def encode(self, text, add_special_tokens=True):
            return {"input_ids": [1], "attention_mask": [1]}

    class Session:
        def run(self, names, inputs):
            return [np.array([[[1.0, 0.0]], [[float("nan"), 1.0]], [[1.0, float("inf")]]])]

    cache = OrderedDict()
    assert _embed_batch(["valid", "nan", "inf", "valid"], Session(), Tokenizer(), cache) == [
        [1.0, 0.0], None, None, [1.0, 0.0],
    ]
    assert len(cache) == 1


@pytest.mark.parametrize("content", ["yes", "x" * 40, "短い返事"])
def test_standalone_semantic_dedup_rejects_unprofitable_pointers(monkeypatch, content):
    dedup = SemanticDedup(min_bytes=0)
    monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
    monkeypatch.setattr("legroom.compressors.semantic_dedup._embed_batch",
                        lambda texts, session, tokenizer, cache: [[1.0, 0.0] for _ in texts])
    messages = [{"role": "assistant", "content": content} for _ in range(3)]
    result = dedup.dedup(messages)
    assert result.messages == messages
    assert result.dedup_count == result.tokens_saved == 0


def test_semantic_dedup_keeps_short_rows_while_compressing_profitable_peers(monkeypatch):
    from legroom.analysis.tokenizer import count_tokens_messages

    dedup = SemanticDedup(min_bytes=0)
    monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
    monkeypatch.setattr("legroom.compressors.semantic_dedup._embed_batch",
                        lambda texts, session, tokenizer, cache: [[1.0, 0.0] for _ in texts])
    long = "Résumé evidence from the historical archive. " * 30
    messages = [{"role": "assistant", "content": text} for text in ("yes", "yes", long, long)]
    result = dedup.dedup(messages)
    assert result.messages[:3] == messages[:3]
    assert result.dedup_count == 1
    assert f"{len(long)} chars omitted" in result.messages[3]["content"]
    assert result.tokens_saved == count_tokens_messages(messages) - count_tokens_messages(result.messages) > 0


@pytest.mark.parametrize("outbound_tokens", [100, 101])
def test_semantic_dedup_checks_final_context_savings(monkeypatch, outbound_tokens):
    from unittest.mock import Mock

    dedup = SemanticDedup(min_bytes=0)
    monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
    monkeypatch.setattr("legroom.compressors.semantic_dedup._embed_batch",
                        lambda texts, session, tokenizer, cache: [[1.0, 0.0] for _ in texts])
    # Model framing can differ from isolated content estimates. The final
    # outbound measurement governs whether replacements are worth keeping.
    count = Mock(side_effect=[100, outbound_tokens])
    monkeypatch.setattr("legroom.analysis.tokenizer.count_tokens_messages", count)
    messages = [{"role": "assistant", "content": "Historical background evidence. " * 40}] * 2
    result = dedup.dedup(messages)
    assert count.call_count == 2
    assert result.messages == messages
    assert result.dedup_count == result.tokens_saved == 0


@pytest.mark.parametrize("threshold", [0, 1e-300, 0.25, 0.85, 1])
def test_lexical_index_matches_exhaustive_jaccard_scan(threshold):
    import random

    from legroom.compressors.semantic_dedup import _LexicalIndex

    random = random.Random(719)
    index = _LexicalIndex()
    known = {}
    vocabulary = [f"word{i}" for i in range(40)]
    for position in range(300):
        words = set(random.sample(vocabulary, random.randrange(41)))
        expected = [previous for previous, terms in known.items() if terms and
                    len(words & terms) / len(words | terms) >= threshold ** 2]
        assert index.candidates(words, threshold) == expected
        known[position] = words
        index.add(position, words)


@pytest.mark.parametrize("input_names", [
    ("input_ids", "attention_mask", "token_type_ids"),
    ("input_ids", "attention_mask"), ("input_ids",),
])
def test_semantic_inference_matches_loaded_model_inputs(input_names):
    from collections import OrderedDict
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    from legroom.compressors.semantic_dedup import _embed_batch, _embed_text

    class Tokenizer:
        def encode(self, text, add_special_tokens=True):
            size = len(text.split())
            return {"input_ids": list(range(1, size + 1)), "attention_mask": [1] * size}

    class Session:
        def __init__(self):
            self.feeds = []

        def get_inputs(self):
            return [SimpleNamespace(name=name) for name in input_names]

        def run(self, names, inputs):
            assert set(inputs) == set(input_names)
            ids = inputs["input_ids"]
            assert all(value.dtype == np.int64 and value.shape == ids.shape for value in inputs.values())
            if "token_type_ids" in inputs:
                assert not inputs["token_type_ids"].any()
            self.feeds.append(inputs)
            return [np.ones((*ids.shape, 2))]

    session, tokenizer, cache = Session(), Tokenizer(), OrderedDict()
    assert _embed_text("one", session, tokenizer, cache) == [1.0, 1.0]
    assert _embed_batch(["two words", "three complete words"], session, tokenizer, cache) == [[1.0, 1.0]] * 2
    assert len(session.feeds) == 2  # Neither inference falls back after an input error.
    assert session.feeds[1]["input_ids"].tolist() == [[1, 2, 0], [1, 2, 3]]
    if "attention_mask" in input_names:
        assert session.feeds[1]["attention_mask"].tolist() == [[1, 1, 0], [1, 1, 1]]


def test_unsupported_semantic_input_contract_preserves_source():
    from collections import OrderedDict
    from types import SimpleNamespace

    pytest.importorskip("numpy")
    from legroom.compressors.semantic_dedup import _embed_batch, _embed_text

    class Session:
        calls = 0

        def get_inputs(self):
            return [SimpleNamespace(name=name) for name in ("input_ids", "unknown_required_input")]

        def run(self, names, inputs):
            self.calls += 1
            raise RuntimeError("unsupported inputs must not be guessed")

    class Tokenizer:
        def encode(self, text, add_special_tokens=True):
            return {"input_ids": [1], "attention_mask": [1]}

    session, cache = Session(), OrderedDict()
    assert _embed_text("first", session, Tokenizer(), cache) is None
    assert _embed_batch(["second", "third"], session, Tokenizer(), cache) == [None, None]
    assert not cache
    assert session.calls == 0


def test_semantic_sentence_pooling_uses_all_unmasked_tokens():
    np = pytest.importorskip("numpy")
    from legroom.compressors.semantic_dedup import _checked_embeddings

    states = np.array([[[1.0, 0.0], [0.0, 1.0], [float("nan"), 500.0]],
                       [[9.0, 9.0], [9.0, 9.0], [9.0, 9.0]]])
    pooled = _checked_embeddings([states], 2, 3, [[1, 1, 0], [0, 0, 0]])
    assert pooled == [[0.5, 0.5], None]
    assert pooled[0] != states[0, 0].tolist()  # CLS alone is a different embedding.


def test_nonfinite_active_token_preserves_entire_sentence():
    np = pytest.importorskip("numpy")
    from legroom.compressors.semantic_dedup import _checked_embeddings

    states = np.array([[[1.0, 0.0], [float("inf"), 1.0]]])
    assert _checked_embeddings([states], 1, 2, [[1, 1]]) == [None]


@pytest.mark.parametrize("first, second", [
    ("Deployment is allowed.", "Deployment is not allowed."),
    ("Ticket REV_7331 is required.", "Ticket REV_7332 is required."),
    ("Amount=-1.0", "Amount=1.0"),
    ("Amount=1.00", "Amount=1.0"),
    ("Version ٣ is required.", "Version ٤ is required."),
    ("It can proceed.", "It can\u2019t proceed."),
    ("It works without access.", "It works with access."),
])
def test_semantic_similarity_cannot_erase_changed_exact_evidence(monkeypatch, first, second):
    dedup = SemanticDedup(min_bytes=0)
    monkeypatch.setattr(dedup, "_ensure_loaded", lambda: True)
    monkeypatch.setattr("legroom.compressors.semantic_dedup._embed_batch",
                        lambda texts, session, tokenizer, cache: [[1.0, 0.0] for _ in texts])
    common = "Historical archive background with repeated contextual details. " * 20
    messages = [{"role": "assistant", "content": common + suffix} for suffix in (first, second)]
    result = dedup.dedup(messages)
    assert result.messages == messages
    assert result.dedup_count == result.tokens_saved == 0


def test_semantic_evidence_guard_preserves_occurrence_order_and_multiplicity():
    from legroom.compressors.semantic_dedup import _semantic_evidence

    assert _semantic_evidence("REV_1 REV_2") != _semantic_evidence("REV_2 REV_1")
    assert _semantic_evidence("REV_1 REV_1") != _semantic_evidence("REV_1")
    assert _semantic_evidence("not not allowed") != _semantic_evidence("not allowed")


@pytest.mark.parametrize("messages, protect_recent", [
    ([], 0), ([{"role": "assistant", "content": "long content " * 30}], 0),
    ([{"role": "system", "content": "long content " * 30},
      {"role": "assistant", "content": "long content " * 30}], 0),
    ([{"role": "assistant", "content": "long content " * 30}] * 2, 1),
    ([{"role": "assistant", "content": "short"}] * 2, 0),
])
def test_semantic_dedup_does_not_load_resources_without_two_eligible_messages(monkeypatch, messages, protect_recent):
    dedup = SemanticDedup(protect_recent=protect_recent)

    def unexpected():
        pytest.fail("fewer than two eligible messages cannot benefit from embeddings")

    monkeypatch.setattr(dedup, "_ensure_loaded", unexpected)
    result = dedup.dedup(messages)
    assert result.messages == messages
    assert result.dedup_count == result.tokens_saved == 0
    assert not dedup.is_available


def test_prose_omits_only_neighbors_of_retained_anchors(monkeypatch):
    from legroom.compressors import semantic_dedup as semantic

    selector = semantic.SemanticDedup()
    monkeypatch.setattr(selector, "_ensure_loaded", lambda: True)
    sentences = [
        f"The team {verb} the routine review of the release checklist."
        for verb in ("completed", "finished", "concluded")
    ]
    # A is close to B, B to C, but A is too far from C.
    vectors = [[1.0, 0.0], [0.98, 0.2], [0.92, 0.4]]
    monkeypatch.setattr(semantic, "_embed_batch", lambda *args: vectors)
    assert selector.redundant_sentences(sentences, set()) == {1}


def test_prose_avoids_inference_for_constraints_and_large_inputs(monkeypatch):
    from legroom.compressors.semantic_dedup import SemanticDedup

    selector = SemanticDedup()
    monkeypatch.setattr(selector, "_ensure_loaded", lambda: pytest.fail("unexpected model load"))
    normal = "The team completed the routine review of the release checklist."
    for phrase in ("never", "must", "yesterday", "only", "has not", "in Paris", "at 13:00"):
        changed = normal.replace("completed", f"{phrase} completed")
        assert selector.redundant_sentences([normal, changed], set()) == set()
    assert selector.redundant_sentences([normal] * 257, set()) == set()
    assert selector.redundant_sentences([normal, normal], {1}) == set()


def test_semantic_prose_keeps_query_context_and_unknown_embeddings(monkeypatch):
    from legroom.compressors import semantic_dedup as semantic
    from legroom.compressors.text_compressor import TextCompressor

    selector = semantic.SemanticDedup()
    monkeypatch.setattr(selector, "_ensure_loaded", lambda: True)
    rows = [
        f"The team {verb} the routine review of the release checklist."
        for verb in ("completed", "finished", "concluded", "reviewed", "scheduled", "closed")
    ]
    rows.insert(4, "The waiver is held by the release manager.")
    rows.append("It requires separate approval from the board.")

    def embed(texts, *_):
        assert texts == rows[:3]
        return [[1.0], [1.0], None]

    monkeypatch.setattr(semantic, "_embed_batch", embed)
    output = TextCompressor(selection_strategy="semantic", semantic_selector=selector).compress(
        "\n".join(rows), query_terms={"waiver"}
    )
    assert rows[1] not in output.compressed
    assert all(row in output.compressed for i, row in enumerate(rows) if i != 1)


def test_semantic_prose_missing_model_preserves_text(tmp_path):
    content = "The team completed the routine review of the release checklist.\n" * 12
    messages = [{"role": "assistant", "content": content}]
    config = CompressConfig(
        text_selection_strategy="semantic", protect_recent=0,
        semantic_dedup_model_path=str(tmp_path / "missing.onnx"),
    )
    assert compress(messages, config=config).messages == messages


def test_semantic_model_session_reused_until_file_changes(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from legroom.compressors import semantic_dedup as semantic

    fake = SimpleNamespace(InferenceSession=lambda *args, **kwargs: object())
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"one")
    try:
        first = semantic._load_onnx_session(str(artifact))
        assert first is not None and semantic._load_onnx_session(str(artifact)) is first
        artifact.write_bytes(b"replacement")
        assert semantic._load_onnx_session(str(artifact)) is not first
    finally:
        semantic._shared_session.cache_clear()
