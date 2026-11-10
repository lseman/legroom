"""ML span reconstruction contracts, independent of downloaded model weights."""

import re

import pytest

from legroom.compressors import ml_compressor as module
from legroom.compressors.ml_compressor import MLTextCompressor


@pytest.fixture
def scored_compressor(monkeypatch):
    monkeypatch.setattr(module, "_HAS_ML", True)
    compressor = object.__new__(MLTextCompressor)
    compressor._session = object()
    compressor._tokenizer = object()
    compressor._retention_threshold = 0.5
    compressor._min_compression_ratio = 0.1
    compressor._min_run_length = 4

    def score(content):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", content)]
        return offsets, [0.1] * len(offsets), 1

    monkeypatch.setattr(compressor, "_score", score)
    return compressor


def test_source_slices_preserve_exact_unicode_and_protected_values(scored_compressor):
    content = "Café 東京 résumé INV_842 /srv/data.csv 17003 USD never " + "routine background discussion " * 50
    # The prefix is high-confidence source evidence, including Unicode.
    original_score = scored_compressor._score

    def score(text):
        offsets, scores, windows = original_score(text)
        scores[:3] = [1.0] * 3
        return offsets, scores, windows

    scored_compressor._score = score
    result = scored_compressor.compress(content)
    assert result.compressed.startswith("Café 東京 résumé INV_842 /srv/data.csv 17003")
    assert "never" in result.compressed
    assert result.tokens_saved > 0
    assert result.metadata["removed_spans"] == 1


def test_minimum_savings_is_acceptance_gate_not_score_percentile(scored_compressor):
    content = "INV_842 " * 200 + "routine background discussion " * 20
    scored_compressor._min_compression_ratio = 0.9
    result = scored_compressor.compress(content)
    assert result.compressed == content
    assert result.strategy == "ml_compressor_noop"


def test_threshold_direction_and_no_inflation(scored_compressor):
    content = "Background explanatory text " * 40
    offsets, _, windows = scored_compressor._score(content)
    scored_compressor._score = lambda _: (offsets, [0.6] * len(offsets), windows)
    assert scored_compressor.compress(content).compressed == content
    scored_compressor._retention_threshold = 0.7
    assert scored_compressor.compress(content).tokens_saved > 0
    assert scored_compressor.compress("tiny text").tokens_saved == 0


def test_model_failure_retains_entire_document(scored_compressor):
    def failed(_):
        raise RuntimeError("backend failure")

    scored_compressor._score = failed
    content = "Important tail evidence " * 200
    result = scored_compressor.compress(content)
    assert result.compressed == content
    assert result.strategy == "ml_compressor_fallback"


def test_partial_subword_is_never_removed(scored_compressor):
    content = "Extraordinary " + "background discussion " * 40 + "INV_842"
    # A high-score prefix of Extraordinary makes removing the remaining
    # subword unsafe; the complete word must survive.
    scored_compressor._score = lambda _: (
        [(0, 5), (5, 13), (14, 40), (40, 100), (100, len(content) - 7), (len(content) - 7, len(content))],
        [0.9, 0.1, 0.1, 0.1, 0.1, 0.9], 1,
    )
    result = scored_compressor.compress(content)
    assert "Extraordinary" in result.compressed
    assert "INV_842" in result.compressed
    assert result.tokens_saved > 0


def test_invalid_offsets_fail_open(scored_compressor):
    scored_compressor._score = lambda _: ([(0, 9999)], [0.1], 1)
    assert scored_compressor.compress("evidence").strategy == "ml_compressor_fallback"


@pytest.mark.parametrize("kwargs", [
    {"retention_threshold": -1}, {"retention_threshold": float("nan")},
    {"min_compression_ratio": 1}, {"min_run_length": 0},
    {"max_sequence_length": 3}, {"max_sequence_length": 8, "window_overlap": 8},
])
def test_invalid_configuration_rejected_before_loading(kwargs):
    with pytest.raises(ValueError):
        MLTextCompressor(**kwargs)


def test_windows_cover_tail_and_merge_confidence_using_special_mask():
    np = pytest.importorskip("numpy")
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "alpha": 4}, unk_token="[UNK]",
    ))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] [PAD] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2), ("[PAD]", 3)],
    )
    calls = []

    class Session:
        def run(self, names, inputs):
            assert names == ["final_scores"]
            assert inputs["input_ids"].shape[1] <= 8
            calls.append(inputs)
            values = np.full(inputs["input_ids"].shape, 0.9)
            values[0, 2] = 0.1  # first real token has low confidence per window
            return [values]

    compressor = object.__new__(MLTextCompressor)
    compressor._tokenizer = tokenizer
    compressor._session = Session()
    compressor._max_sequence_length = 8
    compressor._window_overlap = 2
    offsets, scores, windows = compressor._score("alpha " * 20)
    assert len(offsets) == len(scores) == 20
    assert windows == len(calls) > 1
    assert scores[0] == pytest.approx(0.1)
    assert all(score == pytest.approx(0.9) for score in scores[1:])
    assert offsets[-1] == (114, 119)


@pytest.mark.parametrize("invalid", ["shape", "nan", "range"])
def test_invalid_model_scores_fail_open(scored_compressor, invalid):
    np = pytest.importorskip("numpy")
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()

    class Session:
        def run(self, names, inputs):
            if invalid == "shape":
                return [np.ones((1, 1, 2))]
            value = float("nan") if invalid == "nan" else 2.0
            return [np.full(inputs["input_ids"].shape, value)]

    scored_compressor._tokenizer = tokenizer
    scored_compressor._session = Session()
    scored_compressor._max_sequence_length = 8
    scored_compressor._window_overlap = 2
    scored_compressor._score = MLTextCompressor._score.__get__(scored_compressor)
    result = scored_compressor.compress("Original tail evidence " * 20)
    assert result.strategy == "ml_compressor_fallback"
    assert result.tokens_saved == 0


def test_retained_unicode_subword_owns_shared_character_offsets(scored_compressor):
    content = "background discussion " * 40 + "京"
    end = len(content)
    scored_compressor._score = lambda _: (
        [(0, 50), (50, 100), (100, end - 1), (end - 1, end), (end - 1, end)],
        [0.1, 0.1, 0.1, 0.1, 0.9], 1,
    )
    result = scored_compressor.compress(content)
    assert result.compressed.endswith("京")
    assert result.tokens_saved > 0


def test_local_onnx_model_scores_overlapping_windows():
    import os
    from pathlib import Path

    if os.environ.get("LEGROOM_TEST_ML_MODEL") != "1":
        pytest.skip("set LEGROOM_TEST_ML_MODEL=1 to exercise local ONNX weights")
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    root = Path(__file__).parents[1]
    compressor = MLTextCompressor(
        model_path=str(root / "models/kompress-v2-base/onnx/kompress-fp32.onnx"),
        tokenizer_path=str(root / "models/kompress-v2-base/tokenizer.json"),
        retention_threshold=0.9, max_sequence_length=128, window_overlap=16,
    )
    assert compressor._session is not None
    content = "The deployment completed successfully. " + (
        "For completeness, this paragraph provides additional background about "
        "routine processing and the general workflow. " * 20
    ) + " Never retry the transfer. Invoice INV_842 stays at 17003 USD in /srv/data.csv. Zephyr must remain disabled until the audit completes!"
    result = compressor.compress(content, query_terms={"zephyr"})
    assert "Zephyr must remain disabled until the audit completes!" in result.compressed
    assert result.strategy in {"ml_compressor", "ml_compressor_noop"}
    assert result.metadata["windows"] > 1
    for evidence in ("Never", "INV_842", "17003", "/srv/data.csv"):
        assert evidence in result.compressed
    assert result.tokens_saved >= 0


def test_ml_protects_complete_query_sentences(scored_compressor):
    evidence = "Zephyr must remain disabled until the audit completes!"
    content = "Background explanatory discussion. " * 60 + evidence
    result = scored_compressor.compress(content, query_terms={"zephyr"})
    assert evidence in result.compressed
    assert result.tokens_saved > 0


def test_router_passes_query_protection_and_preserves_original_accounting():
    from legroom.compressors.compressor_registry import CompressOutput
    from legroom.compressors.content_router import ContentRouter

    calls = []

    class ML:
        def compress(self, content, source_hint, model, query_terms=None):
            calls.append(query_terms)
            return CompressOutput("Zephyr must remain disabled!", 60, 10, "ml_compressor")

    class Text:
        def compress(self, *args):
            return CompressOutput("Intermediate text. Zephyr must remain disabled!", 100, 60, "text_compressor")

    router = ContentRouter()
    router._ml_compressor = ML()
    router._text_compressor = Text()
    result = router._compress_text("Original text", "text", "gpt-4o", {"zephyr"})
    assert calls == [{"zephyr"}]
    assert result.original_token_count == 100
    assert result.compressed_token_count == 10
    assert result.content_type == "text"
    assert result.metadata["precompression_strategy"] == "text_compressor"


def test_model_resources_reused_and_invalidated_when_files_change(monkeypatch, tmp_path):
    from types import SimpleNamespace

    model_path = tmp_path / "model.onnx"
    tokenizer_path = tmp_path / "tokenizer.json"
    model_path.write_bytes(b"first model")
    tokenizer_path.write_bytes(b"tokenizer")
    calls = []

    class Tokenizer:
        @classmethod
        def from_file(cls, path):
            return cls()

        def no_truncation(self):
            pass

        def no_padding(self):
            pass

    def load(path, **kwargs):
        calls.append(path)
        return object()

    module._load_resources.cache_clear()
    monkeypatch.setattr(module, "_HAS_ML", True)
    monkeypatch.setattr(module, "ort", SimpleNamespace(InferenceSession=load), raising=False)
    monkeypatch.setattr(module, "HfTokenizer", Tokenizer, raising=False)
    try:
        first = MLTextCompressor(str(model_path), str(tokenizer_path))
        second = MLTextCompressor(str(model_path), str(tokenizer_path), retention_threshold=0.9)
        assert first._session is second._session
        assert len(calls) == 1
        model_path.write_bytes(b"replacement model")
        third = MLTextCompressor(str(model_path), str(tokenizer_path))
        assert third._session is not first._session
        assert len(calls) == 2
    finally:
        module._load_resources.cache_clear()


def test_protected_messages_never_enter_content_compression(monkeypatch):
    from legroom import CompressConfig
    from legroom.runtime.pipeline import CompressPhase

    messages = [
        {"role": "system", "content": "Immutable instructions " * 40},
        {"role": "tool", "tool_call_id": "old", "content": "Old context " * 40},
        {"role": "assistant", "content": "Recent context " * 40},
        {"role": "user", "content": "Current question " * 40},
    ]
    phase = CompressPhase()
    visited = []

    def process(message, query_terms, model):
        visited.append(message)
        return {**message, "content": "compressed"}

    monkeypatch.setattr(phase, "_compress_single", process)
    result = phase.apply(messages, CompressConfig(protect_recent=2))
    assert visited == [messages[1]]
    assert result[0] == messages[0]
    assert result[2:] == messages[2:]
    assert result[1]["content"] == "compressed"
