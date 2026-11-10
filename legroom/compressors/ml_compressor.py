"""ONNX token-retention scoring with source-preserving span compression."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

from ..analysis.query_relevance import distinguishing_query_terms, query_relevance
from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput
from .text_compressor import _split_sentences

try:
    import onnxruntime as ort
    from tokenizers import Tokenizer as HfTokenizer
    _HAS_ML = True
except ImportError:
    _HAS_ML = False

logger = logging.getLogger(__name__)
_COMPRESS_MARKER = "[COMPRESSED:~{chars} chars of technical details replaced]"
# Protect exact values/identifiers and negation independently of model confidence.
# Whole non-whitespace units protect subwords in paths, URLs, and identifiers.
_MUST_KEEP_RE = re.compile(r"\S*[\d/@_\\]\S*|\b(?:no|not|never|neither|without|cannot|mustn't|don't)\b", re.I)


_RESOURCE_LOCK = Lock()


@lru_cache(maxsize=1)
def _load_resources(
    model_path: str, tokenizer_path: str,
    model_revision: tuple[int, int], tokenizer_revision: tuple[int, int],
) -> tuple[Any, Any]:
    """Reuse one immutable model/tokenizer pair across request-local pipelines.

    File revisions invalidate a replaced artifact. Exceptions are not cached,
    so installing missing/corrected artifacts can recover on the next request.
    The caller holds a lock to avoid duplicate cold loads under concurrency.
    """
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    tokenizer = HfTokenizer.from_file(tokenizer_path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return session, tokenizer


class MLTextCompressor:
    """Compress low-confidence spans without decoding or truncating source text.

    The model contract is ``final_scores``: P(keep), shaped [1, sequence].
    Special tokens come from the tokenizer mask, not assumed CLS/SEP positions.
    Long documents are scored in overlapping windows; the maximum confidence
    across windows wins. Retained characters are sliced from the original text.
    """

    def __init__(
        self,
        model_path: str | None = None,
        tokenizer_path: str | None = None,
        retention_threshold: float = 0.5,
        min_compression_ratio: float = 0.1,
        min_run_length: int = 4,
        max_sequence_length: int = 8192,
        window_overlap: int = 64,
    ) -> None:
        if not 0 <= retention_threshold <= 1:
            raise ValueError("retention_threshold must be in [0, 1]")
        if not 0 <= min_compression_ratio < 1:
            raise ValueError("min_compression_ratio must be in [0, 1)")
        if min_run_length < 1:
            raise ValueError("min_run_length must be positive")
        if max_sequence_length < 4 or not 0 <= window_overlap < max_sequence_length - 2:
            raise ValueError("window_overlap must fit within max_sequence_length")
        if not _HAS_ML:
            raise ImportError(
                "ML features require onnxruntime, numpy, and tokenizers. "
                "Install with: pip install legroom[ml]"
            )
        self._model_path = model_path or "models/kompress-v2-base/onnx/kompress-fp32.onnx"
        self._tokenizer_path = tokenizer_path or "models/kompress-v2-base/tokenizer.json"
        self._session: ort.InferenceSession | None = None
        self._tokenizer: HfTokenizer | None = None
        self._retention_threshold = retention_threshold
        self._min_compression_ratio = min_compression_ratio
        self._min_run_length = min_run_length
        self._max_sequence_length = max_sequence_length
        self._window_overlap = window_overlap
        self._load_model()

    def _load_model(self) -> None:
        try:
            model_path = Path(self._model_path).resolve()
            tokenizer_path = Path(self._tokenizer_path).resolve()
            model_stat, tokenizer_stat = model_path.stat(), tokenizer_path.stat()
            with _RESOURCE_LOCK:
                self._session, self._tokenizer = _load_resources(
                    str(model_path), str(tokenizer_path),
                    (model_stat.st_mtime_ns, model_stat.st_size),
                    (tokenizer_stat.st_mtime_ns, tokenizer_stat.st_size),
                )
        except Exception:  # noqa: BLE001 - backend libraries expose custom exceptions
            logger.warning("ML model or tokenizer unavailable; retaining original text")
            self._session = None
            self._tokenizer = None

    @staticmethod
    def _result(content: str, compressed: str, model: str, strategy: str, **metadata: Any) -> CompressOutput:
        return CompressOutput(
            compressed=compressed,
            original_token_count=count_tokens(content, model),
            compressed_token_count=count_tokens(compressed, model),
            strategy=strategy,
            metadata=metadata,
        )

    def _score(self, content: str) -> tuple[list[tuple[int, int]], list[float], int]:
        import numpy as np

        assert self._tokenizer is not None and self._session is not None
        encoding = self._tokenizer.encode(content, add_special_tokens=False)
        offsets = list(encoding.offsets)
        size = len(encoding.ids)
        if not size:
            return offsets, [], 0
        special_count = self._tokenizer.num_special_tokens_to_add(False)
        capacity = self._max_sequence_length - special_count
        if capacity <= self._window_overlap:
            raise ValueError("tokenizer special tokens leave no room for overlapping windows")
        encoding.truncate(capacity, stride=self._window_overlap)
        windows = [encoding, *encoding.overflowing]
        scores = np.full(size, -np.inf, dtype=np.float64)
        for index, window in enumerate(windows):
            prepared = self._tokenizer.post_process(window, add_special_tokens=True)
            ids = np.asarray([prepared.ids], dtype=np.int64)
            mask = np.asarray([prepared.attention_mask], dtype=np.int64)
            raw = np.asarray(self._session.run(
                ["final_scores"], {"input_ids": ids, "attention_mask": mask},
            )[0])
            if raw.shape != ids.shape or not np.isfinite(raw).all():
                raise ValueError("invalid final_scores shape or non-finite probabilities")
            if ((raw < 0) | (raw > 1)).any():
                raise ValueError("final_scores must contain probabilities in [0, 1]")
            values = raw[0][np.asarray(prepared.special_tokens_mask) == 0]
            if len(values) != len(window.ids):
                raise ValueError("special-token mask does not align with model output")
            start = index * (capacity - self._window_overlap)
            stop = start + len(values)
            scores[start:stop] = np.maximum(scores[start:stop], values)
        if not np.isfinite(scores).all():
            raise ValueError("model windows did not cover the entire document")
        return offsets, scores.tolist(), len(windows)

    def compress(
        self, content: str, source_hint: str = "ml", model: str = "gpt-4o",
        query_terms: set[str] | None = None,
    ) -> CompressOutput:
        """Replace whole-word low-score runs only when actual token savings qualify.

        Raising ``retention_threshold`` drops more tokens. ``min_compression_ratio``
        is an acceptance gate on final token savings, not a score percentile.
        Runtime/model failures return the entire original document unchanged.
        """
        if not _HAS_ML or self._session is None or self._tokenizer is None:
            return self._result(content, content, model, "ml_compressor_fallback")
        try:
            offsets, scores, windows = self._score(content)
            if len(offsets) != len(scores):
                raise ValueError("token offsets and retention scores are misaligned")
            if any(not 0 <= start <= end <= len(content) for start, end in offsets):
                raise ValueError("token offsets fall outside the source text")
            keep = [score >= self._retention_threshold for score in scores]
            # Overlay protected spans in linear time, including repeated offsets
            # produced by byte-level tokenizers for multi-byte Unicode characters.
            spans = [(match.start(), match.end()) for match in _MUST_KEEP_RE.finditer(content)]
            if query_terms:
                sentences = _split_sentences(content)
                evidence_terms = distinguishing_query_terms(sentences, query_terms)
                cursor = 0
                for sentence in sentences:
                    start = content.find(sentence, cursor)
                    if start < 0:
                        # A sentence splitter may normalize abbreviation spacing.
                        # If exact mapping is impossible, preserve all source text.
                        return self._result(content, content, model, "ml_compressor_noop", windows=windows)
                    end = start + len(sentence)
                    if query_relevance(sentence, evidence_terms) > 0:
                        spans.append((start, end))
                    cursor = end
            # Merge overlapping protections before walking token offsets.
            merged: list[tuple[int, int]] = []
            for start, end in sorted(spans):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                else:
                    merged.append((start, end))
            span_index = 0
            for index, (start, end) in enumerate(offsets):
                while span_index < len(merged) and merged[span_index][1] <= start:
                    span_index += 1
                if span_index < len(merged) and merged[span_index][0] < end:
                    keep[index] = True
            removals: list[tuple[int, int]] = []
            index = 0
            while index < len(keep):
                if keep[index]:
                    index += 1
                    continue
                begin = index
                while index < len(keep) and not keep[index]:
                    index += 1
                if index - begin < self._min_run_length:
                    continue
                start, end = offsets[begin][0], offsets[index - 1][1]
                # Byte-level tokenizers can assign the same character offset
                # to multiple subwords. A retained neighbor owns those source
                # characters even when this token's score is low.
                if begin > 0:
                    start = max(start, offsets[begin - 1][1])
                if index < len(offsets):
                    end = min(end, offsets[index][0])
                # Shrink a proposed removal inward to whole-word boundaries.
                # This preserves mixed-confidence words instead of producing
                # dangling subwords, and never consumes a protected neighbor.
                while start < end and start > 0 and not content[start - 1].isspace() and not content[start].isspace():
                    start += 1
                while end > start and end < len(content) and not content[end - 1].isspace() and not content[end].isspace():
                    end -= 1
                marker = _COMPRESS_MARKER.format(chars=end - start)
                if start < end and count_tokens(content[start:end], model) > count_tokens(marker, model):
                    removals.append((start, end))
            parts: list[str] = []
            cursor = 0
            for start, end in removals:
                if start < cursor:
                    continue
                parts.extend((content[cursor:start], " " + _COMPRESS_MARKER.format(chars=end - start) + " "))
                cursor = end
            parts.append(content[cursor:])
            compressed = "".join(parts)
            before = count_tokens(content, model)
            after = count_tokens(compressed, model)
            if after >= before or (before - after) / max(before, 1) < self._min_compression_ratio:
                return self._result(content, content, model, "ml_compressor_noop", windows=windows)
            return self._result(content, compressed, model, "ml_compressor", windows=windows, removed_spans=len(removals))
        except Exception:  # deliberate fail-open model/tokenizer boundary
            logger.debug("ML scoring failed; retaining original text", exc_info=True)
            return self._result(content, content, model, "ml_compressor_fallback")
