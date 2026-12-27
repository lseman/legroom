"""Content router — dispatches to the right compressor."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import OrderedDict
from dataclasses import asdict
from threading import RLock
from typing import Any, Literal

from .code_compressor import CodeCompressor
from .compressor_registry import CompressOutput
from .content_detector import ContentDetector, is_numbered_listing, looks_like_source
from .csv_compressor import CSVCompressor
from .git_diff_compressor import GitDiffCompressor
from .html_compressor import HTMLCompressor
from .llm_summarizer import LLMSummarizer
from .log_compressor import LogCompressor
from .markdown_compressor import MarkdownCompressor
from .ml_compressor import MLTextCompressor
from .search_compressor import SearchCompressor
from .smart_crusher import SmartCrusher
from .text_compressor import TextCompressor, failure_evidence
from .yaml_compressor import YAMLCompressor

logger = logging.getLogger(__name__)


def _compression_cache_key(content: str, model: str, source_hint: str) -> str:
    """Hash length-delimited fields without materializing a JSON content copy."""
    digest = hashlib.sha256()
    for field in (content, model, source_hint):
        encoded = field.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


class CompressionCache:
    """Thread-safe LRU bounded by entries and UTF-8 key/value payload bytes.

    Python container overhead is additional to the payload limit. Oversized
    values bypass admission rather than evicting every useful smaller entry.
    Zero capacity disables storage.
    """

    def __init__(self, max_size: int = 512, max_bytes: int = 16 * 1024 * 1024) -> None:
        if max_size < 0 or max_bytes < 0:
            raise ValueError("cache capacities must be nonnegative")
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._max_size = max_size
        self._max_bytes = max_bytes
        self._bytes = 0
        self._lock = RLock()

    @staticmethod
    def _size(key: str, value: str) -> int:
        return len(key.encode("utf-8")) + len(value.encode("utf-8"))

    def get(self, key: str) -> str | None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, key: str, value: str) -> None:
        size = self._size(key, value)
        with self._lock:
            previous = self._cache.pop(key, None)
            if previous is not None:
                self._bytes -= self._size(key, previous)
            if not self._max_size or not self._max_bytes or size > self._max_bytes:
                return
            while self._cache and (
                len(self._cache) >= self._max_size or self._bytes + size > self._max_bytes
            ):
                old_key, old_value = self._cache.popitem(last=False)
                self._bytes -= self._size(old_key, old_value)
            self._cache[key] = value
            self._bytes += size

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def payload_bytes(self) -> int:
        with self._lock:
            return self._bytes


class ContentRouter:
    """Routes content to the best compressor based on type detection."""

    def __init__(
        self,
        cache_size: int = 512,
        ml_compress_enabled: bool = False,
        ml_model_path: str | None = None,
        ml_tokenizer_path: str | None = None,
        ml_retention_threshold: float = 0.5,
        ml_min_compression_ratio: float = 0.1,
        llm_summarize_enabled: bool = False,
        llm_api_base: str | None = None,
        llm_model: str = "gpt-4o",
        llm_api_key: str | None = None,
        llm_timeout: float = 30.0,
        text_keep_ratio: float = 0.5,
        cache_max_bytes: int = 16 * 1024 * 1024,
        text_selection_strategy: Literal["tfidf", "mmr", "adaptive"] = "tfidf",
        diff_context_lines: int | None = None,
    ) -> None:
        self._detector = ContentDetector()
        self._crusher = SmartCrusher()
        self._log_compressor = LogCompressor()
        self._search_compressor = SearchCompressor()
        self._code_compressor = CodeCompressor()
        self._text_compressor = TextCompressor(
            keep_ratio=text_keep_ratio, selection_strategy=text_selection_strategy,
        )
        self._markdown_compressor = MarkdownCompressor()
        self._html_compressor = HTMLCompressor()
        self._csv_compressor = CSVCompressor()
        self._yaml_compressor = YAMLCompressor()
        self._git_diff_compressor = GitDiffCompressor(context_lines=diff_context_lines)
        self._cache = CompressionCache(max_size=cache_size, max_bytes=cache_max_bytes)

        # Opt-in, best-effort: missing optional deps or model files just
        # mean we fall back to the sentence-ranking TextCompressor for text content.
        self._ml_compressor: MLTextCompressor | None = None
        if ml_compress_enabled:
            try:
                self._ml_compressor = MLTextCompressor(
                    model_path=ml_model_path,
                    tokenizer_path=ml_tokenizer_path,
                    retention_threshold=ml_retention_threshold,
                    min_compression_ratio=ml_min_compression_ratio,
                )
            except ImportError as e:
                logger.warning(f"ML compression requested but unavailable: {e}")

        # LLM-powered text summarization — optional, best-effort.
        # If api_key is None, summarization is disabled and falls back
        # to the TF-IDF TextCompressor for text content.
        self._llm_summarizer: LLMSummarizer | None = None
        if llm_summarize_enabled:
            self._llm_summarizer = LLMSummarizer(
                api_base=llm_api_base,
                model=llm_model,
                api_key=llm_api_key,
                timeout=llm_timeout,
            )

    def compress(
        self,
        content: str,
        source_hint: str = "unknown",
        model: str = "gpt-4o",
        query_terms: set[str] | None = None,
        protected_sentences: set[str] | None = None,
    ) -> CompressOutput | None:
        """Compress content, routing to the best compressor.

        ``query_terms`` biases JSON arrays and preserves plain-text sentences relevant
        to the current turn (see :mod:`legroom.query_relevance`). When set,
        the compression cache is bypassed since a cached
        result from a different query wouldn't reflect the current bias.

        Cache check happens before content detection and JSON parsing to
        avoid wasted work on repeated identical content.
        """
        # Later edits must match file contents exactly, whatever their format.
        if is_numbered_listing(content):
            return None

        # Check cache — skipped for query-aware compression, since a cached
        # result may have been produced (or would be reused) under a
        # different query's relevance bias. This check happens before
        # content detection and JSON parsing to avoid wasted work.
        conditioned = bool(query_terms or protected_sentences)
        content_hash = ""
        if not conditioned:
            content_hash = _compression_cache_key(content, model, source_hint)
            cached = self._cache.get(content_hash)
            if cached is not None:
                cached_output = CompressOutput(**json.loads(cached))
                cached_output.strategy = f"cached:{cached_output.strategy}"
                return cached_output

        # Fast pre-check: if content looks like JSON, try parsing before
        # running the full detector — this avoids the detector's regex
        # overhead for the common case of repeated JSON tool outputs.
        stripped = content.strip()
        if stripped.startswith(("[", "{")):
            try:
                data = json.loads(content)
                if isinstance(data, list) and len(data) > 5:
                    json_output = self._crusher.compress(content, source_hint, model, query_terms)
                    if json_output:
                        json_output.content_type = "json"
                        if not conditioned:
                            self._cache.put(content_hash, json.dumps(asdict(json_output), ensure_ascii=False))
                        return json_output
            except (json.JSONDecodeError, ValueError):
                pass
            # Not a compressible JSON array — fall through to detector

        content_type = self._detector.detect(content)

        output: CompressOutput | None
        if content_type == "json":
            output = self._compress_json(content, source_hint, model, query_terms)
        elif content_type == "log":
            output = self._compress_log(content, source_hint, model, query_terms)
        elif content_type == "search":
            output = self._compress_search(content, source_hint, model, query_terms)
        elif content_type == "code":
            output = self._compress_code(content, source_hint, model)
        elif content_type == "markdown":
            output = self._compress_markdown(content, source_hint, model)
        elif content_type == "html":
            output = self._compress_html(content, source_hint, model)
        elif content_type == "csv":
            output = self._compress_csv(content, source_hint, model)
        elif content_type == "yaml":
            output = self._compress_yaml(content, source_hint, model)
        elif content_type == "git_diff":
            output = self._compress_git_diff(content, source_hint, model)
        elif looks_like_source(content):
            return None
        else:
            output = self._compress_text(content, source_hint, model, query_terms, protected_sentences)

        # Tag the output with the content type so callers can decide
        # whether the recursive JSON phase is still needed.
        if output and not conditioned:
            output.content_type = content_type
            self._cache.put(content_hash, json.dumps(asdict(output), ensure_ascii=False))
        elif output:
            output.content_type = content_type

        return output

    def _compress_json(
        self, content: str, source_hint: str, model: str, query_terms: set[str] | None = None
    ) -> CompressOutput | None:
        """Compress JSON content using SmartCrusher."""
        try:
            data = json.loads(content)
            if isinstance(data, list) and len(data) > 5:
                output = self._crusher.compress(content, source_hint, model, query_terms)
                if output:
                    return CompressOutput(
                        compressed=output.compressed,
                        original_token_count=output.original_token_count,
                        compressed_token_count=output.compressed_token_count,
                        strategy="smart_crusher",
                        content_type="json",
                    )
        except (json.JSONDecodeError, ValueError):
            pass
        return None

    def _compress_log(
        self, content: str, source_hint: str, model: str, query_terms: set[str] | None = None
    ) -> CompressOutput | None:
        """Compress log content."""
        output = self._log_compressor.compress(content, source_hint, model, query_terms)
        if output:
            output.content_type = "log"
        return output

    def _compress_search(
        self, content: str, source_hint: str, model: str, query_terms: set[str] | None = None
    ) -> CompressOutput | None:
        """Compress search results."""
        output = self._search_compressor.compress(content, source_hint, model, query_terms)
        if output:
            output.content_type = "search"
        return output

    def _compress_code(self, content: str, source_hint: str, model: str) -> CompressOutput | None:
        """Compress code content."""
        output = self._code_compressor.compress(content, source_hint, model)
        if output:
            output.content_type = "code"
        return output

    def _compress_markdown(
        self, content: str, source_hint: str, model: str
    ) -> CompressOutput | None:
        """Compress Markdown content."""
        output = self._markdown_compressor.compress(content, source_hint, model)
        if output:
            output.content_type = "markdown"
        return output

    def _compress_html(self, content: str, source_hint: str, model: str) -> CompressOutput | None:
        """Compress HTML content."""
        output = self._html_compressor.compress(content, source_hint, model)
        if output:
            output.content_type = "html"
        return output

    def _compress_csv(self, content: str, source_hint: str, model: str) -> CompressOutput | None:
        """Compress CSV/tabular content."""
        output = self._csv_compressor.compress(content, source_hint, model)
        if output:
            output.content_type = "csv"
        return output

    def _compress_yaml(self, content: str, source_hint: str, model: str) -> CompressOutput | None:
        """Compress YAML content."""
        output = self._yaml_compressor.compress(content, source_hint, model)
        if output:
            output.content_type = "yaml"
        return output

    def _compress_git_diff(
        self, content: str, source_hint: str, model: str
    ) -> CompressOutput | None:
        """Compress git diff content."""
        output = self._git_diff_compressor.compress(content, source_hint, model)
        if output:
            output.content_type = "git_diff"
        return output

    def _compress_text(
        self, content: str, source_hint: str, model: str, query_terms: set[str] | None = None,
        protected_sentences: set[str] | None = None,
    ) -> CompressOutput | None:
        """Compress plain text with quality-gated fallback:
        TF-IDF (lightweight) → LLM summarizer (deep) → ML token-retention (final pass)."""
        # Pass 1: TF-IDF sentence scoring (lightweight, no external deps)
        protection = {"protected_sentences": protected_sentences} if protected_sentences else {}
        tfidf_output = self._text_compressor.compress(content, source_hint, model, query_terms, **protection)
        if tfidf_output:
            tfidf_output.content_type = "text"

        # Pass 2: LLM summarization (deep compression, quality-gated)
        if self._llm_summarizer is not None and not query_terms and not protected_sentences:
            llm_result = self._llm_summarizer.compress(
                content,
                model=model,
                fallback=tfidf_output.compressed if tfidf_output else None,
            )
            llm_ratio = llm_result.compressed_token_count / max(llm_result.original_token_count, 1)
            # Use LLM only if it achieved better compression than TF-IDF
            if tfidf_output and llm_ratio < tfidf_output.compression_ratio:
                # LLM saved more tokens — use it
                output = CompressOutput(
                    compressed=llm_result.compressed,
                    original_token_count=llm_result.original_token_count,
                    compressed_token_count=llm_result.compressed_token_count,
                    strategy="llm_summarize",
                    content_type="text",
                )
            else:
                # LLM was worse or failed — use TF-IDF
                output = tfidf_output
        else:
            output = tfidf_output

        if output is None:
            return None

        # Pass 3: ML token-retention (optional final pass)
        if self._ml_compressor is not None:
            pinned = (protected_sentences or set()) | failure_evidence(content)
            protection = {"protected_sentences": pinned} if pinned else {}
            ml_output = self._ml_compressor.compress(output.compressed, source_hint, model, query_terms=query_terms, **protection)
            selected = ml_output.strategy == "ml_compressor" and ml_output.compressed_token_count < output.compressed_token_count
            ml_pass = {
                "strategy": ml_output.strategy, "selected": selected,
                "tokens_before": ml_output.original_token_count,
                "tokens_after": ml_output.compressed_token_count,
                "details": dict(ml_output.metadata),
            }
            if selected:
                return CompressOutput(
                    compressed=ml_output.compressed,
                    original_token_count=output.original_token_count,
                    compressed_token_count=ml_output.compressed_token_count,
                    strategy=ml_output.strategy,
                    content_type="text",
                    metadata={**ml_output.metadata, "precompression_strategy": output.strategy, "ml_pass": ml_pass},
                )
            output.metadata = {**output.metadata, "ml_pass": ml_pass}
        return output

    def get_stats(self) -> dict[str, Any]:
        """Return compression statistics."""
        return {
            "cache_size": len(self._cache),
            "cache_max_size": self._cache._max_size,
            "cache_payload_bytes": self._cache.payload_bytes,
            "cache_max_bytes": self._cache._max_bytes,
        }
