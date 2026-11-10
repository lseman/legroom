"""Transform pipeline — orchestrates compression transforms.

Parallel execution:
- Within CompressPhase: each message's compression runs in parallel
- Within SemanticDedup: ONNX inference batched (already done in the
  optimizer module)
- Within CrossTurnDedup: hashing runs in parallel
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import sys
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
from threading import RLock
from typing import Any, Literal
from uuid import uuid4

from ..analysis.calibration import CompressionCalibration
from ..analysis.cross_turn_dedup import DedupBlock, dedup_blocks
from ..analysis.query_relevance import latest_query_terms
from ..analysis.read_lifecycle import ReadLifecycleConfig, classify_reads
from ..analysis.tokenizer import count_tokens_messages
from ..ccr.compression_store import CompressionStore
from ..ccr.tool_injection import CCRToolInjector
from ..compressors.compressor_registry import _compute_salience
from ..compressors.content_detector import ContentDetector
from ..compressors.content_router import ContentRouter
from ..compressors.json_canonicalizer import JsonCanonicalizer
from ..compressors.kv_cache_fingerprinter import KVCacheFingerprinter
from ..compressors.kv_cache_optimizer import KVOptimizer
from ..compressors.lossless_compaction import compact_lossless
from ..compressors.models import apply_profile
from ..compressors.recursive_json import route_embedded_json
from ..compressors.semantic_dedup import SemanticDedup, SemanticDedupResult
from ..compressors.text_compressor import _protected_sentence_indices, _split_sentences_cached
from ..compressors.token_boundary_aligner import TokenBoundaryAligner
from ..compressors.token_normalizer import TokenNormalizer
from ..compressors.tool_schema_compressor import ToolSchemaCompressor
from ..output.shaper import OutputShaper
from .config import CompressConfig
from .phases import CallablePhase, PhaseContext, PhaseProposal, PhaseRunner
from .prefix_kv_cache import PrefixKVCache, PrefixKVResult
from .risk_policy import RiskAssessment, RiskPolicy
from .stable_prefix import StablePrefixCache
from .stable_prefix import _is_stable_message as _spc_is_stable
from .stable_prefix import _prefix_key as _spc_prefix_key

logger = logging.getLogger(__name__)


def _snapshot_read_results(
    messages: list[dict[str, Any]], tool_call_ids: set[str]
) -> dict[str, Any]:
    """Capture fresh Read result payloads so later phases cannot rewrite them."""
    snapshots: dict[str, Any] = {}
    for msg in messages:
        if msg.get("type") == "function_call_output" and isinstance(msg.get("call_id"), str) and msg.get("call_id") in tool_call_ids:
            snapshots[msg["call_id"]] = deepcopy(msg.get("output"))
        tool_call_id = msg.get("tool_call_id")
        if msg.get("role") == "tool" and tool_call_id in tool_call_ids:
            snapshots[tool_call_id] = deepcopy(msg.get("content"))

        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            tool_use_id = block.get("tool_use_id")
            if tool_use_id in tool_call_ids:
                snapshots[tool_use_id] = deepcopy(block.get("content"))
    return snapshots


def _restore_read_results(
    messages: list[dict[str, Any]], snapshots: dict[str, Any]
) -> list[dict[str, Any]]:
    """Restore byte-faithful fresh Read payloads after a transform phase."""
    if not snapshots:
        return messages

    restored: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("type") == "function_call_output" and isinstance(msg.get("call_id"), str) and msg.get("call_id") in snapshots:
            restored.append({**msg, "output": deepcopy(snapshots[msg["call_id"]])})
            continue
        tool_call_id = msg.get("tool_call_id")
        if msg.get("role") == "tool" and tool_call_id in snapshots:
            restored.append({**msg, "content": deepcopy(snapshots[tool_call_id])})
            continue

        content = msg.get("content")
        if isinstance(content, list):
            blocks: list[Any] = []
            changed = False
            for block in content:
                if isinstance(block, dict) and block.get("tool_use_id") in snapshots:
                    blocks.append({**block, "content": deepcopy(snapshots[block["tool_use_id"]])})
                    changed = True
                else:
                    blocks.append(block)
            if changed:
                restored.append({**msg, "content": blocks})
                continue
        restored.append(msg)
    return restored


def _restore_read_results_no_risk(
    messages: list[dict[str, Any]], snapshots: dict[str, Any]
) -> list[dict[str, Any]]:
    """Restore fresh Read payloads without risk-policy restoration.

    Like ``_restore_read_results`` but does NOT call ``restore_policy``.
    Used for non-destructive phases (json_canonicalization, sequential
    normalization) whose output should not be overwritten by the
    risk-policy restoration that protects against compression.
    """
    if not snapshots:
        return messages

    restored: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("type") == "function_call_output" and isinstance(msg.get("call_id"), str) and msg.get("call_id") in snapshots:
            restored.append({**msg, "output": deepcopy(snapshots[msg["call_id"]])})
            continue
        tool_call_id = msg.get("tool_call_id")
        if msg.get("role") == "tool" and tool_call_id in snapshots:
            restored.append({**msg, "content": deepcopy(snapshots[tool_call_id])})
            continue

        content = msg.get("content")
        if isinstance(content, list):
            blocks: list[Any] = []
            changed = False
            for block in content:
                if isinstance(block, dict) and block.get("tool_use_id") in snapshots:
                    blocks.append({**block, "content": deepcopy(snapshots[block["tool_use_id"]])})
                    changed = True
                else:
                    blocks.append(block)
            if changed:
                restored.append({**msg, "content": blocks})
                continue
        restored.append(msg)
    return restored


def _preserve_phase_safe(
    before: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    fresh_read_snapshots: dict[str, Any],
) -> list[dict[str, Any]]:
    """Restore only content that was actually modified by the current phase.

    Unlike ``preserve_reads``, this does NOT blindly restore protected
    messages from their original state (before ALL phases). Instead it
    compares the candidate output against what was passed INTO this phase,
    and only restores content at protected indices if the current phase
    actually changed it WITHOUT saving tokens.

    This prevents prior non-destructive phases (json canonicalization,
    sequential number normalization) from being overwritten by the
    risk-policy restoration that the compression phase applies, while
    still allowing compression to take effect when it actually saves
    tokens.

    Fresh Read payloads are still restored from snapshots regardless.
    """
    from ..analysis.tokenizer import count_tokens_messages

    restored = _restore_read_results(candidate, fresh_read_snapshots)

    # Only restore protected indices if the candidate changed them
    # compared to what was passed INTO this phase, AND the compression
    # did not save tokens (i.e. it made things worse or stayed the same).
    for i, (pre, cand) in enumerate(zip(before, restored, strict=False)):
        pre_content = pre.get("content", "")
        cand_content = cand.get("content", "")
        if pre_content == cand_content:
            # This phase did NOT modify this message — keep it as-is.
            # This preserves content modified by prior phases.
            pass
        else:
            # This phase modified this message. Check if compression
            # saved tokens. If it did, keep the compressed output.
            # If it didn't, restore the pre-phase content.
            pre_tokens = count_tokens_messages([{"role": "user", "content": pre_content}], "gpt-4o")
            cand_tokens = count_tokens_messages([{"role": "user", "content": cand_content}], "gpt-4o")
            if cand_tokens < pre_tokens:
                # Compression saved tokens — keep it.
                pass
            else:
                # Compression didn't save tokens — restore pre-phase content.
                restored[i] = {**cand, "content": deepcopy(pre_content)}

    return restored


class ContentHashCache:
    """LRU cache keyed by content hash → compressed result.

    Used by CompressPhase to avoid re-compressing identical content within
    one pipeline invocation. Cross-request reuse belongs to the proxy cache,
    whose key also includes protocol, model, mode, and policy.

    Default size is 2048 entries for better hit rates in proxy mode
    where the same tool outputs repeat frequently.
    """

    def __init__(self, maxsize: int = 2048, max_bytes: int = 8 * 1024 * 1024) -> None:
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
               for value in (maxsize, max_bytes)):
            raise ValueError("cache capacities must be nonnegative integers")
        self._cache: OrderedDict[str, tuple[str, int]] = OrderedDict()
        self._maxsize = maxsize
        self._max_bytes = max_bytes
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._lock = RLock()

    @staticmethod
    def _key(content: str, namespace: str) -> str:
        digest = hashlib.sha256()
        for field in (namespace, content):
            encoded = field.encode()
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        return digest.hexdigest()

    def get(self, content: str, *, namespace: str = "") -> str | None:
        h = self._key(content, namespace)
        with self._lock:
            cached = self._cache.get(h)
            if cached is not None:
                self._cache.move_to_end(h)
                self._hits += 1
                return cached[0]
            self._misses += 1
            return None

    def put(self, content: str, compressed: str, *, namespace: str = "") -> None:
        h = self._key(content, namespace)
        # Python string sizes include Unicode storage, rather than assuming
        # character counts equal bytes. Container overhead is entry-bounded.
        size = sys.getsizeof(h) + sys.getsizeof(compressed)
        if not self._maxsize or size > self._max_bytes:
            return
        with self._lock:
            previous = self._cache.pop(h, None)
            if previous is not None:
                self._bytes -= previous[1]
            while self._cache and (len(self._cache) >= self._maxsize
                                   or self._bytes + size > self._max_bytes):
                _, (_, evicted_size) = self._cache.popitem(last=False)
                self._bytes -= evicted_size
            self._cache[h] = (compressed, size)
            self._bytes += size

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def ratio(self) -> float:
        with self._lock:
            total = self._hits + self._misses
            return self._hits / total if total else 0.0

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def retained_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._bytes = 0
            self._hits = 0
            self._misses = 0


class CompressPhase:
    """Phase that applies content compression.

    Parallel execution: compresses each message independently using a
    thread pool. This is the biggest parallelization win since compression
    is CPU-bound and each message's compression is independent.
    """

    def __init__(
        self,
        cache: ContentHashCache | None = None,
        adaptive_sizing: bool = False,
        size_bias: float = 1.0,
        ml_compress_enabled: bool = False,
        ml_model_path: str | None = None,
        ml_tokenizer_path: str | None = None,
        ml_retention_threshold: float = 0.5,
        ml_min_compression_ratio: float = 0.1,
        max_workers: int = 4,
        llm_summarize_enabled: bool = False,
        llm_api_base: str | None = None,
        llm_model: str = "gpt-4o",
        llm_api_key: str | None = None,
        llm_timeout: float = 30.0,
        calibration_enabled: bool = False,
        calibration_window_size: int = 100,
        calibration_min_samples: int = 10,
        calibration_decay_factor: float = 0.95,
        calibration_output_path: str | None = None,
        text_keep_ratio: float = 0.5,
        text_selection_strategy: Literal["tfidf", "mmr"] = "tfidf",
    ) -> None:
        self._router = ContentRouter(
            adaptive_sizing=adaptive_sizing,
            size_bias=size_bias,
            text_keep_ratio=text_keep_ratio,
            text_selection_strategy=text_selection_strategy,
            ml_compress_enabled=ml_compress_enabled,
            ml_model_path=ml_model_path,
            ml_tokenizer_path=ml_tokenizer_path,
            ml_retention_threshold=ml_retention_threshold,
            ml_min_compression_ratio=ml_min_compression_ratio,
            llm_summarize_enabled=llm_summarize_enabled,
            llm_api_base=llm_api_base,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
            llm_timeout=llm_timeout,
        )
        self._cache = cache or ContentHashCache()
        # A caller may share a cache between differently configured phases.
        # Only this phase's own results are reusable; models are isolated below.
        self._cache_namespace = uuid4().hex

        # Compression calibration — optional, records outcomes for adaptive compression.
        self._calibration: CompressionCalibration | None = None
        if calibration_enabled:
            self._calibration = CompressionCalibration(
                window_size=calibration_window_size,
                min_samples_for_confidence=calibration_min_samples,
                decay_factor=calibration_decay_factor,
                output_path=calibration_output_path,
            )
        self._detector = ContentDetector()
        self._max_workers = max_workers

    def _compress_single(
        self,
        msg: dict[str, Any],
        query_terms: set[str],
        model: str,
        protected_sentences: set[str] | None = None,
    ) -> dict[str, Any]:
        """Compress a single message. Used by both sequential and parallel paths."""
        if msg.get("type") == "function_call_output" and isinstance(msg.get("output"), str):
            rewritten = self._compress_single(
                {"role": "tool", "content": msg["output"]}, query_terms, model, protected_sentences,
            )
            return {**msg, "output": rewritten["content"]}
        if "content" not in msg:
            return msg
        content = msg.get("content", "")
        if isinstance(content, list):
            blocks: list[Any] = []
            preceding_context = False
            for block in content:
                if (isinstance(block, dict) and isinstance(block.get("type"), str)
                        and block["type"] in {"text", "input_text", "output_text"}
                        and isinstance(block.get("text"), str) and set(block) <= {"type", "text"}):
                    # Compress the text body without flattening the provider
                    # envelope or changing opaque siblings. Annotated blocks
                    # remain exact because offsets may refer to their text.
                    sentences = _split_sentences_cached(block["text"]) if query_terms or protected_sentences or preceding_context else []
                    relevant = _protected_sentence_indices(
                        sentences, query_terms, preceding_context=preceding_context,
                        protected_sentences=protected_sentences,
                    )
                    protected = {sentences[index] for index in relevant}
                    if sentences:
                        preceding_context = len(sentences) - 1 in relevant
                    rewritten = self._compress_single(
                        {**msg, "content": block["text"]}, query_terms, model, protected or None,
                    )
                    text = rewritten["content"]
                    if any(sentence not in text for sentence in protected):
                        text = block["text"]
                    blocks.append({**block, "text": text})
                else:
                    preceding_context = False
                    blocks.append(block)
            return {**msg, "content": blocks}
        if isinstance(content, str) and content.strip():
            # Check compression cache (before lossless, on raw content).
            # Skipped under query-aware compression — see ContentRouter.compress.
            if not query_terms and not protected_sentences:
                cached = self._cache.get(content, namespace=f"{self._cache_namespace}:{model}")
                if cached is not None:
                    return {**msg, "content": cached}

            original_content = content

            # Presentation escapes may be removed from terminal-like text,
            # but are literal evidence in structured cells and source strings.
            # Log/search compressors own row factoring and run collapse.
            detected = self._detector.detect(content)
            if detected in {"text", "log", "search"} and not query_terms and not protected_sentences:
                compacted = compact_lossless(content, "text")
                if compacted.transforms_applied:
                    content = compacted.compressed

            # Route through content router with model
            protection = {"protected_sentences": protected_sentences} if protected_sentences else {}
            compressor_output = self._router.compress(
                content, source_hint="text", model=model, query_terms=query_terms, **protection,
            )
            if compressor_output and compressor_output.tokens_saved > 0:
                content = compressor_output.compressed

            # Try recursive JSON routing — only for plain text.
            # JSON, code, log, and search content were already
            # handled by their dedicated compressors above; the
            # expensive balanced-brace scan would be wasted work.
            if compressor_output is not None and compressor_output.content_type == "text":
                def _dispatch(span: str) -> str | None:
                    output = self._router.compress(
                        span, source_hint="text", model=model, query_terms=query_terms, **protection
                    )
                    return output.compressed if output is not None else None

                json_result = route_embedded_json(content, _dispatch)
                if json_result is not None:
                    content = json_result

            # Structured routing and embedded-JSON rewrites can run after the
            # sentence selector. Verify the full explicit retention contract at
            # the end, including backward references anchored in the source.
            if protected_sentences:
                source_sentences = _split_sentences_cached(original_content)
                required = _protected_sentence_indices(
                    source_sentences, set(), protected_sentences=protected_sentences,
                )
                if any(source_sentences[index] not in content for index in required):
                    content = original_content
                    compressor_output = None

            # Cache the result keyed by the original raw content
            if content != original_content and not query_terms and not protected_sentences:
                self._cache.put(original_content, content, namespace=f"{self._cache_namespace}:{model}")


            # Record calibration outcome if enabled
            if self._calibration is not None and compressor_output:
                strategy = compressor_output.strategy
                content_type = compressor_output.content_type or "text"
                ratio = compressor_output.compressed_token_count / max(compressor_output.original_token_count, 1)
                self._calibration.record(
                    strategy=strategy,
                    content_type=content_type,
                    ratio=ratio,
                    success=True,
                    quality_score=None,  # No downstream quality observation is available here.
                )
        return {**msg, "content": content}

    def apply(
        self, messages: list[dict[str, Any]], config: CompressConfig, model: str = "gpt-4o",
        protected_indices: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Compress eligible messages; protected content never enters a compressor.

        Avoiding inference on protected messages is both cheaper and stronger
        than transforming them and restoring their contents afterwards.
        """
        query_terms = latest_query_terms(messages) if config.query_aware else set()
        if protected_indices is None:
            protected_indices = set(RiskPolicy().assess_mappings(messages).protected_indices) if config.risk_policy_enabled else set()
        protected = set(protected_indices)
        protected.update(range(max(0, len(messages) - max(config.protect_recent, 0)), len(messages)))
        eligible = [index for index in range(len(messages)) if index not in protected]
        result = list(messages)
        if len(eligible) <= 1:
            for index in eligible:
                result[index] = self._compress_single(messages[index], query_terms, model)
            return result
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._compress_single, messages[index], query_terms, model): index
                for index in eligible
            }
            for future in as_completed(futures):
                result[futures[future]] = future.result()
        return result


_THINKING_PATTERN = re.compile(r"\A\s*<think>.*?</think>\s*", re.DOTALL)


class ThinkingCompactor:
    """Strips thinking/reasoning blocks from messages."""

    def apply(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Strip thinking blocks."""
        result = []
        for msg in messages:
            if "content" not in msg:
                result.append(msg)
                continue
            content = msg["content"]
            if msg.get("role") == "assistant" and isinstance(content, str):
                # Only a leading assistant reasoning block is eligible. Tool
                # output and inline/fenced examples are task evidence.
                content = _THINKING_PATTERN.sub("", content, count=1)
            result.append({**msg, "content": content})
        return result


class TransformResult:
    """Result from the transform pipeline."""

    def __init__(
        self,
        messages: list[dict[str, Any]],
        tokens_before: int,
        tokens_after: int,
        transforms_applied: list[str],
        warnings: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.messages = messages
        self.tokens_before = tokens_before
        self.tokens_after = tokens_after
        self.transforms_applied = transforms_applied
        self.warnings = warnings or []
        self.metadata = metadata or {}


class TransformPipeline:
    """Full compression pipeline orchestrating all transforms."""

    def __init__(
        self,
        compress_enabled: bool = True,
        cache_align_enabled: bool = False,
        cross_turn_dedup_enabled: bool = True,
        thinking_compact_enabled: bool = False,
        ccr_enabled: bool = True,
        output_shaping: bool = False,
        verbosity_level: int = 2,
        adaptive_sizing: bool = False,
        size_bias: float = 1.0,
        ml_compress_enabled: bool = False,
        ml_model_path: str | None = None,
        ml_tokenizer_path: str | None = None,
        ml_retention_threshold: float = 0.5,
        llm_summarize_enabled: bool = False,
        llm_api_base: str | None = None,
        llm_model: str = "gpt-4o",
        llm_api_key: str | None = None,
        llm_timeout: float = 30.0,
        calibration_enabled: bool = False,
        calibration_window_size: int = 100,
        calibration_min_samples: int = 10,
        calibration_decay_factor: float = 0.95,
        calibration_output_path: str | None = None,
        ml_min_compression_ratio: float = 0.1,
        compression_store: CompressionStore | None = None,
        semantic_dedup_enabled: bool = False,
        semantic_dedup_threshold: float = 0.85,
        semantic_dedup_model_path: str | None = None,
        semantic_dedup_config_path: str | None = None,
        semantic_dedup_vocab_path: str | None = None,
        kv_cache_optimization_enabled: bool = False,
        kv_cache_min_prefix_bytes: int = 100,
        kv_cache_min_occurrences: int = 2,
        backend: Literal["openai", "llama_cpp"] = "openai",
        strict: bool = False,
        stable_prefix_cache_enabled: bool = False,
        stable_prefix_cache_maxsize: int = 64,
        text_keep_ratio: float = 0.5,
        text_selection_strategy: Literal["tfidf", "mmr"] = "tfidf",
    ) -> None:
        self.compress_enabled = compress_enabled
        self.cache_align_enabled = cache_align_enabled
        self.cross_turn_dedup_enabled = cross_turn_dedup_enabled
        self.thinking_compact_enabled = thinking_compact_enabled
        self.ccr_enabled = ccr_enabled
        self.output_shaping = output_shaping
        self.verbosity_level = verbosity_level
        self.compression_store = compression_store
        self.backend = backend
        self.strict = strict
        self.stable_prefix_cache_enabled = stable_prefix_cache_enabled

        self.cache_aligner = CacheAligner(enabled=cache_align_enabled)
        self._stable_prefix_cache: StablePrefixCache | None = (
            StablePrefixCache(maxsize=stable_prefix_cache_maxsize)
            if stable_prefix_cache_enabled
            else None
        )
        self.compressor = CompressPhase(
            adaptive_sizing=adaptive_sizing,
            size_bias=size_bias,
            text_keep_ratio=text_keep_ratio,
            text_selection_strategy=text_selection_strategy,
            ml_compress_enabled=ml_compress_enabled,
            ml_model_path=ml_model_path,
            ml_tokenizer_path=ml_tokenizer_path,
            ml_retention_threshold=ml_retention_threshold,
            ml_min_compression_ratio=ml_min_compression_ratio,
            llm_summarize_enabled=llm_summarize_enabled,
            llm_api_base=llm_api_base,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
            llm_timeout=llm_timeout,
            calibration_enabled=calibration_enabled,
            calibration_window_size=calibration_window_size,
            calibration_min_samples=calibration_min_samples,
            calibration_decay_factor=calibration_decay_factor,
            calibration_output_path=calibration_output_path,
        )
        self.thinking_compactor = ThinkingCompactor()
        self.output_shaper = OutputShaper(verbosity_level=verbosity_level)
        self._applied_transforms: list[str] = []
        self._warnings: list[str] = []
        self._phase_reports: list[dict[str, Any]] = []
        self._disabled_phases: set[str] = set()

        # Semantic dedup — created lazily in apply() when config is known
        self._semantic_dedup_enabled = semantic_dedup_enabled
        self._semantic_dedup_threshold = semantic_dedup_threshold
        self._semantic_dedup_model_path = semantic_dedup_model_path
        self._semantic_dedup_config_path = semantic_dedup_config_path
        self._semantic_dedup_vocab_path = semantic_dedup_vocab_path
        self._semantic_dedup: SemanticDedup | None = None

        # KV cache optimization — created lazily in apply() when config is known
        self._kv_cache_optimization_enabled = kv_cache_optimization_enabled
        self._kv_cache_min_prefix_bytes = kv_cache_min_prefix_bytes
        self._kv_cache_min_occurrences = kv_cache_min_occurrences
        self._kv_optimizer: KVOptimizer | None = None

        # JSON canonicalizer — auto-enabled for llama_cpp backend.
        self._json_canonicalizer: JsonCanonicalizer | None = (
            JsonCanonicalizer() if backend == "llama_cpp" else None
        )

        # Token normalizer — auto-enabled for llama_cpp backend.
        # Verifies and optimizes text at the token level for KV cache alignment.
        self._token_normalizer: TokenNormalizer | None = (
            TokenNormalizer() if backend == "llama_cpp" else None
        )

        # Token boundary aligner — auto-enabled for llama_cpp backend.
        # Ensures normalization happens at token boundaries, not character boundaries.
        self._token_boundary_aligner: TokenBoundaryAligner | None = (
            TokenBoundaryAligner() if backend == "llama_cpp" else None
        )

        # KV cache fingerprinter — auto-enabled for llama_cpp backend.
        # Generates deterministic fingerprints for token sequence matching.
        self._kv_fingerprinter: KVCacheFingerprinter | None = (
            KVCacheFingerprinter() if backend == "llama_cpp" else None
        )

        # Prefix KV cache with delta encoding — auto-enabled for llama_cpp backend.
        # Caches compressed prefix and computes delta encoding for the tail.
        # This enables llama.cpp to reuse KV blocks for the prefix.
        self._prefix_kv_cache: PrefixKVCache | None = (
            PrefixKVCache(
                stable_prefix_cache=self._stable_prefix_cache
                if self._stable_prefix_cache is not None
                else StablePrefixCache(),
            )
            if stable_prefix_cache_enabled
            else None
        )

    def _compute_prefix_key(
        self, messages: list[dict[str, Any]], model: str
    ) -> str:
        """Compute a stable key for the prefix portion of messages."""
        return StablePrefixCache.__module__.replace(".stable_prefix", "")

    def _compress_standalone(
        self, messages: list[dict[str, Any]], model: str
    ) -> list[dict[str, Any]]:
        """Compress a standalone message list without prefix caching.

        This is the compress_fn callback passed to StablePrefixCache.
        It runs the same compression pipeline (align → compress) but
        without the prefix cache layer, producing a deterministic
        compressed output for the given messages.
        """
        # Run cache alignment if enabled
        aligned = self.cache_aligner.apply(messages) if self.cache_align_enabled else messages

        # Run compression
        if self.compress_enabled:
            compressed = self.compressor.apply(aligned, config=CompressConfig(), model=model)
        else:
            compressed = aligned

        return compressed

    def _run_phase(
        self,
        *,
        name: str,
        transform_name: str,
        messages: list[dict[str, Any]],
        transform: Callable[
            [list[dict[str, Any]]], list[dict[str, Any]] | PhaseProposal
        ],
        model: str,
        protected_spans: tuple[str, ...] = (),
        reversible: bool = False,
        confidence: float = 1.0,
        allow_inflation: bool = False,
        preserve_message_count: bool = True,
    ) -> list[dict[str, Any]]:
        """Run one existing transform through the common phase seam."""
        if transform_name.lower() in self._disabled_phases:

            def transform(value):
                return PhaseProposal(value, metadata={"disabled_by_calibration": True})
        phase = CallablePhase(
            name,
            transform,
            reversible=reversible,
            confidence=confidence,
            allow_inflation=allow_inflation,
            preserve_message_count=preserve_message_count,
        )
        outcome = PhaseRunner(strict=self.strict).run(
            phase,
            messages,
            PhaseContext(model=model, protected_spans=protected_spans),
        )
        self._phase_reports.append(asdict(outcome.report))
        self._warnings.extend(outcome.warnings)
        if outcome.report.status == "applied":
            self._applied_transforms.append(transform_name)
        elif outcome.report.status == "failed":
            logger.warning("%s failed: %s", name, outcome.report.error)
        return outcome.messages

    def _compress_tool_schemas(
        self,
        messages: list[dict[str, Any]],
        model: str = "gpt-4o",
    ) -> list[dict[str, Any]]:
        """Compress tool schemas in message content."""
        compressor = ToolSchemaCompressor()
        compressed, result = compressor.compress_messages(messages, model=model)
        if result.references_created > 0:
            logger.debug(
                "Tool schema compression: %s schemas extracted, "
                "%s deduplicated, %s refs created, "
                "%d tokens saved",
                result.schemas_extracted,
                result.schemas_deduplicated,
                result.references_created,
                result.tokens_saved,
            )
        return compressed

    def apply(
        self,
        messages: list[dict[str, Any]],
        model: str = "gpt-4o",
        config: CompressConfig | None = None,
    ) -> TransformResult:
        """Run the full compression pipeline on messages."""
        if not messages:
            return TransformResult(
                messages=[], tokens_before=0, tokens_after=0, transforms_applied=[]
            )

        tokens_before = count_tokens_messages(messages, model)
        config = config or CompressConfig()

        # Profiles are explicit presets. Applying them implicitly made it
        # impossible to distinguish a caller's explicit value from a dataclass
        # default (notably the proxy's protect_recent=0).
        if config.use_model_profile:
            config = apply_profile(model, config)
        risk_policy = RiskPolicy()
        risk_assessment = (
            risk_policy.assess_mappings(messages)
            if config.risk_policy_enabled
            else RiskAssessment((), ())
        )
        policy_original = list(messages)

        def restore_policy(value: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return risk_policy.restore(policy_original, value, risk_assessment)

        # Compute salience scores before compression
        if getattr(config, "track_salience", True):
            salience_scores_before = [_compute_salience(msg.get("content", "")) for msg in messages]
        else:
            salience_scores_before = None
        self._applied_transforms = []
        self._warnings = []
        self._phase_reports = []
        self._disabled_phases = {name.lower() for name in config.disabled_phases}

        current_messages = list(messages)

        # Phase 0: Stable prefix cache with delta encoding (llama.cpp KV-cache alignment)
        # For llama.cpp backends, the server matches the tokenized prefix
        # against each request. If we compress the *entire* message batch
        # as one unit, the compressed system-prompt output varies depending
        # on the conversation tail, so the prefix is never identical
        # turn-over-turn. This phase decomposes the prompt into a stable
        # prefix (system prompt, tools, instructions) and a conversation
        # tail, caches the compressed prefix, and prepends it on every
        # request — guaranteeing a byte-identical prefix that the server
        # can match reliably. Additionally, the prefix KV cache computes
        # a delta encoding for the tail, enabling llama.cpp to reuse KV
        # blocks for the prefix and compute only the delta.
        prefix_cached = False
        prefix_kv_result: PrefixKVResult | None = None
        if self._stable_prefix_cache is not None and not self._disabled_phases:
            # Try cache first
            prefix_entry = self._stable_prefix_cache.get(
                _spc_prefix_key(current_messages, model)
            )
            if prefix_entry is not None:
                # Cache hit — prepend cached compressed prefix + original tail
                tail = [msg for msg in current_messages
                        if not _spc_is_stable(msg)]
                current_messages = [*prefix_entry.prefix_messages, *tail]
                prefix_cached = True
                self._applied_transforms.append("prefix_cache_hit")

                # Compute delta encoding if PrefixKVCache is available
                if self._prefix_kv_cache is not None:
                    prefix_kv_result = self._prefix_kv_cache.get_delta(
                        current_messages, model
                    )

                logger.debug("Stable prefix cache hit: %d prefix msgs + %d tail msgs", len(prefix_entry.prefix_messages), len(tail))
            else:
                # Cache miss — will cache after first full compression
                pass

        # Classify Read results before any phase that may alter their bytes.
        # Fresh reads are working copies: models commonly copy an exact span
        # from them into an Edit `old_text` argument, so every subsequent
        # transform must preserve their payload verbatim.
        ccr_hashes: list[str] = []
        fresh_read_snapshots: dict[str, Any] = {}
        lifecycle_enabled = config.read_lifecycle_enabled
        lifecycle_holder: dict[str, Any] = {}

        def run_read_lifecycle(phase_messages: list[dict[str, Any]]) -> PhaseProposal:
            lifecycle_config = ReadLifecycleConfig(
                enabled=True,
                compress_stale=lifecycle_enabled and config.compress_stale,
                compress_superseded=lifecycle_enabled and config.compress_superseded,
                min_size_bytes=config.min_read_lifecycle_bytes,
                protect_recent=config.protect_recent,
                query_terms=frozenset(latest_query_terms(phase_messages)) if config.query_aware else frozenset(),
            )
            lifecycle_result = classify_reads(
                phase_messages,
                lifecycle_config,
                self.compression_store if lifecycle_enabled else None,
            )
            lifecycle_holder["result"] = lifecycle_result
            warnings = lifecycle_result.warnings
            if lifecycle_result.transforms_applied:
                warnings += (f"read_lifecycle: {len(lifecycle_result.transforms_applied)} read results compressed",)
            return PhaseProposal(
                restore_policy(lifecycle_result.messages),
                metadata={
                    "reads_stale": lifecycle_result.reads_stale,
                    "reads_superseded": lifecycle_result.reads_superseded,
                    "reads_fresh": lifecycle_result.reads_fresh,
                },
                warnings=warnings,
            )

        current_messages = self._run_phase(
            name="read_lifecycle",
            transform_name="read_lifecycle",
            messages=current_messages,
            transform=run_read_lifecycle,
            model=model,
            protected_spans=risk_assessment.protected_spans,
            reversible=self.compression_store is not None,
            confidence=1.0,
        )
        lifecycle_result = lifecycle_holder.get("result")
        if lifecycle_result is not None:
            ccr_hashes = lifecycle_result.ccr_hashes
            fresh_read_snapshots = _snapshot_read_results(
                current_messages, lifecycle_result.fresh_tool_call_ids
            )

        protected_spans = (
            *risk_assessment.protected_spans,
            *(f"tool_call:{key}" for key in fresh_read_snapshots),
        )

        def preserve_reads(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return restore_policy(_restore_read_results(output, fresh_read_snapshots))

        # Phase 1: Output shaping (pass protect_recent to avoid modifying protected messages)
        if self.output_shaping:
            self.output_shaper.protect_recent = config.protect_recent
            current_messages = self._run_phase(
                name="output_shaper",
                transform_name="output_shaper",
                messages=current_messages,
                transform=lambda value: _restore_read_results_no_risk(
                    self.output_shaper.apply(value), fresh_read_snapshots
                ),
                model=model,
                protected_spans=protected_spans,
                confidence=0.9,
            )

        # Phase 2: Cache alignment
        if self.cache_align_enabled:
            def align(value: list[dict[str, Any]]) -> PhaseProposal:
                output = _restore_read_results_no_risk(
                    self.cache_aligner.apply(value), fresh_read_snapshots
                )
                return PhaseProposal(output, warnings=tuple(self.cache_aligner.get_warnings()))

            current_messages = self._run_phase(
                name="cache_aligner",
                transform_name="cache_aligner",
                messages=current_messages,
                transform=align,
                model=model,
                protected_spans=protected_spans,
                confidence=1.0,
            )

        # Phase 2.5: JSON canonicalization (llama.cpp KV cache alignment)
        # Canonicalizes embedded JSON — key ordering, numeric formatting,
        # whitespace — so the tokenized output is identical turn-over-turn.
        # This is critical for llama.cpp's byte-for-byte KV cache prefix
        # matching: two JSON documents that differ only in key order tokenize
        # to different tokens and therefore bust the cache.
        if self._json_canonicalizer is not None:
            # Extract protected indices from protected_spans (format: "message:N")
            protected_indices: set[int] = set()
            for span in protected_spans:
                if span.startswith("message:"):
                    with contextlib.suppress(ValueError, IndexError):
                        protected_indices.add(int(span.split(":", 1)[1]))

            _json_canon = self._json_canonicalizer

            def canonicalize(value: list[dict[str, Any]]) -> PhaseProposal:
                result = _json_canon.canonicalize(
                    value, backend=self.backend, protected_indices=protected_indices
                )
                # Use read-only restoration: preserve fresh Read results but
                # do NOT apply risk-policy restoration, which would undo the
                # canonicalization the compression phase would later re-apply.
                output = _restore_read_results_no_risk(result.messages, fresh_read_snapshots)
                warnings: tuple[str, ...] = ()
                if result.canonicalized_count > 0:
                    warnings = (
                        f"json_canonicalization: {result.canonicalized_count} "
                        f"JSON spans canonicalized, "
                        f"~{result.tokens_saved} tokens saved (cache alignment)",
                    )
                return PhaseProposal(output, warnings=warnings)

            current_messages = self._run_phase(
                name="json_canonicalization",
                transform_name="json_canonicalization",
                messages=current_messages,
                transform=canonicalize,
                model=model,
                protected_spans=protected_spans,
                confidence=1.0,
            )

        # Phase 2.58: Token-level normalization/verification (llama.cpp KV cache alignment)
        # Optimizes text at the token level to ensure consistent token sequences.
        # This complements character-level normalization by verifying that
        # normalized text produces identical token sequences across turns.
        if self._token_normalizer is not None:
            _token_norm = self._token_normalizer

            def normalize_tokens(value: list[dict[str, Any]]) -> PhaseProposal:
                token_count = 0
                output = list(value)
                for i, msg in enumerate(value):
                    content = msg.get("content", "")
                    if isinstance(content, str) and content.strip():
                        result = _token_norm.optimize(
                            content, backend=self.backend
                        )
                        if result.text != content:
                            output[i] = {**msg, "content": result.text}
                            token_count += 1

                # Use read-only restoration: preserve fresh Read results but
                # do NOT apply risk-policy restoration.
                output = _restore_read_results_no_risk(output, fresh_read_snapshots)
                warnings: tuple[str, ...] = ()
                if token_count > 0:
                    warnings = (
                        f"token_normalization: {token_count} messages "
                        f"optimized at token level (cache alignment)",
                    )
                return PhaseProposal(output, warnings=warnings)

            current_messages = self._run_phase(
                name="token_normalization",
                transform_name="token_normalization",
                messages=current_messages,
                transform=normalize_tokens,
                model=model,
                protected_spans=protected_spans,
                confidence=1.0,
            )

        # Phase 2.59: Token boundary alignment (llama.cpp KV cache alignment)
        # Ensures normalization happens at token boundaries, not character boundaries.
        # This prevents token boundary shifts that cause KV cache misses.
        if self._token_boundary_aligner is not None:
            _token_align = self._token_boundary_aligner

            def align_tokens(value: list[dict[str, Any]]) -> PhaseProposal:
                boundary_count = 0
                output = list(value)
                for i, msg in enumerate(value):
                    content = msg.get("content", "")
                    if isinstance(content, str) and content.strip():
                        result = _token_align.align(
                            content, backend=self.backend
                        )
                        if result.text != content:
                            output[i] = {**msg, "content": result.text}
                            boundary_count += result.boundary_shifts

                # Use read-only restoration: preserve fresh Read results but
                # do NOT apply risk-policy restoration.
                output = _restore_read_results_no_risk(output, fresh_read_snapshots)
                warnings: tuple[str, ...] = ()
                if boundary_count > 0:
                    warnings = (
                        f"token_boundary_alignment: {boundary_count} shifts "
                        f"corrected at token boundaries (cache alignment)",
                    )
                return PhaseProposal(output, warnings=warnings)

            current_messages = self._run_phase(
                name="token_boundary_alignment",
                transform_name="token_boundary_alignment",
                messages=current_messages,
                transform=align_tokens,
                model=model,
                protected_spans=protected_spans,
                confidence=1.0,
            )

        # Phase 2.9: Semantic cross-turn dedup
        if self._semantic_dedup_enabled:
            if self._semantic_dedup is None:
                self._semantic_dedup = SemanticDedup(
                    model_path=self._semantic_dedup_model_path
                    or getattr(config, "semantic_dedup_model_path", None),
                    config_path=self._semantic_dedup_config_path
                    or getattr(config, "semantic_dedup_config_path", None),
                    vocab_path=self._semantic_dedup_vocab_path
                    or getattr(config, "semantic_dedup_vocab_path", None),
                    threshold=getattr(
                        config, "semantic_dedup_threshold", self._semantic_dedup_threshold
                    ),
                    protect_recent=getattr(config, "protect_recent", 0),
                )
            semantic_dedup = self._semantic_dedup
            def semantic(value: list[dict[str, Any]]) -> PhaseProposal:
                dedup_result: SemanticDedupResult = semantic_dedup.dedup(
                    value, model=model
                )
                output = _restore_read_results_no_risk(dedup_result.messages, fresh_read_snapshots)
                warnings = tuple(dedup_result.warnings)
                if dedup_result.dedup_count > 0:
                    warnings += (
                        (
                            f"semantic_dedup: {dedup_result.dedup_count} semantically "
                            f"similar blocks replaced, {dedup_result.tokens_saved} tokens saved"
                        ),
                    )
                return PhaseProposal(
                    output,
                    metadata={"dedup_count": dedup_result.dedup_count},
                    warnings=warnings,
                )

            current_messages = self._run_phase(
                name="semantic_dedup",
                transform_name="semantic_dedup",
                messages=current_messages,
                transform=semantic,
                model=model,
                protected_spans=protected_spans,
                confidence=config.semantic_dedup_threshold,
            )

        # Phase 2.8: KV cache optimization (prefix dedup + token-boundary alignment)
        #
        # The prefix-pointer rewrite trades tokens for text that no longer
        # matches the original prompt byte-for-byte. That's fine for a
        # stateless API (openai) but actively harmful against a backend with
        # a real, prefix-matched KV cache (llama_cpp): rewriting the shared
        # prefix destroys the byte-identical match the server needs to reuse
        # cached key/value state, forcing full reprocessing instead of a
        # cache hit. Always skip it for llama_cpp regardless of the flag.
        if self._kv_cache_optimization_enabled and self.backend != "llama_cpp":
            if self._kv_optimizer is None:
                self._kv_optimizer = KVOptimizer(
                    min_prefix_bytes=self._kv_cache_min_prefix_bytes,
                    min_occurrences=self._kv_cache_min_occurrences,
                )
            kv_optimizer = self._kv_optimizer
            def optimize_kv(value: list[dict[str, Any]]) -> PhaseProposal:
                kv_result = kv_optimizer.optimize(value, model=model)
                output = _restore_read_results_no_risk(kv_result.messages, fresh_read_snapshots)
                warnings: tuple[str, ...] = ()
                if kv_result.prefix_dedup_count > 0 or kv_result.token_boundary_aligned > 0:
                    warnings = (
                        (
                            f"kv_cache_optimization: {kv_result.prefix_dedup_count} prefixes "
                            f"deduped, {kv_result.token_boundary_aligned} messages aligned"
                        ),
                    )
                return PhaseProposal(output, metadata=kv_result.metadata, warnings=warnings)

            current_messages = self._run_phase(
                name="kv_cache_optimization",
                transform_name="kv_cache_optimization",
                messages=current_messages,
                transform=optimize_kv,
                model=model,
                protected_spans=protected_spans,
                confidence=0.8,
            )

        # Phase 2.95: Tool schema compression
        # Deduplicates and compresses tool schemas in message content.
        # Tool definitions (often 10-50KB) are repeated every request —
        # this phase replaces duplicate schemas with compact references
        # like [tool:calc_temperature] and injects a consolidated header.
        current_messages = self._run_phase(
            name="tool_schema_compression",
            transform_name="tool_schema_compression",
            messages=current_messages,
            transform=lambda value: self._compress_tool_schemas(value, model),
            model=model,
            protected_spans=protected_spans,
            confidence=1.0,
        )
        # Phase 3: Compression
        if self.compress_enabled:
            current_messages = self._run_phase(
                name="Compression",
                transform_name="compress",
                messages=current_messages,
                transform=lambda value: risk_policy.restore(
                    current_messages,
                    _preserve_phase_safe(
                        current_messages,
                        self.compressor.apply(
                            value, config, model=model,
                            protected_indices=set(risk_assessment.protected_indices) | {
                                index for index, message in enumerate(value)
                                if (isinstance(message.get("tool_call_id"), str) and message.get("tool_call_id") in fresh_read_snapshots)
                                or (message.get("type") == "function_call_output" and isinstance(message.get("call_id"), str)
                                    and message.get("call_id") in fresh_read_snapshots)
                            },
                        ),
                        fresh_read_snapshots,
                    ),
                    risk_assessment,
                ),
                model=model,
                protected_spans=protected_spans,
                confidence=0.85,
            )

        # Phase 4: Thinking compaction
        if self.thinking_compact_enabled:
            current_messages = self._run_phase(
                name="thinking_compactor",
                transform_name="thinking_compactor",
                messages=current_messages,
                transform=lambda value: preserve_reads(
                    self.thinking_compactor.apply(value)
                ),
                model=model,
                protected_spans=protected_spans,
                confidence=1.0,
            )

        # Phase 5: CCR tool injection
        if self.ccr_enabled:
            def inject_ccr(value: list[dict[str, Any]]) -> list[dict[str, Any]]:
                nonlocal ccr_hashes
                injector = CCRToolInjector(provider="openai")
                if self.compression_store is None:
                    return value
                injector.scan_for_markers(value, store=self.compression_store)
                ccr_hashes = list(dict.fromkeys([*ccr_hashes, *injector.detected_hashes]))
                if injector.has_compressed_content:
                    return injector.inject_system_instructions(value)
                return value

            current_messages = self._run_phase(
                name="ccr_tool_injection",
                transform_name="ccr_tool_injection",
                messages=current_messages,
                transform=inject_ccr,
                model=model,
                protected_spans=protected_spans,
                reversible=True,
                confidence=1.0,
                allow_inflation=True,
                preserve_message_count=False,
            )

        # Final exact dedup: targets and indices must reflect all preceding
        # content rewrites and CCR instruction insertion.
        final_protected = set(RiskPolicy().assess_mappings(current_messages).protected_indices) if config.risk_policy_enabled else set()
        final_protected.update(range(
            max(0, len(current_messages) - max(config.protect_recent, 0)), len(current_messages),
        ))
        protected_spans = (
            *(f"message:{index}" for index in sorted(final_protected)),
            *(span for span in protected_spans if span.startswith("tool_call:")),
        )
        # Cross-turn dedup
        if self.cross_turn_dedup_enabled:
            def cross_turn(value: list[dict[str, Any]]) -> list[dict[str, Any]]:
                output = list(value)
                blocks = [
                    DedupBlock(i, msg.get("content", "")) for i, msg in enumerate(value)
                ]
                deduped = dedup_blocks(blocks, model=model, protected_indices=final_protected)
                for i, block in enumerate(deduped):
                    if i < len(value) and isinstance(value[i].get("content"), str):
                        output[i] = {**value[i], "content": block.content}
                # Use read-only restoration to preserve KV-cache alignment
                # (sequential normalization) applied by earlier phases.
                return _restore_read_results_no_risk(output, fresh_read_snapshots)

            current_messages = self._run_phase(
                name="cross_turn_dedup",
                transform_name="cross_turn_dedup",
                messages=current_messages,
                transform=cross_turn,
                model=model,
                protected_spans=protected_spans,
                reversible=True,
                confidence=1.0,
            )

        tokens_after = count_tokens_messages(current_messages, model)

        # Inflation guard: if the pipeline made things worse, revert to the
        # original messages rather than ship an inflated result. Independent
        # of salience tracking, which is purely for the metadata below.
        if tokens_after > tokens_before:
            logger.warning("Compression inflated tokens; reverting to original")
            inflation_metadata: dict[str, Any] = {
                "cache_metrics": self.cache_aligner.get_metrics(),
                "salience_scores_before": salience_scores_before,
                "phase_reports": self._phase_reports,
                "risk_assessment": list(risk_assessment.labels),
            }
            if self._stable_prefix_cache is not None:
                inflation_metadata["prefix_cache"] = self._stable_prefix_cache.to_dict()
            return TransformResult(
                messages=messages,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                transforms_applied=["inflation_guard"],
                warnings=self._warnings,
                metadata=inflation_metadata,
            )

        # Phase N: Cache the compressed prefix for future requests.
        # After the first full compression pass, store the stable prefix
        # (system prompt, tools, etc.) so the next request can reuse it
        # and get a byte-identical tokenized prefix — the key to llama.cpp
        # KV cache hits.
        if self._stable_prefix_cache is not None and not prefix_cached and not self._disabled_phases:
            # Extract the compressed prefix from current_messages
            compressed_prefix = [msg for msg in current_messages
                                 if _spc_is_stable(msg)]
            if compressed_prefix:
                self._stable_prefix_cache.put(
                    _spc_prefix_key(current_messages, model),
                    compressed_prefix,
                    [],  # tail is empty on first pass since we compressed everything
                )

        # Compute salience scores after compression
        if getattr(config, "track_salience", True):
            salience_scores_after = [
                _compute_salience(msg.get("content", "")) for msg in current_messages
            ]
        else:
            salience_scores_after = None

        metadata: dict[str, Any] = {
            "cache_metrics": self.cache_aligner.get_metrics(),
            "phase_reports": self._phase_reports,
            "risk_assessment": list(risk_assessment.labels),
        }
        if self._stable_prefix_cache is not None:
            prefix_cache_dict = self._stable_prefix_cache.to_dict()
            # Add delta information if available
            if prefix_kv_result is not None:
                prefix_cache_dict["delta"] = {
                    "total_changes": prefix_kv_result.delta.total_changes,
                    "token_count": prefix_kv_result.delta.token_count,
                    "insertions": len(prefix_kv_result.delta.insertions),
                    "deletions": len(prefix_kv_result.delta.deletions),
                    "replacements": len(prefix_kv_result.delta.replacements),
                    "unchanged": len(prefix_kv_result.delta.unchanged),
                }
            metadata["prefix_cache"] = prefix_cache_dict
        if salience_scores_before is not None:
            metadata["salience_scores_before"] = salience_scores_before
        if salience_scores_after is not None:
            metadata["salience_scores_after"] = salience_scores_after
        if ccr_hashes:
            metadata["ccr_hashes"] = ccr_hashes

        return TransformResult(
            messages=current_messages,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            transforms_applied=self._applied_transforms,
            warnings=self._warnings,
            metadata=metadata,
        )


def create_default_pipeline(
    compress_enabled: bool = True,
    cache_align_enabled: bool = False,
) -> TransformPipeline:
    """Create a default TransformPipeline with sensible settings."""
    return TransformPipeline(
        compress_enabled=compress_enabled,
        cache_align_enabled=cache_align_enabled,
        ccr_enabled=True,
        output_shaping=False,
        verbosity_level=2,
    )


# Pre-compiled regex patterns (compiled once at module load).
# Patterns are ordered from most-specific to most-generic to avoid
# accidentally matching content that is semantically important.
_UUID_PATTERN = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)
_ISO_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)
# UUID-like hex identifiers (no dashes, commonly used as request/session IDs).
_HEX_ID_PATTERN = re.compile(
    r"\b[0-9a-f]{32,64}\b"
)
# Numeric IDs with optional prefix (e.g. "req-abc123", "session:deadbeef").
# Hex IDs with keyword prefix (e.g. req-abc123, session:deadbeef).
# Split into two simpler patterns to avoid raw-string quoting issues.
_HEX_PREFIX_KEYWORD = re.compile(
    r"(?:req|session|job|run|tx|correlation|trace|span|event|id|uuid)[_-]"
)
_HEX_PREFIX_ID = re.compile(
    r"[0-9a-f]{8,32}(?=[\s\x27\"\],)])"
)
# Only match when they appear in contexts where they're clearly timestamps,
# not when they're part of normal data (like file sizes or counts).
_EPOCH_PATTERN = re.compile(
    r"\b(1\d{9}|1\d{12})\b"
)
# File paths with PIDs (e.g. "/tmp/file.pid12345", "./log.12345").
_PID_PATH_PATTERN = re.compile(
    r"(\.[pP][iI][dD]|\.pid\d{3,7})"
)

class CacheAligner:
    """Detects volatile content that busts KV cache alignment.

    Replaces ephemeral identifiers with fixed placeholders so that the
    tokenized prefix of a prompt stays byte-identical across turns.
    Only runs when enabled=True.

    Patterns replaced (in order):
    1. UUIDs (8-4-4-4-12 hex format)
    2. ISO-8601 timestamps
    3. Long hex strings (32-64 chars, no dashes)
    4. Prefix-tagged hex IDs (req-abc123, session:deadbeef)
    5. Epoch timestamps (10-digit seconds or 13-digit milliseconds)
    6. PID suffixes in file paths
    """

    # Placeholder strings — kept short to minimize token inflation.
    _UUID_PH = "[UUID]"
    _TIMESTAMP_PH = "[TS]"
    _HEX_ID_PH = "[HEXID]"
    _HEX_PREFIX_PH = "[HEXPREF]"
    _EPOCH_PH = "[EPOCH]"
    _PID_PH = "[PID]"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._warnings: list[str] = []
        self._metrics: dict[str, Any] = {
            "detected": 0,
            "aligned": 0,
            "uuid": 0,
            "timestamp": 0,
            "hex_id": 0,
            "hex_prefix": 0,
            "epoch": 0,
            "pid": 0,
        }

    def apply(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply cache alignment — replace volatile tokens with placeholders."""
        if not self.enabled:
            return messages

        result = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                # Fast pre-check: skip all regex if content has none of the
                # marker characters that indicate volatile content.
                if self._has_volatile_markers(content):
                    content = self._align_content(content)
                self._metrics["aligned"] += 1
            result.append({**msg, "content": content})
        return result

    @staticmethod
    def _has_volatile_markers(content: str) -> bool:
        """Quick pre-check to skip regex compilation on clean content."""
        # UUIDs need dashes + hex digits
        if "-" in content and any(c in content for c in "abcdef0123456789"):
            return True
        # ISO timestamps need 'T' and digits
        if "T" in content and any(c.isdigit() for c in content[:20]):
            return True
        # Hex IDs need enough hex characters
        hex_chars = sum(1 for c in content if c in "0123456789abcdefABCDEF")
        if hex_chars >= 32:
            return True
        # Epoch timestamps
        if any(c.isdigit() for c in content):
            # Look for 10 or 13 consecutive digits
            import re as _re
            if _re.search(r"\b1\d{9,12}\b", content):
                return True
        return False

    def _align_content(self, content: str) -> str:
        """Apply all volatile-content replacements to a string."""
        # 1. UUIDs (most specific, must come first)
        if _UUID_PATTERN.search(content):
            old = content
            content = _UUID_PATTERN.sub(self._UUID_PH, content)
            if content != old:
                self._metrics["detected"] += 1
                self._metrics["uuid"] += 1

        # 2. ISO timestamps
        if _ISO_PATTERN.search(content):
            old = content
            content = _ISO_PATTERN.sub(self._TIMESTAMP_PH, content)
            if content != old:
                self._metrics["detected"] += 1
                self._metrics["timestamp"] += 1

        # 3. Long hex strings (no dashes, 32-64 hex chars)
        if _HEX_ID_PATTERN.search(content):
            old = content
            content = _HEX_ID_PATTERN.sub(self._HEX_ID_PH, content)
            if content != old:
                self._metrics["detected"] += 1
                self._metrics["hex_id"] += 1

        # 4. Prefix-tagged hex IDs (two-pass: keyword + hex ID)
        if _HEX_PREFIX_KEYWORD.search(content):
            old = content
            content = _HEX_PREFIX_ID.sub(self._HEX_PREFIX_PH, content)
            if content != old:
                self._metrics["detected"] += 1
                self._metrics["hex_prefix"] += 1

        # 5. Epoch timestamps
        if _EPOCH_PATTERN.search(content):
            old = content
            content = _EPOCH_PATTERN.sub(self._EPOCH_PH, content)
            if content != old:
                self._metrics["detected"] += 1
                self._metrics["epoch"] += 1

        # 6. PID path suffixes
        if _PID_PATH_PATTERN.search(content):
            old = content
            content = _PID_PATH_PATTERN.sub(self._PID_PH, content)
            if content != old:
                self._metrics["detected"] += 1
                self._metrics["pid"] += 1

        return content

    def get_warnings(self) -> list[str]:
        return self._warnings

    def get_metrics(self) -> dict[str, Any]:
        return self._metrics.copy()
