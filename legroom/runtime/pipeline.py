"""Run compression transforms while preserving protected messages and fresh reads."""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from itertools import batched
from threading import RLock
from typing import Any, ClassVar, Literal
from uuid import uuid4

from ..analysis.cache_audit import VOLATILE_PATTERN
from ..analysis.calibration import CompressionCalibration
from ..analysis.cross_turn_dedup import DedupBlock, dedup_blocks
from ..analysis.query_relevance import latest_query_terms
from ..analysis.read_lifecycle import ReadLifecycleConfig, ReadLifecycleResult, classify_reads
from ..analysis.tokenizer import count_tokens_messages
from ..ccr.compression_store import CompressionStore
from ..ccr.tool_injection import CCRToolInjector
from ..compressors.compressor_registry import _compute_salience
from ..compressors.content_detector import ContentDetector
from ..compressors.content_router import ContentRouter
from ..compressors.json_canonicalizer import JsonCanonicalizer
from ..compressors.kv_cache_optimizer import KVOptimizer
from ..compressors.lossless_compaction import compact_lossless
from ..compressors.models import apply_profile
from ..compressors.recursive_json import route_embedded_json
from ..compressors.semantic_dedup import SemanticDedup, SemanticDedupResult
from ..compressors.text_compressor import _protected_sentence_indices, _split_sentences_cached
from ..compressors.tool_schema_compressor import ToolSchemaCompressor
from ..output.shaper import OutputShaper
from .config import CompressConfig, CompressResult
from .phases import CallablePhase, Messages, PhaseContext, PhaseProposal, PhaseRunner, _same_value
from .prefix_kv_cache import PrefixKVCache, PrefixKVResult
from .risk_policy import RiskAssessment, RiskPolicy
from .stable_prefix import StablePrefixCache, _prefix_length
from .stable_prefix import _prefix_key as _spc_prefix_key

logger = logging.getLogger(__name__)


def _has_duplicate_text(messages: Messages) -> bool:
    """Only identical whole strings can become cross-turn pointers."""
    seen: set[str] = set()
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            if content in seen:
                return True
            seen.add(content)
    return False


def _snapshot_read_results(
    messages: Messages, tool_call_ids: set[str]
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
    messages: Messages, snapshots: dict[str, Any]
) -> Messages:
    """Restore byte-faithful fresh Read payloads after a transform phase."""
    if not snapshots:
        return messages

    restored: Messages = []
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

    Small local batches run inline to avoid per-request thread startup.
    Model calls and larger batches can overlap independent work.
    """

    def __init__(
        self,
        cache: ContentHashCache | None = None,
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
        text_selection_strategy: Literal["tfidf", "mmr", "adaptive", "semantic"] = "tfidf",
        semantic_selector: SemanticDedup | None = None,
    ) -> None:
        self._router = ContentRouter(
            semantic_selector=semantic_selector,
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
        self._model_enabled = ml_compress_enabled or llm_summarize_enabled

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
            if rewritten["content"] == msg["output"]:
                return msg
            return {**msg, "output": rewritten["content"]}
        if "content" not in msg:
            return msg
        content = msg.get("content", "")
        if isinstance(content, list):
            replacements: list[Any] | None = None
            preceding_context = False
            for index, block in enumerate(content):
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
                    if text != block["text"]:
                        if replacements is None:
                            replacements = list(content)
                        replacements[index] = {**block, "text": text}
                else:
                    preceding_context = False
            return msg if replacements is None else {**msg, "content": replacements}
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
            if ("\x1b[" in content and not query_terms and not protected_sentences
                    and self._detector.detect(content) in {"text", "log", "search"}):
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
        return msg if content is msg["content"] else {**msg, "content": content}

    def apply(
        self, messages: Messages, config: CompressConfig, model: str = "gpt-4o",
        protected_indices: set[int] | None = None,
    ) -> Messages:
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
        if (len(eligible) <= 1 or self._max_workers == 1
                or (not self._model_enabled and len(eligible) < 8)):
            for index in eligible:
                result[index] = self._compress_single(messages[index], query_terms, model)
            return result
        # Amortize scheduling and future allocation for cheap local work.
        # Keep model requests independent so a slow call cannot stall a batch.
        batch_size = 1 if self._model_enabled else max(1, len(eligible) // (4 * self._max_workers))

        def process(indices: tuple[int, ...]) -> list[tuple[int, dict[str, Any]]]:
            return [
                (index, self._compress_single(messages[index], query_terms, model))
                for index in indices
            ]

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            for batch in executor.map(process, batched(eligible, batch_size)):
                for index, rewritten in batch:
                    result[index] = rewritten
        return result


# Overrides may mutate their inputs, so only the original implementation can
# share the previous phase's snapshot.
_BUILTIN_APPLY = CompressPhase.apply
_BUILTIN_COMPRESS_SINGLE = CompressPhase._compress_single


_THINKING_PATTERN = re.compile(r"\A\s*<think>.*?</think>\s*", re.DOTALL)


class ThinkingCompactor:
    """Strips thinking/reasoning blocks from messages."""

    @staticmethod
    def has_candidates(messages: Messages) -> bool:
        return any(
            msg.get("role") == "assistant" and isinstance(msg.get("content"), str)
            and "<think>" in msg["content"] for msg in messages
        )

    def apply(self, messages: Messages) -> Messages:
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
        text_selection_strategy: Literal["tfidf", "mmr", "adaptive", "semantic"] = "tfidf",
        *,
        shared_prefix_cache: StablePrefixCache | None = None,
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
        self._stable_prefix_cache = shared_prefix_cache
        if stable_prefix_cache_enabled and self._stable_prefix_cache is None:
            self._stable_prefix_cache = StablePrefixCache(maxsize=stable_prefix_cache_maxsize)
        selector = None
        if text_selection_strategy == "semantic":
            selector = SemanticDedup(
                model_path=semantic_dedup_model_path, vocab_path=semantic_dedup_vocab_path,
                threshold=semantic_dedup_threshold,
            )
        self.compressor = CompressPhase(
            semantic_selector=selector,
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
        # Semantic dedup — created lazily in apply() when config is known
        self._semantic_dedup_enabled = semantic_dedup_enabled
        self._semantic_dedup_threshold = semantic_dedup_threshold
        self._semantic_dedup_model_path = semantic_dedup_model_path
        self._semantic_dedup_config_path = semantic_dedup_config_path
        self._semantic_dedup_vocab_path = semantic_dedup_vocab_path
        self._semantic_dedup: SemanticDedup | None = None

        # Prefix pointers would break llama.cpp cache hits.
        self._kv_optimizer = (
            KVOptimizer(
                min_prefix_bytes=kv_cache_min_prefix_bytes, min_occurrences=kv_cache_min_occurrences
            )
            if kv_cache_optimization_enabled and backend != "llama_cpp"
            else None
        )

        # JSON canonicalizer — auto-enabled for llama_cpp backend.
        self._json_canonicalizer: JsonCanonicalizer | None = (
            JsonCanonicalizer() if backend == "llama_cpp" else None
        )

        self._prefix_kv_cache = (
            PrefixKVCache(stable_prefix_cache=self._stable_prefix_cache)
            if stable_prefix_cache_enabled
            else None
        )

    def _compress_tool_schemas(
        self,
        messages: Messages,
        model: str = "gpt-4o",
    ) -> Messages:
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
        messages: Messages,
        model: str = "gpt-4o",
        config: CompressConfig | None = None,
    ) -> CompressResult:
        """Run the full compression pipeline on messages."""
        if not messages:
            return CompressResult(
                messages=[], tokens_before=0, tokens_after=0, tokens_saved=0, transforms_applied=[]
            )

        tokens_before = count_tokens_messages(messages, model)
        config = config or CompressConfig()

        if config.use_model_profile:
            config = apply_profile(model, config)
        risk_policy = RiskPolicy()
        risk_assessment = (
            risk_policy.assess_mappings(messages)
            if config.risk_policy_enabled
            else RiskAssessment((), ())
        )

        if config.track_salience:
            salience_scores_before = [_compute_salience(msg.get("content", "")) for msg in messages]
        else:
            salience_scores_before = None
        applied: list[str] = []
        pipeline_warnings: list[str] = []
        reports: list[dict[str, Any]] = []
        disabled_phases = {name.lower() for name in config.disabled_phases}

        current_messages = list(messages)

        # Reuse the compressed prefix verbatim so llama.cpp can match its KV cache.
        current_tokens = tokens_before
        prefix_cached = False
        prefix_kv_result: PrefixKVResult | None = None
        if self._stable_prefix_cache is not None and not disabled_phases:
            end = _prefix_length(current_messages)
            prefix_entry = (
                self._stable_prefix_cache.get(_spc_prefix_key(current_messages, model))
                if end else None
            )
            if prefix_entry is not None:
                tail = current_messages[end:]
                unchanged = _same_value(current_messages[:end], prefix_entry.prefix_messages)
                current_messages = [*prefix_entry.prefix_messages, *tail]
                if not unchanged:
                    current_tokens = count_tokens_messages(current_messages, model)
                prefix_cached = True
                applied.append("prefix_cache_hit")

                if self._prefix_kv_cache is not None:
                    prefix_kv_result = self._prefix_kv_cache.get_delta(current_messages, model)

                logger.debug(
                    "Stable prefix cache hit: %d prefix msgs + %d tail msgs",
                    len(prefix_entry.prefix_messages),
                    len(tail),
                )

        runner = PhaseRunner(strict=self.strict)
        owns_snapshot = False
        protected_spans = risk_assessment.protected_spans

        def run_phase(
            name: str,
            transform: Callable[[Messages], Messages | PhaseProposal],
            *,
            transform_name: str | None = None,
            reversible: bool = False,
            confidence: float = 1.0,
            allow_inflation: bool = False,
            preserve_message_count: bool = True,
            applicable: Callable[[Messages], bool] | None = None,
            copy_on_write: bool = False,
        ) -> None:
            nonlocal current_messages, current_tokens, owns_snapshot
            transform_name = transform_name or name
            if transform_name.lower() in disabled_phases:
                applicable = None

                def transform(value: Messages) -> PhaseProposal:
                    return PhaseProposal(value, metadata={"disabled_by_calibration": True})

            phase = CallablePhase(
                name,
                transform,
                reversible=reversible,
                confidence=confidence,
                allow_inflation=allow_inflation,
                preserve_message_count=preserve_message_count,
            )
            outcome = runner._run_counted(
                phase,
                current_messages,
                PhaseContext(model=model, protected_spans=protected_spans),
                current_tokens,
                applicable=applicable,
                copy_on_write=copy_on_write and owns_snapshot,
            )
            reports.append(asdict(outcome.report))
            pipeline_warnings.extend(outcome.warnings)
            if outcome.report.status == "applied":
                applied.append(transform_name)
            elif outcome.report.status == "failed":
                logger.warning("%s failed: %s", name, outcome.report.error)
            # A failed, rejected or inapplicable first phase can leave the
            # pipeline pointing at caller-owned nested objects.
            if outcome.messages is not current_messages:
                owns_snapshot = True
            current_messages = outcome.messages
            current_tokens = outcome.report.tokens_after

        # Fresh reads must remain exact for subsequent edits.
        ccr_hashes: list[str] = []
        fresh_read_snapshots: dict[str, Any] = {}
        lifecycle_enabled = config.read_lifecycle_enabled
        lifecycle_result: ReadLifecycleResult | None = None

        def run_read_lifecycle(phase_messages: Messages) -> PhaseProposal:
            nonlocal lifecycle_result
            lifecycle_config = ReadLifecycleConfig(
                enabled=True,
                compress_stale=lifecycle_enabled and config.compress_stale,
                compress_superseded=lifecycle_enabled and config.compress_superseded,
                min_size_bytes=config.min_read_lifecycle_bytes,
                protect_recent=config.protect_recent,
                query_terms=frozenset(latest_query_terms(phase_messages))
                if config.query_aware
                else frozenset(),
            )
            lifecycle_result = classify_reads(
                phase_messages,
                lifecycle_config,
                self.compression_store if lifecycle_enabled else None,
            )
            warnings = lifecycle_result.warnings
            if lifecycle_result.transforms_applied:
                warnings += (
                    f"read_lifecycle: {len(lifecycle_result.transforms_applied)} read results compressed",
                )
            return PhaseProposal(
                risk_policy.restore(messages, lifecycle_result.messages, risk_assessment),
                metadata={
                    "reads_stale": lifecycle_result.reads_stale,
                    "reads_superseded": lifecycle_result.reads_superseded,
                    "reads_fresh": lifecycle_result.reads_fresh,
                },
                warnings=warnings,
            )

        run_phase(
            "read_lifecycle",
            run_read_lifecycle,
            reversible=self.compression_store is not None,
        )
        if lifecycle_result is not None:
            ccr_hashes = lifecycle_result.ccr_hashes
            fresh_read_snapshots = _snapshot_read_results(
                current_messages, lifecycle_result.fresh_tool_call_ids
            )

        protected_spans = (
            *risk_assessment.protected_spans,
            *(f"tool_call:{key}" for key in fresh_read_snapshots),
        )

        def preserve_reads(output: Messages) -> Messages:
            return risk_policy.restore(
                messages, _restore_read_results(output, fresh_read_snapshots), risk_assessment
            )

        if self.output_shaping:
            self.output_shaper.protect_recent = config.protect_recent
            run_phase(
                "output_shaper",
                transform=lambda value: _restore_read_results(
                    self.output_shaper.apply(value), fresh_read_snapshots
                ),
                confidence=0.9,
            )

        if self.cache_align_enabled:

            def align(value: Messages) -> PhaseProposal:
                output = _restore_read_results(
                    self.cache_aligner.apply(value), fresh_read_snapshots
                )
                return PhaseProposal(output, warnings=tuple(self.cache_aligner.get_warnings()))

            run_phase("cache_aligner", align)

        if self._json_canonicalizer is not None:
            _json_canon = self._json_canonicalizer

            def canonicalize(value: Messages) -> PhaseProposal:
                result = _json_canon.canonicalize(
                    value,
                    backend=self.backend,
                    protected_indices=set(risk_assessment.protected_indices),
                )
                output = _restore_read_results(result.messages, fresh_read_snapshots)
                warnings: tuple[str, ...] = ()
                if result.canonicalized_count > 0:
                    warnings = (
                        f"json_canonicalization: {result.canonicalized_count} "
                        f"JSON spans canonicalized, "
                        f"~{result.tokens_saved} tokens saved (cache alignment)",
                    )
                return PhaseProposal(output, warnings=warnings)

            run_phase("json_canonicalization", canonicalize)

        if self._semantic_dedup_enabled:
            if self._semantic_dedup is None:
                self._semantic_dedup = SemanticDedup(
                    model_path=self._semantic_dedup_model_path or config.semantic_dedup_model_path,
                    config_path=self._semantic_dedup_config_path
                    or config.semantic_dedup_config_path,
                    vocab_path=self._semantic_dedup_vocab_path or config.semantic_dedup_vocab_path,
                    threshold=getattr(
                        config, "semantic_dedup_threshold", self._semantic_dedup_threshold
                    ),
                    protect_recent=config.protect_recent,
                )
            semantic_dedup = self._semantic_dedup

            def semantic(value: Messages) -> PhaseProposal:
                dedup_result: SemanticDedupResult = semantic_dedup.dedup(value, model=model)
                output = _restore_read_results(dedup_result.messages, fresh_read_snapshots)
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

            run_phase("semantic_dedup", semantic, confidence=config.semantic_dedup_threshold)

        if self._kv_optimizer is not None:
            kv_optimizer = self._kv_optimizer

            def optimize_kv(value: Messages) -> PhaseProposal:
                kv_result = kv_optimizer.optimize(value, model=model)
                output = _restore_read_results(kv_result.messages, fresh_read_snapshots)
                warnings: tuple[str, ...] = ()
                if kv_result.prefix_dedup_count > 0 or kv_result.token_boundary_aligned > 0:
                    warnings = (
                        (
                            f"kv_cache_optimization: {kv_result.prefix_dedup_count} prefixes "
                            f"deduped, {kv_result.token_boundary_aligned} messages aligned"
                        ),
                    )
                return PhaseProposal(output, metadata=kv_result.metadata, warnings=warnings)

            run_phase("kv_cache_optimization", optimize_kv, confidence=0.8)

        run_phase(
            "tool_schema_compression",
            applicable=ToolSchemaCompressor.has_candidates,
            transform=lambda value: self._compress_tool_schemas(value, model),
        )

        if self.compress_enabled:
            builtin = (
                type(self.compressor) is CompressPhase
                and getattr(self.compressor.apply, "__func__", None) is _BUILTIN_APPLY
                and getattr(self.compressor._compress_single, "__func__", None) is _BUILTIN_COMPRESS_SINGLE
            )

            def compress_content(value: Messages) -> Messages:
                protected = set(risk_assessment.protected_indices)
                if fresh_read_snapshots:
                    for index, message in enumerate(value):
                        tool_id = message.get("tool_call_id")
                        call_id = message.get("call_id")
                        if (isinstance(tool_id, str) and tool_id in fresh_read_snapshots) or (
                            message.get("type") == "function_call_output"
                            and isinstance(call_id, str)
                            and call_id in fresh_read_snapshots
                        ):
                            protected.add(index)
                output = self.compressor.apply(
                    value, config, model=model, protected_indices=protected
                )
                output = _restore_read_results(output, fresh_read_snapshots)
                # The built-in compressor never visits protected indices.
                if builtin:
                    return output
                return risk_policy.restore(current_messages, output, risk_assessment)

            run_phase(
                "Compression", compress_content, transform_name="compress", confidence=0.85,
                copy_on_write=builtin,
            )

        if self.thinking_compact_enabled:
            run_phase(
                "thinking_compactor",
                applicable=None if fresh_read_snapshots else ThinkingCompactor.has_candidates,
                transform=lambda value: preserve_reads(self.thinking_compactor.apply(value)),
            )

        if self.ccr_enabled:

            def inject_ccr(value: Messages) -> Messages:
                nonlocal ccr_hashes
                injector = CCRToolInjector(provider="openai")
                if self.compression_store is None:
                    return value
                injector.scan_for_markers(value, store=self.compression_store)
                ccr_hashes = list(dict.fromkeys([*ccr_hashes, *injector.detected_hashes]))
                if injector.has_compressed_content:
                    return injector.inject_system_instructions(value)
                return value

            run_phase(
                "ccr_tool_injection",
                applicable=lambda _: self.compression_store is not None,
                transform=inject_ccr,
                reversible=True,
                allow_inflation=True,
                preserve_message_count=False,
            )

        if self.cross_turn_dedup_enabled:
            # CCR can insert a message, so determine final positions after injection.
            final_protected = (
                set(risk_policy.assess_mappings(current_messages).protected_indices)
                if config.risk_policy_enabled
                else set()
            )
            final_protected.update(
                range(max(0, len(current_messages) - config.protect_recent), len(current_messages))
            )
            protected_spans = (
                *(f"message:{index}" for index in sorted(final_protected)),
                *(f"tool_call:{key}" for key in fresh_read_snapshots),
            )

            def cross_turn(value: Messages) -> Messages:
                output = list(value)
                blocks = [DedupBlock(i, msg.get("content", "")) for i, msg in enumerate(value)]
                deduped = dedup_blocks(blocks, model=model, protected_indices=final_protected)
                for i, block in enumerate(deduped):
                    if block is not blocks[i] and isinstance(value[i].get("content"), str):
                        output[i] = {**value[i], "content": block.content}
                return _restore_read_results(output, fresh_read_snapshots)

            run_phase(
                "cross_turn_dedup",
                applicable=None if fresh_read_snapshots else _has_duplicate_text,
                transform=cross_turn,
                copy_on_write=True,
                reversible=True,
            )

        tokens_after = current_tokens

        metadata: dict[str, Any] = {
            "cache_metrics": self.cache_aligner.get_metrics(),
            "phase_reports": reports,
            "risk_assessment": list(risk_assessment.labels),
        }
        if tokens_after > tokens_before:
            logger.warning("Compression inflated tokens; reverting to original")
            metadata["salience_scores_before"] = salience_scores_before
            if self._stable_prefix_cache is not None:
                metadata["prefix_cache"] = self._stable_prefix_cache.to_dict()
            return CompressResult(
                messages=messages,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                tokens_saved=0,
                transforms_applied=["inflation_guard"],
                warnings=pipeline_warnings,
                metadata=metadata,
            )

        if self._stable_prefix_cache is not None and not prefix_cached and not disabled_phases:
            compressed_prefix = current_messages[:_prefix_length(current_messages)]
            if compressed_prefix:
                self._stable_prefix_cache.put(
                    _spc_prefix_key(current_messages, model),
                    compressed_prefix,
                    model=model,
                )

        if self._stable_prefix_cache is not None:
            prefix_cache_dict = self._stable_prefix_cache.to_dict()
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
            metadata["salience_scores_after"] = [
                _compute_salience(msg.get("content", "")) for msg in current_messages
            ]
        if ccr_hashes:
            metadata["ccr_hashes"] = ccr_hashes

        return CompressResult(
            messages=current_messages,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_saved=tokens_before - tokens_after,
            transforms_applied=applied,
            warnings=pipeline_warnings,
            metadata=metadata,
        )


class CacheAligner:
    """Opt-in replacement of volatile values with lossy placeholders."""

    _placeholders: ClassVar[dict[str, str]] = {
        "uuid": "[UUID]",
        "timestamp": "[TS]",
        "hex_id": "[HEXID]",
        "hex_prefix": "[HEXPREF]",
        "epoch": "[EPOCH]",
        "pid": "[PID]",
    }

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

    def apply(self, messages: Messages) -> Messages:
        """Apply cache alignment — replace volatile tokens with placeholders."""
        if not self.enabled:
            return messages

        result = []
        for msg in messages:
            msg = dict(msg)
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = self._align_content(content)
                self._metrics["aligned"] += 1
            result.append(msg)
        return result

    def _align_content(self, content: str) -> str:
        seen: set[str] = set()

        def replace(match: re.Match[str]) -> str:
            kind = match.lastgroup
            assert kind is not None
            seen.add(kind)
            return (match.group("label") or "") + self._placeholders[kind]

        aligned = VOLATILE_PATTERN.sub(replace, content)
        # Historical metrics count each category once per message.
        self._metrics["detected"] += len(seen)
        for kind in seen:
            self._metrics[kind] += 1
        return aligned

    def get_warnings(self) -> list[str]:
        return self._warnings

    def get_metrics(self) -> dict[str, Any]:
        return self._metrics.copy()
