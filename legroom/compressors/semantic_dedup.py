"""Semantic cross-turn deduplication — replaces paraphrased/repeated content
across messages with pointers using lightweight ONNX sentence embeddings.

Unlike the exact-match dedup in ``cross_turn_dedup`` (which only catches
byte-for-byte duplicates), this module detects *semantic* similarity:
when turn B says "I need help with the login endpoint" and turn A already
contains a full login endpoint implementation with 90%+ embedding cosine
similarity, turn A gets compressed.

Model: loads ``Xenova/all-MiniLM-L6-v2`` (ONNX, ~82 MB) for fast
sentence-level embeddings. Falls back gracefully when the model files
or ``onnxruntime`` are not available.

Performance optimizations:
- Jaccard word-set pre-filter before expensive ONNX inference
- Batch ONNX inferences (multiple texts in one model call)
- Vectorized cosine similarity via numpy
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any, ClassVar, NotRequired, Protocol, TypedDict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ONNX embedding model (lazy, optional)
# ---------------------------------------------------------------------------

# Default model path — mirrors the Kompress-v2 path convention.
_DEFAULT_EMBED_MODEL_PATH = "models/minilm-l6-v2/model.onnx"
_DEFAULT_EMBED_CONFIG_PATH = "models/minilm-l6-v2/config.json"
_DEFAULT_EMBED_VOCAB_PATH = "models/minilm-l6-v2/vocab.txt"

# Minimum content length (bytes) before semantic dedup is worth attempting —
# short messages are unlikely to be paraphrased duplicates of longer ones.
_MIN_SEMANTIC_DEDUP_BYTES = 150

# Similarity threshold: cosine similarity above this triggers dedup.
_DEFAULT_THRESHOLD = 0.85

# Per-instance embedding caches avoid re-embedding identical content.
_EMBED_CACHE_MAX = 512
_EMBED_BATCH_MAX = 32


_RESOURCE_LOCK = RLock()


def _artifact_key(filename: str) -> tuple[str, tuple[int, int, int]]:
    path = Path(filename).resolve(strict=True)
    stat = path.stat()
    return str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=1)
def _shared_session(path: str, revision: tuple[int, int, int]):
    """Retain one CPU session across pipelines without sharing user embeddings."""
    import onnxruntime as ort

    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def _load_onnx_session(model_path: str):
    """Lazy-load the ONNX embedding session."""
    try:
        with _RESOURCE_LOCK:
            return _shared_session(*_artifact_key(model_path))
    except Exception:  # noqa: BLE001 — ONNX runtime raises custom exception types
        return None


class _EncodedInput(TypedDict):
    input_ids: list[int]
    attention_mask: list[int]
    truncated: NotRequired[bool]
    unknown_tokens: NotRequired[int]


class _Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = True) -> _EncodedInput: ...


def _untruncated_runtime(tokenizer: Any) -> Any:
    """Support both the legacy runtime and the tokenizers 1.x definition."""
    if hasattr(tokenizer, "encode"):
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer
    tokenizer.truncation = None
    tokenizer.padding = None
    return tokenizer.compile()


class _HuggingFaceTokenizer:
    """Adapt tokenizers.Tokenizer to Legroom's small embedding interface."""

    def __init__(self, vocab_path: str) -> None:
        from tokenizers import Tokenizer

        definition = Tokenizer.from_file(vocab_path)
        config = json.loads(definition.to_str())
        model_config = config["model"]
        self._max_length = (config.get("truncation") or {}).get("max_length")
        # Overflow lists are missing or empty in some tokenizer releases.
        # Encode complete input and check its length before batch padding.
        self._tokenizer = _untruncated_runtime(definition)
        unknown_token = model_config.get("unk_token")
        self._unknown_token_id = (
            self._tokenizer.token_to_id(unknown_token) if isinstance(unknown_token, str)
            else model_config.get("unk_id")
        )

    def encode(self, text: str, add_special_tokens: bool = True) -> _EncodedInput:
        encoded = self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
        truncated = self._max_length is not None and len(encoded.ids) > self._max_length
        return {
            "input_ids": list(encoded.ids),
            "attention_mask": list(encoded.attention_mask),
            "truncated": truncated,
            "unknown_tokens": encoded.ids.count(self._unknown_token_id)
            if self._unknown_token_id is not None else 0,
        }


@lru_cache(maxsize=1)
def _shared_tokenizer(path: str, revision: tuple[int, int, int]) -> _Tokenizer:
    return _HuggingFaceTokenizer(path)


def _load_tokenizer(vocab_path: str) -> _Tokenizer | None:
    """Load a tokenizer behind the uniform embedding-tokenizer interface."""
    try:
        with _RESOURCE_LOCK:
            return _shared_tokenizer(*_artifact_key(vocab_path))
    except Exception:  # noqa: BLE001
        # Fallback: naive word-piece tokenizer
        return None


class _SimpleTokenizer:
    """Minimal tokenizer for ONNX embedding models when ``tokenizers`` is
    unavailable. Handles basic word splitting and special token wrapping."""

    SPECIAL_TOKENS: ClassVar[dict[str, int]] = {
        "[PAD]": 0,
        "[CLS]": 101,
        "[SEP]": 102,
        "[UNK]": 100,
    }

    def __init__(self, vocab_path: str) -> None:
        self._vocab: dict[str, int] = {}
        try:
            with open(vocab_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if parts:
                        token = parts[0]
                        idx = int(parts[1]) if len(parts) > 1 else len(self._vocab)
                        self._vocab[token] = idx
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError("Could not load semantic-dedup vocabulary") from exc
        if not self._vocab:
            raise ValueError("Semantic-dedup vocabulary is empty")
        # Ensure special tokens are present
        for tok, idx in self.SPECIAL_TOKENS.items():
            if tok not in self._vocab:
                self._vocab[tok] = idx

    def encode(self, text: str, add_special_tokens: bool = True) -> _EncodedInput:
        """Encode text → {input_ids, attention_mask}."""
        words = text.lower().split()
        ids = []
        mask = []
        if add_special_tokens:
            ids.append(101)  # [CLS]
            mask.append(1)
        unknown_tokens = 0
        for w in words:
            # This fallback supports whole vocabulary tokens only. Unknown
            # words must not silently become evidence for equivalence.
            if w not in self._vocab or w == "[unk]":
                unknown_tokens += 1
            # Use the vocabulary token or record an unknown token.
            token_id = self._vocab.get(w, self._vocab.get("[UNK]", 100))
            ids.append(token_id)
            mask.append(1)
        if add_special_tokens:
            ids.append(102)  # [SEP]
            mask.append(1)
        # Pad to fixed length (256 for MiniLM)
        max_len = 256
        truncated = len(ids) > max_len
        ids = ids[:max_len]
        mask = mask[:max_len]
        pad_count = max(0, max_len - len(ids))
        ids.extend([0] * pad_count)
        mask.extend([0] * pad_count)
        return {"input_ids": ids, "attention_mask": mask, "truncated": truncated,
                "unknown_tokens": unknown_tokens}


# ---------------------------------------------------------------------------
# Embedding utilities
# ---------------------------------------------------------------------------


_NEGATION_RE = re.compile(r"\b(?:no|not|never|without|cannot|neither|nor)\b|\b\w+n['\u2019]t\b", re.IGNORECASE)


def _semantic_evidence(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Conservative veto signals, not a proof of semantic equivalence."""
    numeric = tuple(token for token in text.split() if any(char.isdigit() for char in token))
    negation = tuple(match.group().casefold().replace("\u2019", "'") for match in _NEGATION_RE.finditer(text))
    return numeric, negation


# Sentence removal is more destructive than replacing a message with a pointer.
# Limit inference to plain English prose without obvious factual constraints.
_SENTENCE_CONSTRAINT = re.compile(
    r"\b(?:must|shall|should|only|except|unless|however|but|instead|requires?|"
    r"required|forbidden|prohibited|denied|failed|failure|before|after|until|"
    r"today|yesterday|tomorrow|earlier|later|now|previously|still|currently|"
    r"always|all|none|every|if|may|might|can|could|would|cannot|pending)\b",
    re.IGNORECASE,
)


def _sentence_terms(text: str) -> set[str]:
    if (len(text) > 512 or not text.isascii() or not re.fullmatch(r"[A-Za-z ,'-]+[.]", text)
            or _NEGATION_RE.search(text) or _SENTENCE_CONSTRAINT.search(text)):
        return set()
    words = text.split()
    if len(words) < 7 or any(c.isupper() for c in text[1:]):
        return set()
    return set(text.lower().rstrip(".").split())


class _LexicalIndex:
    """Exact candidate index for the existing word-set Jaccard cutoff."""

    def __init__(self) -> None:
        self._lengths: dict[int, int] = {}
        self._postings: dict[str, list[int]] = {}

    def add(self, index: int, words: set[str]) -> None:
        self._lengths[index] = len(words)
        for word in words:
            self._postings.setdefault(word, []).append(index)

    def candidates(self, words: set[str], threshold: float) -> list[int]:
        cutoff = threshold ** 2
        if cutoff == 0:
            return [index for index, size in self._lengths.items() if size]
        intersections: dict[int, int] = {}
        for word in words:
            for index in self._postings.get(word, ()):
                intersections[index] = intersections.get(index, 0) + 1
        # Message order preserves the scan's first-match tie breaking.
        return sorted(index for index, shared in intersections.items()
                      if shared / (len(words) + self._lengths[index] - shared) >= cutoff)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not a or len(a) != len(b) or not all(math.isfinite(x) for vector in (a, b) for x in vector):
        return 0.0
    norm_a, norm_b = math.hypot(*a), math.hypot(*b)
    if not norm_a or not norm_b or not math.isfinite(norm_a) or not math.isfinite(norm_b):
        return 0.0
    return math.fsum((x / norm_a) * (y / norm_b) for x, y in zip(a, b, strict=True))


def _batch_cosine_similarity(query: list[float], candidates: list[list[float]]) -> list[float]:
    """Compute cosine similarity between one query and many candidates.

    Uses numpy vectorization when available for significant speedup
    over repeated Python-loop cosine_similarity calls.
    """
    if not candidates:
        return []

    try:
        import numpy as np

        q = np.array(query, dtype=np.float32)
        norms_q = np.linalg.norm(q)
        if norms_q == 0:
            return [0.0] * len(candidates)

        c_arr = np.array(candidates, dtype=np.float32)
        norms_c = np.linalg.norm(c_arr, axis=1)
        # Zero-norm candidates get 0 similarity
        valid = norms_c > 0
        sims = np.zeros(len(candidates), dtype=np.float32)
        if np.any(valid):
            sims[valid] = (c_arr[valid] @ q) / (norms_q * norms_c[valid])
        return sims.tolist()
    except ImportError:
        return [_cosine_similarity(query, c) for c in candidates]


def _embedding_inputs(session, input_ids, attention_mask) -> dict[str, Any]:
    """Match the loaded ONNX input contract for single-sequence embeddings."""
    import numpy as np

    values = {"input_ids": input_ids, "attention_mask": attention_mask}
    inspect_inputs = getattr(session, "get_inputs", None)
    if not callable(inspect_inputs):
        return values
    names = {item.name for item in inspect_inputs()}
    if "input_ids" not in names or names - {"input_ids", "attention_mask", "token_type_ids"}:
        raise ValueError("unsupported semantic embedding input contract")
    if "token_type_ids" in names:
        values["token_type_ids"] = np.zeros_like(input_ids)
    return {name: values[name] for name in names}


def _checked_embeddings(outputs, batch_size: int, sequence_length: int, attention_mask) -> list[list[float] | None]:
    """Validate token states and apply MiniLM's attention-mask mean pooling."""
    import numpy as np

    states = np.asarray(outputs[0])
    if (states.ndim != 3 or states.shape[:2] != (batch_size, sequence_length)
            or states.shape[2] == 0 or states.dtype.kind not in "fiu"):
        raise ValueError("invalid semantic embedding output shape or dtype")
    mask = np.asarray(attention_mask, dtype=bool)
    if mask.shape != (batch_size, sequence_length):
        raise ValueError("invalid semantic attention mask shape")
    valid_rows = (np.isfinite(states).all(axis=2) | ~mask).all(axis=1) & mask.any(axis=1)
    pooled = np.sum(np.where(mask[:, :, None], states, 0), axis=1, dtype=np.float64)
    pooled /= np.maximum(mask.sum(axis=1), 1)[:, None]
    # Cosine similarity normalizes the pooled sentence vectors when comparing.
    return [row.tolist() if valid and np.isfinite(row).all() else None
            for row, valid in zip(pooled, valid_rows, strict=True)]


def _embed_text(
    text: str,
    session,
    tokenizer,
    cache: OrderedDict[str, list[float]],
) -> list[float] | None:
    """Generate an embedding for text using the ONNX model.

    Returns None if the model fails or text is empty.
    Uses LRU cache keyed by content hash.
    """
    if not text or not text.strip():
        return None

    cache_key = hashlib.sha256(text.encode()).hexdigest()
    cached = cache.get(cache_key)
    if cached is not None:
        cache.move_to_end(cache_key)
        return cached

    try:
        encoded = tokenizer.encode(text, add_special_tokens=True)
        if encoded.get("truncated", False) or encoded.get("unknown_tokens", 0):
            return None
        import numpy as np

        input_ids = np.array([encoded["input_ids"]], dtype=np.int64)
        attention_mask = np.array([encoded["attention_mask"]], dtype=np.int64)

        outputs = session.run(
            None,
            _embedding_inputs(session, input_ids, attention_mask),
        )

        embedding = _checked_embeddings(outputs, 1, input_ids.shape[1], attention_mask)[0]
        if embedding is None:
            return None

        if len(cache) >= _EMBED_CACHE_MAX:
            cache.pop(next(iter(cache)))
        cache[cache_key] = embedding
        return embedding

    except Exception:  # noqa: BLE001
        return None


def _embed_batch(
    texts: list[str],
    session,
    tokenizer,
    cache: OrderedDict[str, list[float]],
) -> list[list[float] | None]:
    """Embed each distinct text once, in bounded batches, preserving input order.

    Exact text keys prevent hash collisions during request-local coalescing.
    Results are scattered directly, so cache eviction cannot lose an earlier
    result when a request contains more distinct texts than the LRU holds.
    """
    positions: dict[str, list[int]] = {}
    for index, text in enumerate(texts):
        positions.setdefault(text, []).append(index)
    unique = list(positions)
    results: list[list[float] | None] = [None] * len(texts)
    for start in range(0, len(unique), _EMBED_BATCH_MAX):
        batch = unique[start:start + _EMBED_BATCH_MAX]
        embeddings = _embed_batch_unique(batch, session, tokenizer, cache)
        for text, embedding in zip(batch, embeddings, strict=True):
            for index in positions[text]:
                results[index] = embedding
    return results


def _embed_batch_unique(
    texts: list[str],
    session,
    tokenizer,
    cache: OrderedDict[str, list[float]],
) -> list[list[float] | None]:
    """Generate embeddings for multiple texts in a single ONNX inference.

    Returns a list of embeddings (or None for failures). This is much
    faster than calling _embed_text per-text because ONNX inference
    has significant per-call overhead.
    """
    if not texts:
        return []

    # Check cache first — skip encoding entirely for cached texts
    uncached_indices: list[int] = []
    uncached_texts: list[str] = []
    results: list[list[float] | None] = [None] * len(texts)

    for i, text in enumerate(texts):
        if not text or not text.strip():
            results[i] = None
            continue
        cache_key = hashlib.sha256(text.encode()).hexdigest()
        cached = cache.get(cache_key)
        if cached is not None:
            cache.move_to_end(cache_key)
            results[i] = cached
        else:
            uncached_indices.append(i)
            uncached_texts.append(text)

    # Nothing to embed — return cached results
    if not uncached_texts:
        return results

    try:
        # Batch encode
        encoded_batch = [tokenizer.encode(t, add_special_tokens=True) for t in uncached_texts]

        # A prefix embedding cannot establish similarity of the whole message.
        # Leave truncated texts unchanged, while still embedding complete peers.
        complete = [(index, text, encoded) for index, text, encoded in
                    zip(uncached_indices, uncached_texts, encoded_batch, strict=True)
                    if not encoded.get("truncated", False) and not encoded.get("unknown_tokens", 0)]
        if not complete:
            return results
        uncached_indices = [item[0] for item in complete]
        uncached_texts = [item[1] for item in complete]
        encoded_batch = [item[2] for item in complete]

        # Pad to max length in batch
        max_len = max(len(e["input_ids"]) for e in encoded_batch)
        input_ids_batch = []
        attention_mask_batch = []
        for e in encoded_batch:
            ids = e["input_ids"]
            mask = e["attention_mask"]
            pad = max_len - len(ids)
            input_ids_batch.append(ids + [0] * pad)
            attention_mask_batch.append(mask + [0] * pad)

        import numpy as np

        input_ids_arr = np.array(input_ids_batch, dtype=np.int64)
        attention_mask_arr = np.array(attention_mask_batch, dtype=np.int64)

        outputs = session.run(
            None,
            _embedding_inputs(session, input_ids_arr, attention_mask_arr),
        )

        # Validate the whole shape before caching any vector. Invalid rows
        # preserve their messages without discarding valid peers in the batch.
        embeddings = _checked_embeddings(outputs, len(uncached_indices), max_len, attention_mask_arr)
        for idx_pos, orig_idx in enumerate(uncached_indices):
            embedding = embeddings[idx_pos]
            if embedding is None:
                continue
            cache_key = hashlib.sha256(uncached_texts[idx_pos].encode()).hexdigest()
            if len(cache) >= _EMBED_CACHE_MAX:
                cache.pop(next(iter(cache)))
            cache[cache_key] = embedding
            results[orig_idx] = embedding

    except Exception:  # noqa: BLE001
        # Fallback: compute individually for uncached texts
        for idx_pos, orig_idx in enumerate(uncached_indices):
            results[orig_idx] = _embed_text(uncached_texts[idx_pos], session, tokenizer, cache)

    return results


# ---------------------------------------------------------------------------
# Semantic dedup logic
# ---------------------------------------------------------------------------


class SemanticDedupResult:
    """Result from semantic deduplication."""

    def __init__(
        self,
        messages: list[dict[str, Any]],
        dedup_count: int = 0,
        tokens_saved: int = 0,
        warnings: list[str] | None = None,
    ) -> None:
        self.messages = messages
        self.dedup_count = dedup_count
        self.tokens_saved = tokens_saved
        self.warnings = warnings or []


class SemanticDedup:
    """Embedding-based semantic deduplication for cross-turn messages.

    For each message (after the first ``protect_recent`` messages from the
    end), computes a sentence-level embedding and compares it against all
    earlier messages. If the cosine similarity exceeds the threshold and
    the content is at least ``min_bytes`` long, the later message is
    replaced with a pointer.

    Works best when:
    - The model paraphrases or restates earlier content
    - Tool results repeat with minor wording changes
    - The same code/file is discussed across multiple turns
    """

    def __init__(
        self,
        model_path: str | None = None,
        config_path: str | None = None,
        vocab_path: str | None = None,
        threshold: float = _DEFAULT_THRESHOLD,
        min_bytes: int = _MIN_SEMANTIC_DEDUP_BYTES,
        protect_recent: int = 0,
    ) -> None:
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not 0 <= threshold <= 1):
            raise ValueError("threshold must be a finite number in [0, 1]")
        for name, value in (("min_bytes", min_bytes), ("protect_recent", protect_recent)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self._embedding_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._embedding_lock = RLock()
        self._load_lock = RLock()
        self._threshold = threshold
        self._min_bytes = min_bytes
        self._protect_recent = protect_recent

        # Lazy model loading
        self._model_path = model_path or _DEFAULT_EMBED_MODEL_PATH
        self._config_path = config_path or _DEFAULT_EMBED_CONFIG_PATH
        self._vocab_path = vocab_path or _DEFAULT_EMBED_VOCAB_PATH
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._loaded = False
        self._load_error: str | None = None

    def _ensure_loaded(self) -> bool:
        """Publish a complete model/tokenizer pair once, including on failure."""
        with self._load_lock:
            if self._loaded:
                return self._load_error is None
            available = self._load_resources()
            # Readiness is published only after resources or error are final.
            self._loaded = True
            return available

    def _load_resources(self) -> bool:
        """Load resources while holding the instance initialization lock."""
        # Check onnxruntime is available
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self._load_error = "onnxruntime not installed"
            return False

        # Try loading with tokenizers library first
        session = _load_onnx_session(self._model_path)
        if session is not None:
            try:
                tokenizer = _load_tokenizer(self._vocab_path)
                if tokenizer is None:
                    raise RuntimeError("tokenizer could not be loaded")
                self._session = session
                self._tokenizer = tokenizer
                return True
            except Exception as exc:  # noqa: BLE001 - tokenizer uses custom exceptions
                logger.debug("HuggingFace tokenizer unavailable; using fallback: %s", exc)

        # An unreadable/partial vocabulary cannot support similarity decisions.
        if session is not None:
            try:
                tokenizer = _SimpleTokenizer(self._vocab_path)
            except ValueError:
                self._load_error = "Could not load semantic-dedup vocabulary"
                return False
            self._session = session
            self._tokenizer = tokenizer
            return True

        self._load_error = f"Could not load model from {self._model_path}"
        return False

    def redundant_sentences(self, sentences: list[str], protected: set[int]) -> set[int]:
        """Find near repeats of retained anchors within one bounded prose passage."""
        if len(sentences) > 256:
            return set()
        candidates: dict[int, list[int]] = {}
        index = _LexicalIndex()
        for i, sentence in enumerate(sentences):
            words = _sentence_terms(sentence)
            if not words or i in protected:
                continue
            # A shared vocabulary screens out unrelated passages before inference.
            matches = [
                j for j in index.candidates(words, 0.7)
                if sentences[j].split()[:2] == sentence.split()[:2]
            ]
            if matches:
                candidates[i] = matches
            index.add(i, words)
        if not candidates or not self._ensure_loaded():
            return set()
        positions = sorted(set(candidates).union(*candidates.values()))
        with self._embedding_lock:
            vectors = _embed_batch(
                [sentences[i] for i in positions], self._session, self._tokenizer, self._embedding_cache
            )
        embeddings = dict(zip(positions, vectors, strict=True))
        omitted: set[int] = set()
        for i, matches in candidates.items():
            vector = embeddings[i]
            if vector is None:
                continue
            for anchor in matches:
                prior = embeddings[anchor]
                if anchor in omitted or prior is None:
                    continue
                if _cosine_similarity(vector, prior) >= max(0.96, self._threshold):
                    omitted.add(i)
                    break
        return omitted

    def dedup(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "gpt-4o",
    ) -> SemanticDedupResult:
        """Deduplicate semantically similar messages.

        Scans messages from oldest to newest (skipping recent ones). For
        each message, compares its embedding against all earlier messages.
        If similarity exceeds the threshold, the later message is replaced
        with a pointer.

        Optimizations:
        - Jaccard word-set pre-filter: skip low-overlap similarity comparisons.
        - Batch ONNX inference: coalesce exact text and bound each batch.
        - Vectorized cosine similarity via numpy.

        Returns a SemanticDedupResult with the modified messages and stats.
        """
        if len(messages) < 2:
            return SemanticDedupResult(messages=messages, dedup_count=0, tokens_saved=0)

        # Count tokens before
        from ..analysis.tokenizer import count_tokens, count_tokens_messages
        from ..runtime.risk_policy import RiskPolicy

        tokens_before = count_tokens_messages(messages, model)

        # Determine which messages to check (skip recent ones)
        n = len(messages)
        check_stop = max(0, n - self._protect_recent)
        protected = set(RiskPolicy().assess_mappings(messages).protected_indices)

        # Phase 1: Collect eligible messages and compute Jaccard pre-filters.
        # Word overlap is a heuristic pre-filter, not a bound on learned
        # embedding similarity. Low-overlap paraphrases may be missed.
        eligible: list[tuple[int, str, set[str]]] = []
        for i in range(check_stop):
            if i in protected:
                continue
            msg = messages[i]
            content = msg.get("content", "")
            if not isinstance(content, str) or not content.strip():
                continue
            content_bytes = len(content.encode("utf-8"))
            if content_bytes < self._min_bytes:
                continue
            words = set(content.lower().split())
            eligible.append((i, content, words))

        if len(eligible) < 2:
            return SemanticDedupResult(messages=messages)

        if not self._ensure_loaded():
            logger.debug(f"SemanticDedup skipped: {self._load_error}")
            return SemanticDedupResult(
                messages=messages,
                dedup_count=0,
                tokens_saved=0,
                warnings=[f"SemanticDedup skipped: {self._load_error}"],
            )

        # Phase 2: Embed distinct eligible texts in bounded ONNX batches.
        eligible_texts = [item[1] for item in eligible]
        evidence = {index: _semantic_evidence(text) for index, text, _ in eligible}
        # The tokenizer and loaded model define the embedding space. Sharing
        # entries across instances can silently change similarity decisions.
        # Serialize LRU reads/mutations for concurrent requests on this instance.
        with self._embedding_lock:
            embeddings = _embed_batch(
                eligible_texts, self._session, self._tokenizer, self._embedding_cache,
            )

        # Phase 3: Compare each message against known messages with
        # Jaccard pre-filter + vectorized cosine similarity.
        # known: index → (embedding, content, word_set)
        known: dict[int, tuple[list[float], str, set[str]]] = {}
        lexical_index = _LexicalIndex()

        def remember(index: int, vector: list[float], text: str, terms: set[str]) -> None:
            known[index] = (vector, text, terms)
            lexical_index.add(index, terms)

        result = list(messages)  # shallow copy of message refs
        dedup_count = 0

        for pos, (msg_idx, content, words) in enumerate(eligible):
            embedding = embeddings[pos]
            if embedding is None:
                continue

            # Jaccard pre-filter: conservatively skip low-overlap pairs.
            # Embedding similarity alone does not establish equivalence.
            best_sim = 0.0
            best_idx = -1
            for j in lexical_index.candidates(words, self._threshold):
                if evidence[msg_idx] != evidence[j]:
                    continue
                prev_embed = known[j][0]
                sim = _cosine_similarity(embedding, prev_embed)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = j

            if best_sim >= self._threshold and best_idx >= 0:
                # Replace with pointer
                pointer = (
                    f"[semantically equivalent to block {best_idx} — "
                    f"{len(content)} chars omitted, "
                    f"similarity={best_sim:.2f}]"
                )
                if count_tokens(pointer, model) >= count_tokens(content, model):
                    # Similarity does not make an unprofitable pointer useful.
                    # Keep this exact message available as a future anchor.
                    remember(msg_idx, embedding, content, words)
                    continue
                result[msg_idx] = {**messages[msg_idx], "content": pointer}
                dedup_count += 1
                logger.debug(
                    f"Semantic dedup: message {msg_idx} ≈ message {best_idx} (sim={best_sim:.2f})"
                )
            else:
                # Store this message for future comparison
                remember(msg_idx, embedding, content, words)

        tokens_after = count_tokens_messages(result, model)
        if tokens_after >= tokens_before:
            return SemanticDedupResult(messages=messages)

        return SemanticDedupResult(
            messages=result,
            dedup_count=dedup_count,
            tokens_saved=tokens_before - tokens_after,
        )

    @property
    def is_available(self) -> bool:
        """Check if the semantic dedup model is available."""
        if not self._loaded:
            return False
        return self._load_error is None
