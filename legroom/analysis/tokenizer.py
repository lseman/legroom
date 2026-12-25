"""Token counting utilities with LRU caching.

Non-OpenAI models (e.g. Claude) don't have a public local tokenizer, so
their counts here are a cl100k_base approximation, not an exact count.
That's good enough for before/after compression ratios (both sides use
the same approximation) but not for billing-accurate token counts — for
those, use the provider's own counting API (e.g. Anthropic's
``client.messages.count_tokens``).
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from functools import lru_cache
from threading import RLock
from typing import Any, Literal

import tiktoken

# Full digests keep count-cache identities independent of short hash prefixes.
_hash_func = hashlib.sha256

_MODEL_TO_ENCODING: dict[str, str] = {
    "gpt-4o": "o200k_base",
    "gpt-4o-mini": "o200k_base",
    "gpt-4": "cl100k_base",
    "gpt-3.5-turbo": "cl100k_base",
    # Approximated via cl100k_base — see module docstring.
    "claude-3-5-sonnet": "cl100k_base",
    "claude-3-opus": "cl100k_base",
    "claude-3-haiku": "cl100k_base",
    # Claude 3.5/4 family (tiktoken cl100k_base is a reasonable approximation)
    "claude-3-5-sonnet-latest": "cl100k_base",
    "claude-3-5-haiku": "cl100k_base",
    "claude-3-7-sonnet": "cl100k_base",
    "claude-3-7-sonnet-latest": "cl100k_base",
    "claude-4-0": "cl100k_base",
    "claude-4-sonnet": "cl100k_base",
    "claude-sonnet-4-0-20250514": "cl100k_base",
    "claude-opus-4-0": "cl100k_base",
    "claude-opus-4-0-20250514": "cl100k_base",
    "claude-haiku-4-0": "cl100k_base",
    # Claude 3 family
    "claude-3-opus-20240229": "cl100k_base",
    "claude-3-sonnet-20240229": "cl100k_base",
    "claude-3-haiku-20240307": "cl100k_base",
    # Google Gemini family
    "gemini-2.0-flash": "cl100k_base",
    "gemini-2.5-pro": "cl100k_base",
    "gemini-2.5-flash": "cl100k_base",
    "gemini-1.5-pro": "cl100k_base",
    "gemini-1.5-flash": "cl100k_base",
    # OpenAI o-series
    "o1": "o200k_base",
    "o1-mini": "o200k_base",
    "o3-mini": "o200k_base",
    "o4-mini": "o200k_base",
    "o1-preview": "cl100k_base",
    # OpenAI GPT-4 Turbo and variants
    "gpt-4-turbo": "cl100k_base",
    "gpt-4-turbo-preview": "cl100k_base",
    "gpt-4-0125": "cl100k_base",
    "gpt-4-1106": "cl100k_base",
    # Mistral models
    "mistral-large": "cl100k_base",
    "mistral-small": "cl100k_base",
    "codestral": "cl100k_base",
    # Meta/Llama
    "llama-3": "cl100k_base",
    "llama-3.1": "cl100k_base",
    "llama-3.3": "cl100k_base",
    "llama-4": "cl100k_base",
    # Qwen
    "qwen-2.5": "cl100k_base",
    "qwen-3": "cl100k_base",
    # Anthropic Claude 3.5/4 variants
    "claude-3-5-haiku-latest": "cl100k_base",
    "claude-3-7-sonnet-20250219": "cl100k_base",
    "claude-4-sonnet-20250514": "cl100k_base",
    # Google Gemini 3.x
    "gemini-3.0-flash": "cl100k_base",
    "gemini-3.0-pro": "cl100k_base",
    # Cohere
    "command-r": "cl100k_base",
    "command-r-plus": "cl100k_base",
    # Amazon Nova
    "nova-lite": "cl100k_base",
    "nova-pro": "cl100k_base",
}

class _TokenCache:
    """LRU cache for token counts keyed by (encoding identity, text hash).

    Uses OrderedDict for O(1) removal (vs O(n) with a list) since
    in a real conversation the cache sees many unique texts and
    eviction is frequent. Increased to 2048 for proxy mode where
    tool outputs repeat frequently.
    """

    def __init__(self, maxsize: int = 2048) -> None:
        if not isinstance(maxsize, int) or isinstance(maxsize, bool) or maxsize < 0:
            raise ValueError("cache capacity must be a nonnegative integer")
        self._cache: OrderedDict[str, int] = OrderedDict()
        self._maxsize = maxsize
        self._hits = 0
        self._misses = 0
        self._lock = RLock()

    def get(self, key: str) -> int | None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key]
            self._misses += 1
            return None

    def put(self, key: str, value: int) -> None:
        with self._lock:
            if not self._maxsize:
                return
            if key in self._cache:
                self._cache.move_to_end(key)
            elif len(self._cache) >= self._maxsize:
                self._cache.popitem(last=False)
            self._cache[key] = value

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def ratio(self) -> float:
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return self._hits / total

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


# Module-level singleton cache
token_cache = _TokenCache()


@lru_cache(maxsize=128)
def get_encoding(model: str) -> tiktoken.Encoding:
    """Resolve a model's encoding with bounded, thread-safe alias retention."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding_name = _MODEL_TO_ENCODING.get(model, "cl100k_base")
        enc = tiktoken.get_encoding(encoding_name)
    return enc


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count tokens in text with LRU caching.

    Cached by (encoding identity, SHA-256(text)) so the same text+model pair
    avoids re-encoding on repeated calls. Uses tiktoken for accurate
    counting instead of the rough ``len(text) // 4`` heuristic.
    Non-string content (e.g. Anthropic content blocks) returns 0;
    use ``count_tokens_messages`` which handles list content. Reserved-token
    spellings in source text are counted as ordinary text, not control tokens.

    Fast paths:
      - Empty/None text → 0 (no hashing overhead)
      - Short text (< 50 chars) → direct encode, no cache (overhead
        of hashing + cache ops exceeds the encode cost)
    """
    if not isinstance(text, str) or not text:
        return 0
    # Short text: hashing + cache overhead exceeds encode cost.
    if len(text) < 50:
        return len(get_encoding(model).encode(text, disallowed_special=()))
    encoding = get_encoding(model)
    key = f"{encoding.name}:{_hash_func(text.encode()).hexdigest()}"
    cached = token_cache.get(key)
    if cached is not None:
        return cached
    result = len(encoding.encode(text, disallowed_special=()))
    token_cache.put(key, result)
    return result


TokenProtocol = Literal["auto", "openai_chat", "openai_responses", "content_only"]


def _detect_protocol(messages: list[dict[str, Any]]) -> TokenProtocol:
    if any(isinstance(message.get("type"), str)
           and (message.get("type") == "message" or "role" not in message)
           for message in messages):
        return "openai_responses"
    return "openai_chat"


def count_tokens_messages(
    messages: list[dict[str, Any]],
    model: str = "gpt-4o",
    *,
    protocol: TokenProtocol = "auto",
) -> int:
    """Estimate complete request-message tokens for a provider protocol.

    The estimator counts framing, roles, structured content, tool calls, and
    tool-call identifiers. It remains an estimate because providers may apply
    private serialization and image/audio tokenization rules.
    """
    resolved_protocol = _detect_protocol(messages) if protocol == "auto" else protocol
    framing_per_message = 3 if resolved_protocol in {"openai_chat", "openai_responses"} else 0
    total = 3 if framing_per_message and messages else 0
    # Reuse short, repeated provider fields within this request only.
    role_counts: dict[str, int] = {}
    block_counts: dict[str, int] = {}
    for msg in messages:
        total += framing_per_message
        if (resolved_protocol == "openai_responses" and isinstance(msg.get("type"), str)
                and msg["type"] != "message"):
            # Native Responses items carry arguments/output/encrypted reasoning
            # outside content. Count every field once, including future items.
            total += count_tokens(json.dumps(msg, sort_keys=True, separators=(",", ":")), model)
            continue
        role = msg.get("role")
        if isinstance(role, str) and resolved_protocol != "content_only":
            if type(role) is str and len(role) < 50:
                if role not in role_counts:
                    role_counts[role] = count_tokens(role, model)
                total += role_counts[role]
            else:
                total += count_tokens(role, model)
        content = msg.get("content", "")
        if isinstance(content, str):
            total += count_tokens(content, model)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    total += count_tokens(block["text"], model)
                    if resolved_protocol == "content_only":
                        continue
                    block_type = block.get("type")
                    if (
                        type(block) is dict
                        and len(block) == 2
                        and type(block_type) is str
                        and len(block_type) < 50
                    ):
                        if block_type not in block_counts:
                            encoded = json.dumps({"type": block_type}, separators=(",", ":"))
                            block_counts[block_type] = count_tokens(encoded, model)
                        total += block_counts[block_type]
                        continue
                    remainder = {key: value for key, value in block.items() if key != "text"}
                    if remainder:
                        total += count_tokens(
                            json.dumps(remainder, sort_keys=True, separators=(",", ":")), model
                        )
                elif resolved_protocol != "content_only":
                    total += count_tokens(
                        json.dumps(block, sort_keys=True, separators=(",", ":")), model
                    )
        if resolved_protocol != "content_only":
            for key in ("name", "tool_call_id", "call_id"):
                value = msg.get(key)
                if isinstance(value, str):
                    total += count_tokens(value, model)
            for key in ("tool_calls", "function_call"):
                value = msg.get(key)
                if value is not None:
                    total += count_tokens(
                        json.dumps(value, sort_keys=True, separators=(",", ":")), model
                    )
    return total
