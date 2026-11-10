"""Optional lossy LLM text summarization with explicit fallback reporting.

A configured endpoint can produce a text summary. Failure handling can use
precomputed fallback text, a fallback compressor, or the original source.
Neither summarization nor sentence-selection fallback proves downstream answer
quality. Query-aware routing bypasses this summarizer to retain lexical evidence.

Example::

    summarizer = LLMSummarizer(
        api_base="https://api.openai.com/v1",
        model="gpt-4o",
        api_key="...",
    )
    result = summarizer.compress(source, fallback=selected_sentences)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from ..analysis.tokenizer import count_tokens

logger = logging.getLogger(__name__)

# Maximum context length the LLM summarizer will accept
_MAX_SUMMARY_INPUT_TOKENS = 16_000

# Prompt template for LLM summarization
_SUMMARY_PROMPT = """\
Compress the following text. Preserve:
- All exact numeric values, dates, identifiers, file paths
- All key facts, requirements, constraints
- Structured data (lists, tables, JSON snippets)
- Technical terminology and precise meanings

Omit:
- Repetitive examples and redundant explanations
- Verbose transitions and filler phrases
- Redundant restatements of the same point

Output format: Use the same structure as the input (lists stay lists, \
paragraphs stay paragraphs), but be dramatically more concise.

Target compression: reduce token count by at least 50% while preserving\
 all information needed for downstream reasoning.

Input text:
{text}
"""

# Prompt for value extraction from compressed text
_VALUE_EXTRACTION_PROMPT = """\
Extract all exact values from the following text. Return a JSON object \
with keys for each value found.

Required values to extract:
- Numbers and amounts
- Dates and timestamps
- File paths and identifiers
- Names and labels
- URLs and URIs
- Boolean flags and conditions
- Technical parameters

Text:
{text}
"""

# Prompt for summarizing tool-call logs
_TOOL_LOG_SUMMARY_PROMPT = """\
Summarize the following tool-call log. Preserve:
- The sequence of tool calls and their results
- Any error messages or failures
- The final conclusion or answer

Compress the verbose tool outputs while keeping the key information \
and final result intact.

Input:
{text}
"""


def _completion_url(api_base: str) -> str:
    """Append the completion route while retaining base prefixes and query data."""
    base = urlsplit(api_base)
    path = base.path.rstrip("/") + "/chat/completions"
    return urlunsplit((base.scheme, base.netloc, path, base.query, ""))


def _response_text(document: Any) -> str | None:
    """Accept a completed text response; malformed/interrupted output falls back."""
    if not isinstance(document, dict):
        return None
    choices = document.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    choice = choices[0]
    if choice.get("finish_reason") not in (None, "stop"):
        return None
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("refusal") or message.get("tool_calls"):
        return None
    content = message.get("content")
    return content if isinstance(content, str) and content.strip() else None


@dataclass
class LLMSummaryResult:
    """Result from LLM-based summarization."""

    compressed: str
    original_token_count: int = 0
    compressed_token_count: int = 0
    strategy: str = "llm_summarize"
    summary_prompt_used: bool = False
    fallback_used: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_saved(self) -> int:
        return self.original_token_count - self.compressed_token_count

    @property
    def compression_ratio(self) -> float:
        if self.original_token_count == 0:
            return 0.0
        return self.compressed_token_count / self.original_token_count


@dataclass
class _LLMConfig:
    """Internal LLM API configuration."""

    api_base: str
    model: str
    api_key: str
    timeout: float = 30.0


class LLMSummarizer:
    """LLM-powered text summarization for deep context compression.

    When an LLM API is available, generates compressed summaries of
    large text blocks that preserve all semantic content while
    dramatically reducing token count.
    """

    def __init__(
        self,
        api_base: str | None = None,
        model: str = "gpt-4o",
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        """
        Args:
            api_base: OpenAI-compatible API base URL (e.g., \
                https://api.openai.com/v1). Required if api_key is set.
            model: Model to use for summarization.
            api_key: API key for the LLM service. If None, \
                summarization is disabled (returns input unchanged).
            timeout: Request timeout in seconds.
        """
        self._config: _LLMConfig | None = None
        if api_key is not None:
            self._config = _LLMConfig(
                api_base=api_base or "https://api.openai.com/v1",
                model=model,
                api_key=api_key,
                timeout=timeout,
            )

    def compress(
        self,
        content: str,
        model: str = "gpt-4o",
        mode: str = "summarize",
        fallback: Any = None,
    ) -> LLMSummaryResult:
        """Compress text using LLM summarization.

        Args:
            content: Text to compress.
            model: Target model (for token counting and context).
            mode: Compression mode -- "summarize", "extract_values", \
                or "compress_with_fallback".
            fallback: Precomputed fallback text or a compressor with a
                `compress(content, model=...)` method. Used when unavailable or failed.

        Returns:
            LLMSummaryResult with compressed text and metadata.
        """
        original_tokens = count_tokens(content, model)

        if self._config is None:
            fallback_text = self._fallback_text(content, model, fallback)
            return LLMSummaryResult(
                compressed=fallback_text,
                original_token_count=original_tokens,
                compressed_token_count=count_tokens(fallback_text, model),
                fallback_used=True,
            )

        if count_tokens(content, self._config.model) > _MAX_SUMMARY_INPUT_TOKENS:
            fallback_text = self._fallback_text(content, model, fallback)
            return LLMSummaryResult(
                compressed=fallback_text, original_token_count=original_tokens,
                compressed_token_count=count_tokens(fallback_text, model), fallback_used=True,
                metadata={"fallback_reason": "input_token_limit", "input_token_limit": _MAX_SUMMARY_INPUT_TOKENS},
            )

        if mode == "summarize":
            compressed = self._summarize(content, model)
        elif mode == "extract_values":
            compressed = self._extract_values(content, model)
        else:
            compressed = self._summarize(content, model)

        no_savings = compressed is not None and mode != "extract_values" and count_tokens(compressed, model) >= original_tokens
        fallback_used = compressed is None or no_savings
        reason = "no_token_savings" if no_savings else "generation_failed"
        if compressed is None or no_savings:
            compressed = self._fallback_text(content, model, fallback)

        compressed_tokens = count_tokens(compressed, model)

        return LLMSummaryResult(
            compressed=compressed,
            original_token_count=original_tokens,
            compressed_token_count=compressed_tokens,
            summary_prompt_used=True,
            fallback_used=fallback_used,
            metadata={"fallback_reason": reason} if fallback_used else {},
        )

    @staticmethod
    def _fallback_text(content: str, model: str, fallback: Any) -> str:
        candidate: Any
        try:
            if isinstance(fallback, str):
                candidate = fallback
            elif fallback is not None:
                result = fallback.compress(content, model=model)
                candidate = getattr(result, "compressed", getattr(result, "output", None))
            else:
                return content
            if isinstance(candidate, str) and candidate.strip() and count_tokens(candidate, model) <= count_tokens(content, model):
                return candidate
        except Exception:  # best-effort fallback compressor boundary
            logger.debug("Fallback compressor failed; retaining source", exc_info=True)
        return content

    async def compress_async(
        self,
        content: str,
        model: str = "gpt-4o",
        mode: str = "summarize",
    ) -> LLMSummaryResult:
        """Async version of compress.

        Args:
            content: Text to compress.
            model: Target model for token counting.
            mode: Compression mode.

        Returns:
            LLMSummaryResult with compressed text and metadata.
        """
        original_tokens = count_tokens(content, model)

        if self._config is None:
            return LLMSummaryResult(
                compressed=content,
                original_token_count=original_tokens,
                compressed_token_count=original_tokens,
                fallback_used=True,
            )

        if count_tokens(content, self._config.model) > _MAX_SUMMARY_INPUT_TOKENS:
            return LLMSummaryResult(
                compressed=content, original_token_count=original_tokens,
                compressed_token_count=original_tokens, fallback_used=True,
                metadata={"fallback_reason": "input_token_limit", "input_token_limit": _MAX_SUMMARY_INPUT_TOKENS},
            )

        if mode == "summarize":
            compressed = await self._summarize_async(content, model)
        elif mode == "extract_values":
            compressed = await self._extract_values_async(content, model)
        else:
            compressed = await self._summarize_async(content, model)

        no_savings = compressed is not None and mode != "extract_values" and count_tokens(compressed, model) >= original_tokens
        fallback_used = compressed is None or no_savings
        reason = "no_token_savings" if no_savings else "generation_failed"
        if compressed is None or no_savings:
            compressed = content

        compressed_tokens = count_tokens(compressed, model)

        return LLMSummaryResult(
            compressed=compressed,
            original_token_count=original_tokens,
            compressed_token_count=compressed_tokens,
            summary_prompt_used=True,
            fallback_used=fallback_used,
            metadata={"fallback_reason": reason} if fallback_used else {},
        )

    def _summarize(self, text: str, model: str) -> str | None:
        """Synchronous LLM summarization."""
        if self._config is None:
            return None

        try:
            prompt = _SUMMARY_PROMPT.format(text=text)
            response = httpx.post(
                _completion_url(self._config.api_base),
                json={
                    "model": self._config.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a text compression assistant. "
                                "Produce a faithful, dramatically more concise "
                                "summary of the input text. Preserve ALL "
                                "facts, values, and technical content."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 16_000,
                },
                headers={
                    "Authorization": f"Bearer {self._config.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self._config.timeout,
            )
            response.raise_for_status()
            data = response.json()
            return _response_text(data)
        except (json.JSONDecodeError, UnicodeError, httpx.HTTPError):
            logger.debug("LLM summarization failed, falling back")
            return None

    async def _summarize_async(self, text: str, model: str) -> str | None:
        """Asynchronous LLM summarization."""
        if self._config is None:
            return None

        try:
            async with httpx.AsyncClient(timeout=self._config.timeout) as client:
                prompt = _SUMMARY_PROMPT.format(text=text)
                response = await client.post(
                    _completion_url(self._config.api_base),
                    json={
                        "model": self._config.model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a text compression assistant. "
                                    "Produce a faithful, dramatically more concise "
                                    "summary of the input text. Preserve ALL "
                                    "facts, values, and technical content."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.1,
                        "max_tokens": 16_000,
                    },
                    headers={
                        "Authorization": f"Bearer {self._config.api_key}",
                        "Content-Type": "application/json",
                    },
                )
                response.raise_for_status()
                data = response.json()
                return _response_text(data)
        except (json.JSONDecodeError, UnicodeError, httpx.HTTPError):
            logger.debug("Async LLM summarization failed, falling back")
            return None

    def _extract_values(self, text: str, model: str) -> str | None:
        """Synchronous value extraction."""
        if self._config is None:
            return None

        try:
            prompt = _VALUE_EXTRACTION_PROMPT.format(text=text)
            response = httpx.post(
                _completion_url(self._config.api_base),
                json={
                    "model": self._config.model,
                    "messages": [
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                },
                headers={
                    "Authorization": f"Bearer {self._config.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self._config.timeout,
            )
            response.raise_for_status()
            data = response.json()
            response_text = _response_text(data)
            if response_text is None:
                return None
            values = json.loads(response_text)
            return json.dumps(values, indent=2, ensure_ascii=False) if isinstance(values, dict) else None
        except (json.JSONDecodeError, UnicodeError, httpx.HTTPError):
            logger.debug("LLM value extraction failed, falling back")
            return None

    async def _extract_values_async(self, text: str, model: str) -> str | None:
        """Asynchronous value extraction."""
        if self._config is None:
            return None

        try:
            async with httpx.AsyncClient(timeout=self._config.timeout) as client:
                prompt = _VALUE_EXTRACTION_PROMPT.format(text=text)
                response = await client.post(
                    _completion_url(self._config.api_base),
                    json={
                        "model": self._config.model,
                        "messages": [
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.0,
                        "response_format": {"type": "json_object"},
                    },
                    headers={
                        "Authorization": f"Bearer {self._config.api_key}",
                        "Content-Type": "application/json",
                    },
                )
                response.raise_for_status()
                data = response.json()
                response_text = _response_text(data)
                if response_text is None:
                    return None
                values = json.loads(response_text)
                return json.dumps(values, indent=2, ensure_ascii=False) if isinstance(values, dict) else None
        except (json.JSONDecodeError, UnicodeError, httpx.HTTPError):
            logger.debug("Async LLM value extraction failed, falling back")
            return None
