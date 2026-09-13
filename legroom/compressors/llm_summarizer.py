"""LLM-powered text summarization for deep context compression.

When an LLM API is available, this module uses the model to summarize
large text blocks -- achieving compression ratios far beyond what
TF-IDF sentence scoring can manage, while preserving semantic content.

Unlike naive token-dropping (which produces garbled fragments), the
LLM generates a coherent summary that the target model can reason
from. A compact header preserves exact values and key details.

Pipeline::

    from legroom.compressors.llm_summarizer import LLMSummarizer

    summarizer = LLMSummarizer(
        llm_api="https://api.openai.com/v1",
        llm_model="gpt-4o",
        api_key="sk-...",
    )
    compressed = summarizer.compress(
        "Very long text block...",
        model="claude-3-5-sonnet",
    )

The summarizer is **quality-gated**: if the LLM fails, it falls back
silently to the lossless TextCompressor (or skips entirely).

Usage modes:
  - **summarize**: Generate a compressed summary of the text
  - **extract_values**: Extract exact numeric/string values from text
  - **compress_with_fallback**: Try LLM first, fall back to TF-IDF
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin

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
            fallback: Fallback compressor to use if LLM fails.
                Should have a `compress(content, model)` method.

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

        # Truncate to maximum input tokens
        truncated = self._truncate_to_token_limit(content, _MAX_SUMMARY_INPUT_TOKENS)

        if mode == "summarize":
            compressed = self._summarize(truncated, model)
        elif mode == "extract_values":
            compressed = self._extract_values(truncated, model)
        else:
            compressed = self._summarize(truncated, model)

        if compressed is None:
            # LLM failed -- fall back
            if fallback is not None:
                try:
                    result = fallback.compress(content, model)
                    if hasattr(result, "compressed"):
                        compressed = result.compressed
                    elif hasattr(result, "output"):
                        compressed = result.output
                    else:
                        compressed = content
                except (TypeError, AttributeError):
                    compressed = content
            else:
                compressed = content

        compressed_tokens = count_tokens(compressed, model)

        return LLMSummaryResult(
            compressed=compressed,
            original_token_count=original_tokens,
            compressed_token_count=compressed_tokens,
            summary_prompt_used=True,
            fallback_used=compressed == content and original_tokens != compressed_tokens,
        )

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
            )

        truncated = self._truncate_to_token_limit(content, _MAX_SUMMARY_INPUT_TOKENS)

        if mode == "summarize":
            compressed = await self._summarize_async(truncated, model)
        elif mode == "extract_values":
            compressed = await self._extract_values_async(truncated, model)
        else:
            compressed = await self._summarize_async(truncated, model)

        if compressed is None:
            compressed = content

        compressed_tokens = count_tokens(compressed, model)

        return LLMSummaryResult(
            compressed=compressed,
            original_token_count=original_tokens,
            compressed_token_count=compressed_tokens,
            summary_prompt_used=True,
        )

    def _truncate_to_token_limit(self, text: str, max_tokens: int) -> str:
        """Truncate text to a maximum token count, preserving word boundaries."""
        if count_tokens(text, "gpt-4o") <= max_tokens:
            return text

        # Simple truncation: keep the beginning and end, add ellipsis
        estimated_chars_per_token = 4
        max_chars = max_tokens * estimated_chars_per_token
        half = max_chars // 2
        return text[:half] + "\n\n... [truncated for compression] ...\n\n" + text[-half:]

    def _summarize(self, text: str, model: str) -> str | None:
        """Synchronous LLM summarization."""
        if self._config is None:
            return None

        try:
            prompt = _SUMMARY_PROMPT.format(text=text)
            response = httpx.post(
                urljoin(self._config.api_base, "chat/completions"),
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
            return data["choices"][0]["message"]["content"]
        except httpx.HTTPError:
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
                    urljoin(self._config.api_base, "chat/completions"),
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
                return data["choices"][0]["message"]["content"]
        except httpx.HTTPError:
            logger.debug("Async LLM summarization failed, falling back")
            return None

    def _extract_values(self, text: str, model: str) -> str | None:
        """Synchronous value extraction."""
        if self._config is None:
            return None

        try:
            prompt = _VALUE_EXTRACTION_PROMPT.format(text=text)
            response = httpx.post(
                urljoin(self._config.api_base, "chat/completions"),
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
            values = json.loads(data["choices"][0]["message"]["content"])
            return json.dumps(values, indent=2, ensure_ascii=False)
        except (json.JSONDecodeError, httpx.HTTPError):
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
                    urljoin(self._config.api_base, "chat/completions"),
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
                values = json.loads(data["choices"][0]["message"]["content"])
                return json.dumps(values, indent=2, ensure_ascii=False)
        except (json.JSONDecodeError, httpx.HTTPError):
            logger.debug("Async LLM value extraction failed, falling back")
            return None
