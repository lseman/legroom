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
        config = self._config
        if config is None or count_tokens(content, config.model) > _MAX_SUMMARY_INPUT_TOKENS:
            return self._result(content, model, mode, None, fallback, attempted=False)
        output = self._request(config, content, mode)
        return self._result(content, model, mode, output, fallback)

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
        config = self._config
        if config is None or count_tokens(content, config.model) > _MAX_SUMMARY_INPUT_TOKENS:
            return self._result(content, model, mode, None, attempted=False)
        output = await self._request_async(config, content, mode)
        return self._result(content, model, mode, output)

    def _result(
        self, content: str, model: str, mode: str, output: str | None,
        fallback: Any = None, *, attempted: bool = True,
    ) -> LLMSummaryResult:
        original_tokens = count_tokens(content, model)
        metadata: dict[str, Any] = {}
        if output is not None:
            tokens = count_tokens(output, model)
            if mode == "extract_values" or tokens < original_tokens:
                return LLMSummaryResult(output, original_tokens, tokens, summary_prompt_used=True)
            metadata["fallback_reason"] = "no_token_savings"
        elif attempted:
            metadata["fallback_reason"] = "generation_failed"
        elif self._config is not None:
            metadata = {"fallback_reason": "input_token_limit", "input_token_limit": _MAX_SUMMARY_INPUT_TOKENS}

        text = self._fallback_text(content, model, fallback)
        return LLMSummaryResult(
            text, original_tokens, original_tokens if text is content else count_tokens(text, model),
            summary_prompt_used=attempted, fallback_used=True, metadata=metadata,
        )

    @staticmethod
    def _request(config: _LLMConfig, text: str, mode: str) -> str | None:
        try:
            response = httpx.post(
                _completion_url(config.api_base), timeout=config.timeout,
                **_request_options(config, text, mode),
            )
            return _completion_text(response, mode)
        except (json.JSONDecodeError, UnicodeError, httpx.HTTPError):
            logger.debug("LLM request failed, falling back")
            return None

    @staticmethod
    async def _request_async(config: _LLMConfig, text: str, mode: str) -> str | None:
        try:
            async with httpx.AsyncClient(timeout=config.timeout) as client:
                response = await client.post(
                    _completion_url(config.api_base), **_request_options(config, text, mode)
                )
                return _completion_text(response, mode)
        except (json.JSONDecodeError, UnicodeError, httpx.HTTPError):
            logger.debug("Async LLM request failed, falling back")
            return None


def _request_options(config: _LLMConfig, text: str, mode: str) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": config.model}
    if mode == "extract_values":
        payload.update(
            messages=[{"role": "user", "content": _VALUE_EXTRACTION_PROMPT.format(text=text)}],
            temperature=0.0, response_format={"type": "json_object"},
        )
    else:
        payload.update(
            messages=[
                {"role": "system", "content": (
                    "You are a text compression assistant. "
                    "Produce a faithful, dramatically more concise summary of the input text. "
                    "Preserve ALL facts, values, and technical content."
                )},
                {"role": "user", "content": _SUMMARY_PROMPT.format(text=text)},
            ],
            temperature=0.1, max_tokens=16_000,
        )
    return {
        "json": payload,
        "headers": {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
    }


def _completion_text(response: httpx.Response, mode: str) -> str | None:
    response.raise_for_status()
    text = _response_text(response.json())
    if text is None or mode != "extract_values":
        return text
    values = json.loads(text)
    return json.dumps(values, indent=2, ensure_ascii=False) if isinstance(values, dict) else None
