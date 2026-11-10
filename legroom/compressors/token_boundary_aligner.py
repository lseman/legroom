"""Token boundary verification with exact source-text preservation.

Uses the selected tiktoken encoding as a local representation. This is not
verification against a llama.cpp model's native tokenizer or an upstream KV
cache. Canonical tokenization is checked for an exact text round trip without
rewriting the input.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import tiktoken


@dataclass(frozen=True)
class TokenBoundaryAlignResult:
    """Result of token boundary alignment.

    Attributes:
        text: Aligned text with token boundary corrections.
        original_tokens: Token sequence before alignment.
        aligned_tokens: Token sequence after alignment.
        boundary_shifts: Number of token boundaries that were corrected.
        verified: Whether alignment was verified to produce correct tokens.
    """

    text: str
    """Aligned text with token boundary corrections."""

    original_tokens: list[int] = field(default_factory=list)
    """Token sequence before alignment."""

    aligned_tokens: list[int] = field(default_factory=list)
    """Token sequence after alignment."""

    boundary_shifts: int = 0
    """Number of token boundaries that were corrected."""

    verified: bool = True
    """Whether alignment was verified to produce correct tokens."""

class TokenBoundaryAligner:
    """Expose canonical token boundaries without rewriting source text."""

    def __init__(self) -> None:
        self._encodings: dict[str, tiktoken.Encoding] = {}

    def get_encoding(self, model: str = "gpt-4o") -> tiktoken.Encoding:
        """Get or create the tiktoken encoding for a model."""
        if model not in self._encodings:
            try:
                self._encodings[model] = tiktoken.encoding_for_model(model)
            except KeyError:
                self._encodings[model] = tiktoken.get_encoding("cl100k_base")
        return self._encodings[model]

    def align(
        self,
        text: str,
        *,
        model: str = "gpt-4o",
        backend: str = "openai",
    ) -> TokenBoundaryAlignResult:
        """Align text normalization to token boundaries.

        For ``backend="llama_cpp"``, expose the local canonical token sequence
        and verify exact decoding. Other backends pass through unchanged.

        Args:
            text: The text to align.
            model: Model name for tokenizer.
            backend: Target backend — only ``"llama_cpp"`` triggers alignment.

        Returns:
            TokenBoundaryAlignResult with aligned text and verification.
        """
        if backend != "llama_cpp":
            return TokenBoundaryAlignResult(text=text)

        encoding = self.get_encoding(model)
        original_tokens = encoding.encode(text, disallowed_special=())

        return TokenBoundaryAlignResult(
            text=text,
            original_tokens=original_tokens,
            aligned_tokens=list(original_tokens),
            boundary_shifts=0,
            verified=encoding.decode(original_tokens) == text,
        )
