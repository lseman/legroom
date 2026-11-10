"""Token verification and fingerprints with exact source-text preservation.

Uses the selected tiktoken encoding as a local representation. This is not
verification against a llama.cpp model's native tokenizer or an upstream KV
cache. Canonical tokenization is checked for an exact text round trip without
rewriting the input.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

import tiktoken


@dataclass(frozen=True)
class TokenNormalizationResult:
    """Result of token-level normalization/verification."""

    text: str
    """Normalized text (may be same as input)."""

    token_count: int = 0
    """Token count after normalization."""

    verified: bool = False
    """Whether normalization was verified to produce expected tokens."""

    token_fingerprint: str = ""
    """Deterministic hash of token sequence for KV cache matching."""


class TokenNormalizer:
    """Verify local token sequences and fingerprints without rewriting source."""

    def __init__(self) -> None:
        self._encodings: dict[str, tiktoken.Encoding] = {}

    def get_encoding(self, model: str = "gpt-4o") -> tiktoken.Encoding:
        """Get or create the model's encoding without reusing another model's."""
        if model not in self._encodings:
            try:
                self._encodings[model] = tiktoken.encoding_for_model(model)
            except KeyError:
                self._encodings[model] = tiktoken.get_encoding("cl100k_base")
        return self._encodings[model]

    def verify(
        self,
        text: str,
        expected_tokens: list[int] | None = None,
        *,
        model: str = "gpt-4o",
        backend: str = "openai",
    ) -> TokenNormalizationResult:
        """Verify that text produces consistent token sequences.

        Args:
            text: The text to verify.
            expected_tokens: Optional expected token sequence for comparison.
            model: Model name for tokenizer.
            backend: Target backend — only ``"llama_cpp"`` triggers verification.

        Returns:
            TokenNormalizationResult with verification status.
        """
        if backend != "llama_cpp":
            return TokenNormalizationResult(text=text)

        encoding = self.get_encoding(model)
        tokens = encoding.encode(text, disallowed_special=())
        token_count = len(tokens)

        # Generate deterministic fingerprint
        fingerprint = self._generate_fingerprint(tokens, encoding.name)

        # Verify against expected tokens if provided
        verified = False
        if expected_tokens is not None:
            verified = tokens == expected_tokens

        return TokenNormalizationResult(
            text=text,
            token_count=token_count,
            verified=verified,
            token_fingerprint=fingerprint,
        )

    def optimize(
        self,
        text: str,
        *,
        model: str = "gpt-4o",
        backend: str = "openai",
    ) -> TokenNormalizationResult:
        """Optimize text for KV cache alignment at token level.

        Uses canonical tokenization directly and verifies an exact text round
        trip. It does not rewrite whitespace or claim upstream cache gains.

        Args:
            text: The text to optimize.
            model: Model name for tokenizer.
            backend: Target backend — only ``"llama_cpp"`` triggers optimization.

        Returns:
            TokenNormalizationResult with optimized text.
        """
        if backend != "llama_cpp":
            return TokenNormalizationResult(text=text)

        encoding = self.get_encoding(model)
        original_tokens = encoding.encode(text, disallowed_special=())

        # The encoder already returns the canonical sequence for this text.
        # Rewriting individual tokens cannot improve that sequence while also
        # preserving exact source text and canonical round-trip equality.
        return TokenNormalizationResult(
            text=text,
            token_count=len(original_tokens),
            verified=encoding.decode(original_tokens) == text,
            token_fingerprint=self._generate_fingerprint(original_tokens, encoding.name),
        )

    def _generate_fingerprint(self, tokens: list[int], encoding_name: str) -> str:
        """Fingerprint the complete local representation with bounded scratch space."""
        digest = hashlib.sha256(b"legroom-token-fingerprint-v2\0")
        name = encoding_name.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(tokens).to_bytes(8, "big"))
        for start in range(0, len(tokens), 4096):
            chunk = tokens[start:start + 4096]
            digest.update(struct.pack(f">{len(chunk)}I", *chunk))
        return digest.hexdigest()


# Module-level instance for convenience
token_normalizer = TokenNormalizer()
