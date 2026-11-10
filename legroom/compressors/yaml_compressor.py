"""Conservative YAML layout compaction with scanner-level validation."""

from __future__ import annotations

import yaml
from yaml.tokens import ScalarToken

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput


class YAMLCompressor:
    """Compact layout without rewriting scalar values or removing comments.

    Legacy constructor options remain accepted. Sorting, truncation, and block
    deduplication are deliberately disabled because YAML consumers can depend on
    order, repeated entries, tags, and the complete scalar text.
    """

    def __init__(
        self,
        sort_keys: bool = True,
        max_string_chars: int = 60,
        min_blocks_for_dedup: int = 3,
    ) -> None:
        self.sort_keys = sort_keys
        self.max_string_chars = max_string_chars
        self.min_blocks_for_dedup = min_blocks_for_dedup

    @staticmethod
    def _signature(tokens: list) -> list:
        return [
            (type(token), {
                key: value for key, value in vars(token).items()
                if key not in {"start_mark", "end_mark"}
            })
            for token in tokens
        ]

    def compress(
        self, content: str, source_hint: str = "yaml", model: str = "gpt-4o"
    ) -> CompressOutput:
        before = count_tokens(content, model)
        compressed = content
        try:
            tokens = list(yaml.scan(content))
            # Scalar source spans include block headers, blank lines, quoting,
            # trailing spaces, and chomping indicators. Keep those bytes intact.
            protected: set[int] = set()
            for token in tokens:
                if isinstance(token, ScalarToken):
                    protected.update(range(token.start_mark.line, token.end_mark.line + 1))
            lines = content.splitlines(keepends=True)
            indents = sorted({
                len(line) - len(line.lstrip(" "))
                for index, line in enumerate(lines)
                if index not in protected and line.strip()
            } | {0})
            compact_indent = {indent: min(indent, rank * 2) for rank, indent in enumerate(indents)}
            result: list[str] = []
            blank = False
            for index, line in enumerate(lines):
                if index in protected:
                    result.append(line)
                    blank = False
                    continue
                if not line.strip():
                    if not blank:
                        result.append("\n")
                    blank = True
                    continue
                blank = False
                indent = len(line) - len(line.lstrip(" "))
                ending = "\n" if line.endswith("\n") else ""
                result.append(" " * compact_indent[indent] + line[indent:].rstrip() + ending)
            candidate = "".join(result)
            # The scanner retains document boundaries, duplicate keys, anchor
            # names, explicit tags, scalar types/styles, and collection order.
            if (
                self._signature(tokens) == self._signature(list(yaml.scan(candidate)))
                and count_tokens(candidate, model) < before
            ):
                compressed = candidate
        except yaml.YAMLError:
            pass
        return CompressOutput(
            compressed=compressed,
            original_token_count=before,
            compressed_token_count=count_tokens(compressed, model),
            strategy="yaml_compressor",
        )
