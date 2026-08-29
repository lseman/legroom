"""YAML compressor — content-aware compression for YAML documents.

Strategies:
1. **Comment removal** — strips YAML comments (not meaningful to LLMs).
2. **Key ordering normalization** — sorts mapping keys alphabetically.
3. **Whitespace normalization** — collapses excessive indentation and spacing.
4. **Duplicate block dedup** — removes near-identical YAML blocks.
5. **Scalar compression** — shortens long string values, normalizes booleans/numbers.
"""

from __future__ import annotations

import re

import yaml

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

_COMMENT = re.compile(r"\s*#.+$")
_MULTILINE_STRING = re.compile(r"[|\>]\\n", re.MULTILINE)
_INDENT = re.compile(r"^(\s+)", re.MULTILINE)
_KEY_VALUE = re.compile(r"^(\s*)([\w][\w\-]*)\s*:\s*(.*)$", re.MULTILINE)
_LIST_ITEM = re.compile(r"^(\s*)-\s+(.*)$", re.MULTILINE)
_TRIPLE_QUOTE = re.compile(r"['\"]{3}")


class YAMLCompressor:
    """Compresses YAML content while preserving structure and values."""

    def __init__(
        self,
        sort_keys: bool = True,
        max_string_chars: int = 60,
        min_blocks_for_dedup: int = 3,
    ) -> None:
        self.sort_keys = sort_keys
        self.max_string_chars = max_string_chars
        self.min_blocks_for_dedup = min_blocks_for_dedup

    def compress(
        self, content: str, source_hint: str = "yaml", model: str = "gpt-4o"
    ) -> CompressOutput:
        """Compress YAML content."""
        stripped = content.strip()
        if not stripped:
            return CompressOutput(
                compressed="",
                original_token_count=0,
                compressed_token_count=0,
                strategy="yaml_compressor",
            )

        tokens_before = count_tokens(content, model)

        # Step 1: Extract and protect multiline strings
        multiline_strings: dict[str, str] = {}
        counter = [0]

        def _protect_multiline(m: re.Match) -> str:
            key = f"__YAML_MULTI_{counter[0]}__"
            multiline_strings[key] = m.group(0)
            counter[0] += 1
            return key

        # Protect | and > multiline blocks
        multiline_pattern = re.compile(
            r"([|\>][\-\+])?\s*\n(?:[ \t]+[^\n]+\n?)+", re.MULTILINE
        )
        stripped = multiline_pattern.sub(_protect_multiline, stripped)

        # Step 2: Remove comments
        stripped = _COMMENT.sub("", stripped)

        # Step 3: Normalize whitespace
        stripped = self._normalize_whitespace(stripped)

        # Step 4: Sort keys (simple pass — doesn't handle nested structures
        # perfectly but handles flat and shallow nesting well)
        if self.sort_keys:
            stripped = self._sort_keys(stripped)

        # Step 5: Compress long scalar values
        stripped = self._compress_scalars(stripped)

        # Step 6: Deduplicate near-identical blocks
        stripped = self._deduplicate_blocks(stripped)

        # Step 7: Restore multiline strings
        for key, original in multiline_strings.items():
            stripped = stripped.replace(key, original)

        compressed = stripped.strip()
        tokens_after = count_tokens(compressed, model)

        return CompressOutput(
            compressed=compressed,
            original_token_count=tokens_before,
            compressed_token_count=tokens_after,
            strategy="yaml_compressor",
        )

    # ------------------------------------------------------------------
    # Whitespace normalization
    # ------------------------------------------------------------------

    def _normalize_whitespace(self, content: str) -> str:
        """Normalize YAML whitespace."""
        lines = content.split("\n")
        result: list[str] = []

        for line in lines:
            stripped = line.rstrip()
            if not stripped:
                # Collapse blank lines
                if result and result[-1].strip():
                    result.append("")
                continue

            # Normalize indentation to 2 spaces
            indent_match = re.match(r"^(\s*)", stripped)
            if indent_match:
                indent_len = len(indent_match.group(1))
                # Round to nearest multiple of 2
                indent_len = max(0, round(indent_len / 2) * 2)
                stripped = " " * indent_len + stripped.lstrip()

            result.append(stripped)

        return re.sub(r"\n{3,}", "\n\n", "\n".join(result)).strip()

    # ------------------------------------------------------------------
    # Key sorting
    # ------------------------------------------------------------------

    def _sort_keys(self, content: str) -> str:
        """Sort YAML mapping keys at each level.

        Delegates to PyYAML (a hard dependency) instead of hand-rolled
        line shuffling: the line-based version looped forever on
        top-level (indent 0) keys and could reorder nested blocks
        incorrectly. Content that is not valid YAML is returned
        unchanged.
        """
        try:
            docs = list(yaml.safe_load_all(content))
        except yaml.YAMLError:
            return content
        if not docs:
            return content
        parts: list[str] = []
        for doc in docs:
            if doc is None:
                continue
            parts.append(
                yaml.safe_dump(
                    doc,
                    sort_keys=True,
                    default_flow_style=False,
                    width=10_000,
                ).strip()
            )
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Scalar compression
    # ------------------------------------------------------------------

    def _compress_scalars(self, content: str) -> str:
        """Shorten long string values in YAML."""
        # Match "key: long value" patterns
        def _compress_value(m: re.Match) -> str:
            prefix = m.group(1)
            key = m.group(2)
            value = m.group(3).strip()

            # Skip if it's a number, bool, null, or already short
            if value.lower() in ("true", "false", "null", "none", "yes", "no"):
                return m.group(0)
            if not value or value.startswith(("\"", "'", "{", "[", "|", ">", "*")):
                return m.group(0)
            if len(value) <= self.max_string_chars:
                return m.group(0)

            # Truncate long values
            truncated = value[: self.max_string_chars // 2] + "..." + value[-20:]
            return f"{prefix}{key}: {truncated}"

        return _KEY_VALUE.sub(_compress_value, content)

    # ------------------------------------------------------------------
    # Block deduplication
    # ------------------------------------------------------------------

    def _deduplicate_blocks(self, content: str) -> str:
        """Remove near-identical YAML blocks (mappings at the same level)."""
        lines = content.split("\n")
        if len(lines) < self.min_blocks_for_dedup:
            return content

        # Find block starts (lines that are key: value at the same indent level)
        blocks: list[dict] = []
        current_indent = -1
        current_lines: list[str] = []
        current_key = ""

        for line in lines:
            if not line.strip():
                if current_lines:
                    current_lines.append(line)
                continue

            indent_match = re.match(r"^(\s*)", line)
            if not indent_match:
                continue

            indent = len(indent_match.group(1))
            kv_match = re.match(r"^(\s*)([\w\-]+)\s*:\s*(.*)$", line)

            if kv_match and indent == current_indent:
                # Save previous block
                if current_lines:
                    blocks.append({
                        "indent": current_indent,
                        "key": current_key,
                        "content": "\n".join(current_lines),
                    })

                current_key = kv_match.group(2)
                current_indent = indent
                current_lines = [line]
            elif kv_match and indent > current_indent:
                # Nested content — add to current block
                current_lines.append(line)
            elif indent <= current_indent and current_lines:
                # New top-level line
                blocks.append({
                    "indent": current_indent,
                    "key": current_key,
                    "content": "\n".join(current_lines),
                })

                if kv_match:
                    current_key = kv_match.group(2)
                    current_indent = indent
                    current_lines = [line]
                else:
                    current_lines = []
            else:
                current_lines.append(line)

        if current_lines:
            blocks.append({
                "indent": current_indent,
                "key": current_key,
                "content": "\n".join(current_lines),
            })

        # Deduplicate blocks with the same key
        if len(blocks) < self.min_blocks_for_dedup:
            return content

        seen: dict[str, str] = {}
        result_lines = []
        total_omitted = 0

        for block in blocks:
            key = block["key"]
            content_hash = block["content"].lower().strip()

            if key in seen and self._similarity(seen[key], content_hash) >= 0.85:
                total_omitted += 1
                continue

            seen[key] = content_hash
            result_lines.append(block["content"])

        if total_omitted > 0:
            result_lines.insert(0, f"[~{total_omitted} duplicate YAML blocks removed]")

        return "\n\n".join(result_lines)

    # ------------------------------------------------------------------
    # Similarity helper
    # ------------------------------------------------------------------

    def _similarity(self, a: str, b: str) -> float:
        """Compute string similarity (0.0 = different, 1.0 = identical)."""
        if a == b:
            return 1.0
        if len(a) < 10 or len(b) < 10:
            return 0.0
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a, b).ratio()
