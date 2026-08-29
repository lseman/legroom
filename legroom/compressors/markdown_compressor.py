"""Markdown compressor — content-aware compression for Markdown documents.

Strategies:
1. **Heading tree compression** — flatten repeated heading hierarchies.
2. **List deduplication** — collapse identical or near-identical list items.
3. **Table compression** — deduplicate rows, summarize columns.
4. **Code block preservation** — leave fenced code blocks untouched.
5. **Paragraph deduplication** — remove duplicate or near-duplicate paragraphs.
6. **Blank-line normalization** — collapse excessive whitespace.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

_CODE_BLOCK = re.compile(r"```.*?\n.*?```", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+\.)\s+(.+)$", re.MULTILINE)
_TABLE_ROW = re.compile(r"^\|(.+)\|$", re.MULTILINE)
_HRULE = re.compile(r"^(?:---+|___+|\*\*\*+)\s*$", re.MULTILINE)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# Markdown table separator row: one or more column cells of dashes
# (with optional alignment colons) wrapped in pipes. A flat character
# class like ``|[-:\s]+|`` only matches single-column separators,
# because it cannot span the interior pipes of a multi-column
# separator such as |---|---|.
_TABLE_SEPARATOR = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+$")
# Cap for the O(n^2)-ish near-duplicate passes (paragraphs, list items,
# table rows): beyond this size pairwise similarity dominates runtime
# and the lossy dedup is not worth the cost.
_MAX_DEDUP_CHARS = 200_000
# Only compare against the most recent seen texts, bounding the inner
# similarity loop so worst case stays linear in item count.
_MAX_SEEN = 128


class MarkdownCompressor:
    """Compresses Markdown content while preserving structure and code blocks."""

    def __init__(
        self,
        min_list_items_for_dedup: int = 3,
        min_paragraphs_for_dedup: int = 3,
        near_dup_threshold: float = 0.85,
    ) -> None:
        self.min_list_items_for_dedup = min_list_items_for_dedup
        self.min_paragraphs_for_dedup = min_paragraphs_for_dedup
        self.near_dup_threshold = near_dup_threshold

    def compress(
        self, content: str, source_hint: str = "markdown", model: str = "gpt-4o"
    ) -> CompressOutput:
        """Compress markdown content."""
        stripped = content.strip()
        if not stripped:
            return CompressOutput(
                compressed="",
                original_token_count=0,
                compressed_token_count=0,
                strategy="markdown_compressor",
            )

        tokens_before = count_tokens(content, model)

        # Steps 1-5: protect code blocks, strip comments, then near-duplicate
        # dedup. All size-bounded — on very large documents the pairwise
        # similarity passes are skipped (whitespace normalization below is
        # always applied).
        if len(stripped) <= _MAX_DEDUP_CHARS:
            code_blocks: list[str] = _CODE_BLOCK.findall(stripped)
            placeholder_map: dict[str, str] = {}
            for idx, block in enumerate(code_blocks):
                placeholder = f"__CODEBLOCK_{idx}__"
                placeholder_map[placeholder] = block
                stripped = stripped.replace(block, placeholder, 1)

            stripped = _HTML_COMMENT.sub("", stripped)
            stripped = self._deduplicate_paragraphs(stripped)
            stripped = self._deduplicate_list_items(stripped)
            stripped = self._deduplicate_table_rows(stripped)

            for placeholder, block in placeholder_map.items():
                stripped = stripped.replace(placeholder, block)

        # Step 6: Normalize whitespace
        stripped = self._normalize_whitespace(stripped)

        compressed = stripped.strip()
        tokens_after = count_tokens(compressed, model)

        return CompressOutput(
            compressed=compressed,
            original_token_count=tokens_before,
            compressed_token_count=tokens_after,
            strategy="markdown_compressor",
        )

    # ------------------------------------------------------------------
    # Paragraph deduplication
    # ------------------------------------------------------------------

    def _deduplicate_paragraphs(self, content: str) -> str:
        """Remove duplicate or near-duplicate paragraphs."""
        # Split into paragraphs (blank-line-separated blocks)
        raw_paragraphs = re.split(r"\n{2,}", content)
        if len(raw_paragraphs) < self.min_paragraphs_for_dedup:
            return content

        # Filter to non-placeholder paragraphs for dedup
        seen: list[tuple[str, int]] = []  # (cleaned_text, original_index)
        result: list[str] = []
        omitted = 0

        for i, para in enumerate(raw_paragraphs):
            clean = para.strip()
            if not clean:
                result.append(para)
                continue

            # Check for near-duplicate (bounded to recent seen texts)
            is_dup = False
            for seen_text, _ in seen[-_MAX_SEEN:]:
                if abs(len(seen_text) - len(clean)) > max(len(clean), 1) * 0.5:
                    continue
                similarity = self._similarity(clean, seen_text)
                if similarity >= self.near_dup_threshold:
                    is_dup = True
                    break

            if is_dup:
                omitted += 1
                continue

            seen.append((clean, i))
            result.append(para)

        if omitted > 0:
            result.insert(0, f"[~{omitted} duplicate paragraphs removed]")

        return "\n\n".join(result)

    # ------------------------------------------------------------------
    # List item deduplication
    # ------------------------------------------------------------------

    def _deduplicate_list_items(self, content: str) -> str:
        """Deduplicate near-identical items within each list group."""
        # Process each list block separately
        result = content
        list_pattern = re.compile(
            r"^((?:\s*([-*+]|\d+\.)\s+.+\n?)+)", re.MULTILINE
        )

        for match in list_pattern.finditer(content):
            block = match.group(0)
            items = list(_LIST_ITEM.finditer(block))
            if len(items) < self.min_list_items_for_dedup:
                continue

            # Extract item texts
            item_texts = [(m.group(1), m.group(3)) for m in items]
            prefix = items[0].group(1)

            seen: list[tuple[str, int]] = []
            keep_indices: set[int] = set()
            omitted = 0

            for idx, (_, text) in enumerate(item_texts):
                is_dup = False
                for seen_text, _ in seen[-_MAX_SEEN:]:
                    if abs(len(seen_text) - len(text)) > max(len(text), 1) * 0.5:
                        continue
                    if self._similarity(text, seen_text) >= self.near_dup_threshold:
                        is_dup = True
                        break
                if is_dup:
                    omitted += 1
                else:
                    seen.append((text, idx))
                    keep_indices.add(idx)

            if omitted == 0:
                continue

            # Rebuild list with kept items
            lines = []
            for idx, m in enumerate(items):
                if idx in keep_indices:
                    lines.append(m.group(0))
                else:
                    lines.append(f"{prefix} ...")

            replacement = "\n".join(lines)
            result = result.replace(block, replacement, 1)

        return result

    # ------------------------------------------------------------------
    # Table row deduplication
    # ------------------------------------------------------------------

    def _deduplicate_table_rows(self, content: str) -> str:
        """Deduplicate near-identical rows in Markdown tables."""
        # Find table blocks (consecutive table rows)
        lines = content.split("\n")
        if len(lines) < 3:
            return content

        result_lines: list[str] = []
        i = 0
        total_omitted = 0

        while i < len(lines):
            line = lines[i]
            if _TABLE_ROW.match(line.strip()):
                # Collect consecutive table rows
                table_rows = []
                separator_found = False
                j = i
                while j < len(lines):
                    stripped_j = lines[j].strip()
                    if _TABLE_ROW.match(stripped_j):
                        if separator_found:
                            table_rows.append((j, stripped_j))
                        elif _TABLE_SEPARATOR.match(stripped_j):
                            separator_found = True
                        j += 1
                    else:
                        break

                if len(table_rows) < 3:
                    # Not enough rows to deduplicate
                    for k in range(i, j):
                        result_lines.append(lines[k])
                    i = j
                    continue

                # Deduplicate rows
                seen: list[str] = []
                keep_indices: set[int] = set()
                omitted = 0

                for line_idx, row_text in table_rows:
                    is_dup = False
                    for seen_row in seen[-_MAX_SEEN:]:
                        if abs(len(seen_row) - len(row_text)) > max(len(row_text), 1) * 0.5:
                            continue
                        if self._similarity(row_text, seen_row) >= self.near_dup_threshold:
                            is_dup = True
                            break
                    if is_dup:
                        omitted += 1
                    else:
                        seen.append(row_text)
                        keep_indices.add(line_idx)

                total_omitted += omitted

                # Write header rows + separator (always keep): everything up
                # to and including the separator line. Data rows follow only
                # from the deduplicated set below, so they are not written
                # twice.
                sep_idx = next(
                    (k for k in range(i, j) if _TABLE_SEPARATOR.match(lines[k].strip())),
                    j - 1,
                )
                result_lines.extend(lines[i : sep_idx + 1])

                # Write unique data rows (original order preserved)
                row_order = [idx for idx, _ in table_rows if idx in keep_indices]
                for line_idx in row_order:
                    result_lines.append(lines[line_idx])

                if omitted > 0:
                    result_lines.append(f"... ({omitted} duplicate rows)")

                i = j
            else:
                result_lines.append(line)
                i += 1

        if total_omitted > 0:
            result_lines.insert(0, f"[~{total_omitted} duplicate table rows removed]")

        return "\n".join(result_lines)

    # ------------------------------------------------------------------
    # Whitespace normalization
    # ------------------------------------------------------------------

    def _normalize_whitespace(self, content: str) -> str:
        """Collapse excessive blank lines and trailing whitespace."""
        # Collapse 3+ newlines to 2
        content = re.sub(r"\n{3,}", "\n\n", content)
        # Strip trailing whitespace on each line
        content = re.sub(r"[ \t]+$", "", content, flags=re.MULTILINE)
        return content.strip()

    # ------------------------------------------------------------------
    # Similarity helper
    # ------------------------------------------------------------------

    def _similarity(self, a: str, b: str) -> float:
        """Compute string similarity (0.0 = different, 1.0 = identical)."""
        a_clean = a.lower().strip()
        b_clean = b.lower().strip()
        if a_clean == b_clean:
            return 1.0
        if len(a_clean) < 5 or len(b_clean) < 5:
            return 0.0
        return SequenceMatcher(None, a_clean, b_clean).ratio()
