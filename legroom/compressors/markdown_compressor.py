"""Markdown compaction with scoped repetition and opaque source preservation."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..analysis.tokenizer import count_tokens
from .code_compressor import _FENCE
from .compressor_registry import CompressOutput

_CODE_PLACEHOLDER_PREFIX = "__LEGROOM_CODE_"
_MAX_DEDUP_CHARS = 200_000
_HTML_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
_HRULE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_TABLE_ROW = re.compile(r"^\|(.+)\|$")
_TABLE_SEPARATOR = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+$")
_UNORDERED_ITEM = re.compile(r"^[-*+]\s+(.+)$")
_STRUCTURE = re.compile(r"^(?:\s*#{1,6}\s|\s*[-*+]\s|\s*\d+[.)]\s|\s*\||\s*<!--|\s*\[[^]]+\]:)")


class MarkdownCompressor:
    """Compact local repetitions while retaining distinct facts by default.

    Exact, case-sensitive matching is the default. ``near_dup_threshold < 1``
    explicitly enables legacy approximate matching, which can lose distinctions;
    affected runs are labelled similar rather than identical. Fenced/indented
    source, ordered or nested list structure, and HTML comments stay intact.
    """

    def __init__(
        self,
        min_list_items_for_dedup: int = 3,
        min_paragraphs_for_dedup: int = 3,
        near_dup_threshold: float = 1.0,
    ) -> None:
        if min_list_items_for_dedup < 1 or min_paragraphs_for_dedup < 1:
            raise ValueError("minimum repetition counts must be positive")
        if not 0 < near_dup_threshold <= 1:
            raise ValueError("near_dup_threshold must be in (0, 1]")
        self.min_list_items_for_dedup = min_list_items_for_dedup
        self.min_paragraphs_for_dedup = min_paragraphs_for_dedup
        self.near_dup_threshold = near_dup_threshold

    def compress(
        self, content: str, source_hint: str = "markdown", model: str = "gpt-4o",
    ) -> CompressOutput:
        before = count_tokens(content, model)
        protected: dict[str, str] = {}
        for attempt in range(16):
            prefix = _CODE_PLACEHOLDER_PREFIX if attempt == 0 else f"{_CODE_PLACEHOLDER_PREFIX}{attempt}_"
            if prefix not in content:
                break
        else:
            return CompressOutput(content, before, before, "markdown_compressor")

        def protect(block: str) -> str:
            marker = f"{prefix}{len(protected)}__"
            protected[marker] = block
            # Keep a physical line boundary during prose processing. Restoration
            # consumes this separator so every protected byte remains exact.
            return marker + ("\n" if block.endswith("\n") else "")

        parts: list[str] = []
        cursor = 0
        for fence in _FENCE.finditer(content):
            parts.extend((content[cursor:fence.start()], protect(fence.group(0))))
            cursor = fence.end()
        parts.append(content[cursor:])
        working = "".join(parts)
        working = _HTML_COMMENT.sub(lambda match: protect(match.group()), working)

        # Conservatively shield indented source and list continuations as whole
        # runs, including their blank lines. Interpreting them as prose is unsafe.
        lines = working.splitlines(keepends=True)
        parts = []
        index = 0
        while index < len(lines):
            if lines[index].startswith(("    ", "\t")):
                end = index + 1
                while end < len(lines) and (
                    lines[end].startswith(("    ", "\t")) or not lines[end].strip()
                ):
                    end += 1
                parts.append(protect("".join(lines[index:end])))
                index = end
            else:
                parts.append(lines[index])
                index += 1
        working = "".join(parts)
        if "```" in working or "~~~" in working:
            return CompressOutput(content, before, before, "markdown_compressor")
        if len(content) <= _MAX_DEDUP_CHARS:
            working = self._deduplicate_paragraphs(working, model)
            working = self._deduplicate_list_items(working, model)
            working = self._deduplicate_table_rows(working, model)
        compressed = self._normalize_whitespace(working)
        for marker, block in reversed(tuple(protected.items())):
            if block.endswith("\n"):
                def restore(_: re.Match[str], value: str = block) -> str:
                    return value

                compressed = re.sub(re.escape(marker) + r"(?:\r?\n)?", restore, compressed)
            else:
                compressed = compressed.replace(marker, block)
        after = count_tokens(compressed, model)
        if after > before:
            compressed, after = content, before
        return CompressOutput(compressed, before, after, "markdown_compressor")

    def _similarity(self, first: str, second: str) -> float:
        if _CODE_PLACEHOLDER_PREFIX in first or _CODE_PLACEHOLDER_PREFIX in second:
            return 0.0
        if first == second:
            return 1.0
        if self.near_dup_threshold == 1.0 or min(len(first), len(second)) < 5:
            return 0.0
        first, second = first.strip(), second.strip()
        return SequenceMatcher(None, first, second).ratio()

    def _matches(self, first: str, second: str) -> bool:
        return self._similarity(first, second) >= self.near_dup_threshold

    @staticmethod
    def _prefer(candidate: str, original: str, model: str) -> str:
        return candidate if count_tokens(candidate, model) < count_tokens(original, model) else original

    def _deduplicate_paragraphs(self, content: str, model: str = "gpt-4o") -> str:
        paragraphs = re.split(r"(?:\r?\n){2,}", content)
        result: list[str] = []
        index = 0

        def is_structural(paragraph: str) -> bool:
            return _CODE_PLACEHOLDER_PREFIX in paragraph or any(
                _STRUCTURE.match(line) or _HRULE.match(line) for line in paragraph.splitlines()
            )

        while index < len(paragraphs):
            paragraph = paragraphs[index]
            structural = is_structural(paragraph)
            end = index + 1
            if not structural and paragraph.strip():
                while end < len(paragraphs) and not is_structural(paragraphs[end]) and self._matches(paragraph, paragraphs[end]):
                    end += 1
            run = paragraphs[index:end]
            original = "\n\n".join(run)
            if len(run) >= self.min_paragraphs_for_dedup:
                label = "duplicate" if all(value == paragraph for value in run) else "similar"
                candidate = f"{paragraph}\n\n[{len(run) - 1} {label} paragraphs omitted]"
                result.append(self._prefer(candidate, original, model))
            else:
                result.append(original)
            index = end
        return "\n\n".join(result)

    def _deduplicate_list_items(self, content: str, model: str = "gpt-4o") -> str:
        lines = content.split("\n")
        result: list[str] = []
        index = 0
        while index < len(lines):
            line = lines[index]
            item = _UNORDERED_ITEM.match(line)
            end = index + 1
            # Only root, single-line unordered items. Ordered steps, checkboxes,
            # nested items, and attachments are not interchangeable records.
            if item and not item.group(1).startswith(("[ ]", "[x]", "[X]")):
                while end < len(lines) and lines[end][:2] == line[:2] and self._matches(line, lines[end]):
                    end += 1
            attached = end < len(lines) and bool(lines[end].strip()) and lines[end][:1].isspace()
            original = "\n".join(lines[index:end])
            if end - index >= self.min_list_items_for_dedup and not attached:
                label = "duplicate" if all(value == line for value in lines[index:end]) else "similar"
                candidate = f"{line}\n  ... ({end - index - 1} {label} list items)"
                result.append(self._prefer(candidate, original, model))
            else:
                result.append(original)
            index = end
        return "\n".join(result)

    def _deduplicate_table_rows(self, content: str, model: str = "gpt-4o") -> str:
        lines = content.split("\n")
        result: list[str] = []
        index = 0
        while index < len(lines):
            if not _TABLE_ROW.match(lines[index].strip()):
                result.append(lines[index])
                index += 1
                continue
            end = index + 1
            while end < len(lines) and _TABLE_ROW.match(lines[end].strip()):
                end += 1
            block = lines[index:end]
            separator = next((i for i, line in enumerate(block) if _TABLE_SEPARATOR.match(line.strip())), None)
            rows = block[separator + 1:] if separator is not None else []
            original = "\n".join(block)
            # Collapsing mixed rows loses per-row multiplicity and associations.
            # With a single distinct row the omitted count is unambiguous.
            if separator is not None and len(rows) >= 3 and all(self._matches(rows[0], row) for row in rows[1:]):
                label = "duplicate" if all(row == rows[0] for row in rows) else "similar"
                candidate = "\n".join([*block[:separator + 1], rows[0], f"... ({len(rows) - 1} {label} rows)"])
                result.append(self._prefer(candidate, original, model))
            else:
                result.append(original)
            index = end
        return "\n".join(result)

    @staticmethod
    def _normalize_whitespace(content: str) -> str:
        content = re.sub(r"\n{3,}", "\n\n", content)
        # Two trailing spaces encode a Markdown hard line break.
        content = re.sub(r"[ \t]+(?=\r?$)", lambda match: "  " if match.group().endswith("  ") else "", content, flags=re.MULTILINE)
        return content.strip()
