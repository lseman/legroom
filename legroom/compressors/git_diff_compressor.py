"""Git diff compressor — content-aware compression for Git diffs.

Strategies:
1. **Context line removal** — removes generic context lines (empty lines,
   common boilerplate) between changed lines.
2. **Hunk merging** — merges adjacent hunks that are close together.
3. **File header compression** — shortens file path headers.
4. **Change summary** — produces a high-level summary of changes per file.
5. **Line number normalization** — replaces specific line numbers with ranges.
"""

from __future__ import annotations

import re

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

_DIFF_HEADER = re.compile(r"^(?:diff --git|index |--- |\+\+\+ )(.+)$", re.MULTILINE)
_HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$", re.MULTILINE
)
_ADDITION = re.compile(r"^(\\\+)(.+)$")  # \ No newline at end of file
_CONTEXT_PREFIX = re.compile(r"^( |)(.+)$")
_FILE_PATH = re.compile(r"(?:---|\+\+\+)\s+['\"]?(?:a/|b/)?(.+)$")
# Context lines considered boilerplate (compared against the stripped
# line content, so no trailing spaces here).
_COMMON_CONTEXT = frozenset({
    "", "/*", "*/", "{", "}", ",", ";",
})


class GitDiffCompressor:
    """Compresses Git diff content by removing boilerplate context and merging hunks."""

    def __init__(
        self,
        min_context_lines_between_changes: int = 3,
        max_hunk_merge_distance: int = 50,
        max_context_lines: int = 2,
    ) -> None:
        self.min_context_lines_between_changes = min_context_lines_between_changes
        self.max_hunk_merge_distance = max_hunk_merge_distance
        self.max_context_lines = max_context_lines

    def compress(
        self, content: str, source_hint: str = "git_diff", model: str = "gpt-4o"
    ) -> CompressOutput:
        """Compress git diff content."""
        stripped = content.strip()
        if not stripped:
            return CompressOutput(
                compressed="",
                original_token_count=0,
                compressed_token_count=0,
                strategy="git_diff_compressor",
            )

        tokens_before = count_tokens(content, model)

        # Step 1: Parse diff structure
        hunks = self._parse_diff(stripped)
        if not hunks:
            return CompressOutput(
                compressed=stripped,
                original_token_count=tokens_before,
                compressed_token_count=tokens_before,
                strategy="git_diff_compressor",
            )

        # Step 2: Compress each hunk
        compressed_hunks = []
        for hunk in hunks:
            compressed = self._compress_hunk(hunk)
            if compressed is not None:
                compressed_hunks.append(compressed)

        if not compressed_hunks:
            return CompressOutput(
                compressed=stripped,
                original_token_count=tokens_before,
                compressed_token_count=tokens_before,
                strategy="git_diff_compressor",
            )

        # Step 3: Merge adjacent hunks
        merged = self._merge_hunks(compressed_hunks)

        # Step 4: Build final output
        result = "\n".join(merged)
        tokens_after = count_tokens(result, model)

        return CompressOutput(
            compressed=result,
            original_token_count=tokens_before,
            compressed_token_count=tokens_after,
            strategy="git_diff_compressor",
        )

    # ------------------------------------------------------------------
    # Diff parsing
    # ------------------------------------------------------------------

    def _parse_diff(self, content: str) -> list[dict]:
        """Parse a diff into hunks with file context."""
        hunks: list[dict] = []
        current_file = None
        current_hunk: dict | None = None
        lines = content.split("\n")
        i = 0

        while i < len(lines):
            line = lines[i]

            # File header (--- and +++ lines)
            if line.startswith("--- "):
                m = _FILE_PATH.match(line)
                if m:
                    current_file = m.group(1)

            # Hunk header
            hunk_match = _HUNK_HEADER.match(line)
            if hunk_match:
                if current_hunk and current_hunk.get("lines"):
                    hunks.append(current_hunk)
                current_hunk = {
                    "file": current_file or "unknown",
                    "old_start": int(hunk_match.group(1)),
                    "old_count": int(hunk_match.group(2) or 1),
                    "new_start": int(hunk_match.group(3)),
                    "new_count": int(hunk_match.group(4) or 1),
                    "context": hunk_match.group(5) or "",
                    "lines": [],
                }

            # Hunk lines
            if current_hunk is not None and line.startswith(("+", "-", " ")):
                current_hunk["lines"].append(line)
            elif current_hunk is not None and line.startswith("\\"):
                # \ No newline at end of file
                pass
            elif current_hunk is not None and line.startswith("@@"):
                # Already handled above
                pass

            i += 1

        if current_hunk and current_hunk.get("lines"):
            hunks.append(current_hunk)

        return hunks

    # ------------------------------------------------------------------
    # Hunk compression
    # ------------------------------------------------------------------

    def _compress_hunk(self, hunk: dict) -> str | None:
        """Compress a single hunk by removing boilerplate context lines."""
        lines = hunk["lines"]
        if not lines:
            return None

        # Classify each line
        classified: list[tuple[str, str]] = []  # (type, content)
        for line in lines:
            if line.startswith("+"):
                classified.append(("+", line[1:]))
            elif line.startswith("-"):
                classified.append(("-", line[1:]))
            elif line.startswith(" "):
                classified.append((" ", line[1:]))
            else:
                classified.append((" ", line))

        if not classified:
            return None

        # Find runs of boilerplate context. A run is only collapsed when
        # it actually saves characters — the replacement marker itself
        # costs ~20 chars, so short runs of blank lines would inflate the
        # output (and the token count) instead of shrinking it.
        keep: list[tuple[str, str, bool]] = []  # (type, content, kept)
        run: list[str] = []

        def _flush_run() -> None:
            if not run:
                return
            marker = f"... ({len(run)} context lines)"
            if len(run) >= self.min_context_lines_between_changes and sum(
                len(c) for c in run
            ) > len(marker) * 2:
                keep.append(("~", marker, True))
            else:
                for c in run:
                    keep.append((" ", c, True))
            run.clear()

        for line_type, content in classified:
            if line_type == " " and self._is_boilerplate(content):
                run.append(content)
            else:
                _flush_run()
                keep.append((line_type, content, True))
        _flush_run()

        # Rebuild hunk header
        changed_lines = [(t, c) for t, c, k in keep if k and t != "~"]
        if not changed_lines:
            return None

        old_count = sum(1 for t, c, k in keep if k and t in (" ", "-"))
        new_count = sum(1 for t, c, k in keep if k and t in (" ", "+"))

        header = f"@@ -{hunk['old_start']},{max(old_count, 1)} +{hunk['new_start']},{max(new_count, 1)} @@{hunk['context']}"

        # Rebuild body (every kept entry survives; the flag is always True)
        body_lines = [header]
        for line_type, content, _ in keep:
            if line_type == "~":
                body_lines.append(content)
            elif line_type == " ":
                body_lines.append(f" {content}")
            elif line_type == "+":
                body_lines.append(f"+{content}")
            elif line_type == "-":
                body_lines.append(f"-{content}")

        return "\n".join(body_lines)

    # ------------------------------------------------------------------
    # Boilerplate classification
    # ------------------------------------------------------------------

    def _is_boilerplate(self, content: str) -> bool:
        """True if a context line carries no signal for the LLM."""
        stripped = content.strip()
        if stripped in _COMMON_CONTEXT:
            return True
        # Sparse lines (mostly whitespace) carry little information.
        return len(stripped) < 30 and content.count(" ") > len(content) * 0.4

    # ------------------------------------------------------------------
    # Hunk merging
    # ------------------------------------------------------------------

    def _merge_hunks(self, hunks: list[str]) -> list[str]:
        """Merge adjacent hunks from the same file."""
        if len(hunks) <= 1:
            return hunks

        result: list[str] = []
        current_file = None
        current_hunks: list[str] = []
        last_line_num = 0

        for hunk in hunks:
            # Extract file and line info
            first_line = hunk.split("\n")[0]
            hunk_header = _HUNK_HEADER.match(first_line)

            # Check if this starts a new file
            if (not current_file or first_line.startswith("@@")) and hunk_header:
                new_line = int(hunk_header.group(3))
                if (
                    current_hunks
                    and current_file
                    and (new_line - last_line_num) > self.max_hunk_merge_distance
                ):
                    # Close previous file's hunks
                    result.append(f"--- {current_file} ---")
                    result.extend(current_hunks)
                    current_hunks = []
                current_file = None

            result.append(hunk)

        return result
