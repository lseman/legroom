"""Content type detection for the router."""

from __future__ import annotations

import ast
import json
import re
from itertools import pairwise
from typing import ClassVar

_NUMBERED_LINE = re.compile(r"\s*(\d+)(?:\t|\u2192)")
# Whole-line shapes that are syntax rather than prose or command output.
_SOURCE_LINE = re.compile(
    r"""^(?:
        .*[{}\[;]                                       # block or statement ending
      | [\])]+[,;]?                                    # closing brackets alone
      | .*["'\])],                                     # element of a multi-line literal
      | \t.*                                          # recipe or tab-indented body
      | \[{1,2}[\w.\-"' :/]+\]{1,2}                     # INI or TOML section
      | \s*(?:export\s+)?[\w.\-"']+\s*[:?+]?=(?!=)(?!.*\s\w+=\S).*  # one assignment
      | \s*(?://|/\*|\*/|\#|--\s).*                    # comment
      | \s*(?:end|fi|done|else|esac|begin)\s*         # block keyword
      | .*\b(?:then|do)                               # shell block opening
    )\s*$""",
    re.VERBOSE,
)


def is_numbered_listing(content: str) -> bool:
    """Detect file listings such as ``cat -n`` or a coding agent's Read output."""
    lines = [line for line in content.split("\n") if line.strip()]
    numbers = [int(match.group(1)) for line in lines if (match := _NUMBERED_LINE.match(line))]
    if len(numbers) < 3 or len(numbers) < 0.8 * len(lines):
        return False
    ascending = sum(old < new for old, new in pairwise(numbers))
    consecutive = sum(old + 1 == new for old, new in pairwise(numbers))
    return ascending == len(numbers) - 1 and consecutive >= 0.5 * ascending


def looks_like_source(content: str) -> bool:
    """Detect code or configuration, where dropping any line changes the meaning."""
    if content.startswith("#!"):
        return True
    lines = [line for line in content.split("\n") if line.strip()]
    return len(lines) >= 3 and sum(bool(_SOURCE_LINE.match(line)) for line in lines) >= 0.4 * len(lines)


class ContentDetector:
    """Detects content type: json, code, log, search, markdown, html, csv, yaml, git_diff, mixed."""

    LOG_PATTERN = re.compile(
        r"^\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"
        r"([.,]\d+)?(Z|[+-]\d{2}:?\d{2})?\]?"
        # Python logging commonly writes "time - logger - LEVEL - message".
        r"\s+(?:-\s+)?(?:[\w.\-]+\s+-\s+)?\[?"
        r"(DEBUG|INFO|WARN|ERROR|FATAL|CRITICAL|TRACE|NOTICE|WARNING)",
        re.MULTILINE,
    )
    SEARCH_PATTERN = re.compile(r"^(?:\S+?|[^\n]*[/\\][^\n]*?|[^\n]*\.\w+?):\d+:", re.MULTILINE)
    CODE_KEYWORDS: ClassVar[set[str]] = {
        "def ", "class ", "import ", "from ", "func ", "struct ", "fn ", "let "
    }
    JSON_PATTERN = re.compile(r"^\s*[\{\[]")

    # Markdown detection: headings, fenced code blocks, horizontal rules, list markers
    MARKDOWN_HEADINGS = re.compile(r"^#{1,6}\s", re.MULTILINE)
    MARKDOWN_CODE_BLOCKS = re.compile(r"^```", re.MULTILINE)
    MARKDOWN_HRULE = re.compile(r"^(?:---+|___+|\*\*\*+)", re.MULTILINE)

    # HTML detection: opening/closing tags
    HTML_PATTERN = re.compile(r"<\/?[a-zA-Z][a-zA-Z0-9]*(?:\s[^>]*)?\/?\>", re.MULTILINE)

    # CSV detection: pipe-delimited or comma-separated with 3+ columns
    CSV_PIPE = re.compile(r"^\|.*\|", re.MULTILINE)
    CSV_TSV = re.compile(r"^\S+\t\S+", re.MULTILINE)
    CSV_COMMA = re.compile(r"^[^,]+,[^,]+,")

    # YAML detection: key: value pairs at top level, --- document start
    YAML_DOC_START = re.compile(r"^---\s*$", re.MULTILINE)
    YAML_KEY_VALUE = re.compile(r"^[\w\-]+\s*:\s*", re.MULTILINE)
    YAML_LIST = re.compile(r"^\s*-[\s]", re.MULTILINE)

    # Git diff detection: diff headers, hunk headers, ---/+++ file paths
    GIT_DIFF_HEADER = re.compile(r"^(diff --git|index |--- |\+\+\+ )", re.MULTILINE)
    GIT_HUNK_HEADER = re.compile(r"^@@ -\d+", re.MULTILINE)

    def detect(self, content: str) -> str:
        """Detect the type of content."""
        if not isinstance(content, str) or not content.strip():
            return "text"

        stripped = content.strip()

        # Try JSON first (balanced braces/brackets)
        if self.JSON_PATTERN.match(stripped):
            try:
                json.loads(stripped)
                return "json"
            except (json.JSONDecodeError, ValueError):
                pass

        # A patch may contain lines resembling any other format.
        if stripped.startswith(("diff --git ", "commit ")) and "\ndiff --git " in f"\n{stripped}" and (
            self.GIT_HUNK_HEADER.search(stripped)
        ):
            return "git_diff"

        # Explicit document headings outrank incidental log/search/CSV syntax
        # in their prose and fenced examples. Python modules may use root-level
        # comments that look like headings, so verify that ambiguity first.
        if "#" in stripped and self.MARKDOWN_HEADINGS.search(stripped):
            if re.search(r"^\s*(?:async\s+def\s|def\s|class\s|import\s|from\s)", stripped, re.MULTILINE):
                try:
                    ast.parse(stripped)
                except (SyntaxError, ValueError, RecursionError):
                    pass
                else:
                    return "code"
            return "markdown"

        # Check for log format
        if ":" in stripped and self.LOG_PATTERN.search(stripped):
            return "log"

        # Check for search/grep format (path:line:content)
        if ":" in stripped and self.SEARCH_PATTERN.search(stripped):
            return "search"

        # Check for git diff
        if ("@@ -" in stripped or "--- " in stripped or "+++ " in stripped) and self._is_git_diff(stripped):
            return "git_diff"

        # Check for YAML
        if (":" in stripped or "-" in stripped) and self._is_yaml(stripped):
            return "yaml"

        # Check for CSV/tabular
        if "\n" in stripped and self._is_csv(stripped):
            return "csv"

        # Check for HTML
        if "<" in stripped and self._is_html(stripped):
            return "html"

        # Headings were handled above. Without a fence the two remaining
        # one-point signals cannot reach the Markdown threshold of three.
        if "```" in stripped and self._is_markdown(stripped):
            return "markdown"

        # Check for code
        if "```" in stripped or any(kw in stripped for kw in self.CODE_KEYWORDS):
            return "code"

        return "text"

    def _is_git_diff(self, content: str) -> bool:
        """Detect git diff content."""
        diff_score = 0
        if self.GIT_DIFF_HEADER.search(content):
            diff_score += 2
        if self.GIT_HUNK_HEADER.search(content):
            diff_score += 3
        # Check for --- and +++ file paths
        lines = content.split("\n")
        file_headers = sum(1 for line in lines if line.startswith(("--- ", "+++ ")))
        if file_headers >= 2:
            diff_score += file_headers
        return diff_score >= 3

    def _is_yaml(self, content: str) -> bool:
        """Detect YAML content.

        Key/value (or list) structure must dominate the document: a lone
        ``---`` (markdown front-matter, horizontal rules) or a couple of
        ``word:`` lines in prose must not route content to the YAML
        compressor, whose scalar compression would corrupt prose.
        """
        has_doc_start = bool(self.YAML_DOC_START.search(content))
        score = 2 if has_doc_start else 0
        if self.YAML_LIST.search(content):
            score += 1
        lines = [
            line.strip()
            for line in content.split("\n")
            if line.strip() and not line.strip().startswith("#")
        ]
        if lines:
            kv_lines = sum(1 for line in lines if re.match(r"^[\w\-]+\s*:", line))
            list_lines = sum(1 for line in lines if re.match(r"^\s*-\s", line))
            structured = kv_lines + list_lines
            # List-only content under a markdown heading is a markdown
            # list, not a YAML document.
            if kv_lines == 0 and self.MARKDOWN_HEADINGS.search(content):
                return False
            if structured / len(lines) > 0.5 and (structured >= 3 or has_doc_start):
                score += 3
        return score >= 3

    def _is_csv(self, content: str) -> bool:
        """Detect CSV/tabular content.

        Requires a *consistent* column count across most lines: real
        tables have a stable shape, while code or prose that merely
        contains commas (function calls, JSON blobs) does not.
        """
        lines = [line.strip() for line in content.split("\n") if line.strip()]
        if len(lines) < 2:
            return False
        total = len(lines)

        # Quoted fields can span physical lines or contain delimiters. In that
        # case, physical separator counts are not evidence of table shape.
        if '"' in content and not self._looks_like_json_line(lines[0]) and not (
            "=" in lines[0] or re.match(r"^(?:async\s+def|def|class|return|import|from|const|let|fn|func)\s", lines[0])
        ):
            from .csv_compressor import parse_table

            delimiter, header, rows = parse_table(content)
            if header is not None and rows is not None and len(header) >= (2 if delimiter == "|" else 3):
                return True

        for delim in ("|", "\t", ","):
            candidates = [
                line
                for line in lines
                if line.count(delim) >= 2
                and not self._looks_like_json_line(line)
                and not self._looks_like_code_line(line)
            ]
            if len(candidates) / total < 0.6:
                continue
            if self._consistent_columns(candidates, delim):
                return True
        return False

    @staticmethod
    def _looks_like_json_line(line: str) -> bool:
        """JSON object/array lines are not CSV rows, even when their
        comma count matches a table shape."""
        return (line.startswith("{") and line.endswith("}")) or (line.startswith("[") and line.endswith("]"))

    @staticmethod
    def _looks_like_code_line(line: str) -> bool:
        """Code with commas almost always has call parentheses; real CSV
        cells rarely do."""
        return "(" in line or ")" in line

    @staticmethod
    def _consistent_columns(lines: list[str], delim: str) -> bool:
        """True if the most common column count covers 60%+ of lines.

        Pipe (markdown-style) tables qualify from 2 columns; comma and
        tab content needs 3+ because commas appear in code and prose.
        """
        min_columns = 2 if delim == "|" else 3
        sample = lines[:200]
        counts: dict[int, int] = {}
        for line in sample:
            if delim == "|":
                line = line.strip("|")
            n = line.count(delim) + 1
            counts[n] = counts.get(n, 0) + 1
        if not counts:
            return False
        best = max(counts.values())
        best_n = max(n for n, c in counts.items() if c == best)
        return best_n >= min_columns and best / len(sample) >= 0.6

    def _is_html(self, content: str) -> bool:
        """Detect HTML content.

        Either many tags spread across lines, or tags that dominate the
        byte count. A prose sentence with a couple of inline ``<b>``
        tags must not be routed to the HTML compressor.
        """
        matches = list(self.HTML_PATTERN.finditer(content))
        tag_count = len(matches)
        if tag_count < 3:
            return False
        line_count = max(1, len(content.split("\n")))
        if tag_count >= 8 and tag_count > line_count * 0.3:
            return True
        tag_chars = sum(len(m.group(0)) for m in matches)
        return tag_chars / max(1, len(content)) > 0.5

    def _is_markdown(self, content: str) -> bool:
        """Detect Markdown content.

        Line-anchored headings are a strong signal on their own; fenced
        code blocks, horizontal rules, and list markers add weight.
        """
        score = 0
        if self.MARKDOWN_HEADINGS.search(content):
            score += 3
        if self.MARKDOWN_CODE_BLOCKS.search(content):
            score += 2
        if self.MARKDOWN_HRULE.search(content):
            score += 1
        # Check for list markers at start of line
        list_lines = sum(
            1
            for line in content.split("\n")
            if re.match(r"^\s*[-*+]\s", line) or re.match(r"^\s*\d+\.\s", line)
        )
        if list_lines >= 2:
            score += 1
        return score >= 3

    def detect_sections(self, content: str) -> list[tuple[str, str]]:
        """Split mixed content into typed sections."""
        sections = []
        lines = content.split("\n")
        current_type = "text"
        current_lines: list[str] = []

        for line in lines:
            section_type = self._classify_line(line)
            if section_type and section_type != current_type:
                if current_lines:
                    sections.append((current_type, "\n".join(current_lines)))
                current_type = section_type
                current_lines = [line]
            elif current_type == "text":
                current_type = self._classify_line(line) or "text"
                current_lines.append(line)
            else:
                current_lines.append(line)

        if current_lines:
            sections.append((current_type, "\n".join(current_lines)))

        return sections if sections else [("text", content)]

    def _classify_line(self, line: str) -> str | None:
        """Classify a single line."""
        stripped = line.strip()
        if self.LOG_PATTERN.match(line):
            return "log"
        if self.SEARCH_PATTERN.match(line):
            return "search"
        if any(kw in line for kw in self.CODE_KEYWORDS) or stripped.startswith("```"):
            return "code"
        if stripped.startswith(("#", "##", "###", "####", "#####", "######")):
            return "markdown"
        if stripped.startswith(("---", "###", "***")) and len(stripped) > 3:
            return "markdown"
        if line.startswith(("--- ", "+++ ")) or line.startswith("diff "):
            return "git_diff"
        if self.HTML_PATTERN.match(line):
            return "html"
        if stripped.startswith(("|", "- ", "* ", "+ ")) and "|" in line:
            return "csv"
        if re.match(r"^\w+\s*:", stripped) and not any(kw in line for kw in self.CODE_KEYWORDS):
            return "yaml"
        return None
