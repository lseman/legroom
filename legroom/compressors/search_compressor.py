"""Search compressor — deduplicates search/grep results."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable

from ..analysis.query_relevance import query_evidence_indices
from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# Below this, factoring out a shared prefix costs more (the "# common: ..."
# heading) than it saves across the group.
MIN_PREFIX_CHARS = 8
_SEARCH_ROW = re.compile(r"^(.+?):(\d+):(.*)$")


class SearchCompressor:
    """Compresses search results by grouping by file and factoring out
    content patterns shared across a file's matches (e.g. every match
    being a call to the same function)."""

    def compress(
        self, content: str, source_hint: str = "search", model: str = "gpt-4o",
        query_terms: set[str] | None = None,
    ) -> CompressOutput:
        """Factor contiguous search rows without dropping or reordering evidence.

        Diagnostics, context lines, separators, and unsupported formats pass
        through verbatim. Query-relevant rows retain their full path/line/text
        representation. File groups and optional common-prefix factoring are
        accepted only when they save tokens over the original rows.
        """
        lines = content.split("\n")
        relevant = query_evidence_indices(lines, query_terms or set())
        result: list[str] = []
        path: str | None = None
        group: list[tuple[str, str, str]] = []

        def flush() -> None:
            if not group or path is None:
                return
            if len(group) == 1:
                result.append(group[0][0])
                group.clear()
                return
            original = "\n".join(row[0] for row in group)
            candidates = [original]
            candidates.append("\n".join([
                path, *[f"  {number}: {body}" for _, number, body in group],
            ]))
            # Leading display indentation adds tokens to every row without
            # adding evidence. Keep both layouts and measure the actual
            # model-token cost rather than assuming the compact one wins.
            candidates.append("\n".join([
                path, *[f"{number}: {body}" for _, number, body in group],
            ]))
            prefix = self._common_prefix(body for _, _, body in group)
            if prefix:
                candidates.append("\n".join([
                    path, f"  # common: {prefix}…",
                    *[f"  {number}: …{body[len(prefix):]}" for _, number, body in group],
                ]))
                candidates.append("\n".join([
                    path, f"# common: {prefix}…",
                    *[f"{number}: …{body[len(prefix):]}" for _, number, body in group],
                ]))
            result.append(min(candidates, key=lambda candidate: count_tokens(candidate, model)))
            group.clear()

        for index, line in enumerate(lines):
            match = _SEARCH_ROW.match(line)
            if match is None or index in relevant:
                flush()
                path = None
                result.append(line)
                continue
            filepath, number, body = match.groups()
            # Spaced filenames require a path separator or extension. This
            # avoids interpreting prose such as "observed at 09:32:00" as a hit.
            if any(char.isspace() for char in filepath) and not (
                "/" in filepath or "\\" in filepath or re.search(r"\.\w+$", filepath)
            ):
                flush()
                path = None
                result.append(line)
                continue
            if path != filepath:
                flush()
                path = filepath
            group.append((line, number, body))
        flush()
        compressed = "\n".join(result)
        before, after = count_tokens(content, model), count_tokens(compressed, model)
        if after >= before:
            compressed, after = content, before
        return CompressOutput(
            compressed=compressed,
            original_token_count=before,
            compressed_token_count=after,
            strategy="search_compressor",
        )

    def _common_prefix(self, lines: Iterable[str]) -> str:
        """Find a shared leading substring across a file's matched lines,
        cut back to a word boundary. Returns "" if there are too few lines,
        the prefix is too short, or the lines don't actually share much.
        """
        lines = list(lines)
        if len(lines) < 3:
            return ""

        prefix = os.path.commonprefix(lines)
        # Cut back to the last full "word" so we don't split an identifier
        # or a call's opening paren mid-token.
        match = re.match(r".*[\s(\[{,]", prefix)
        prefix = match.group(0) if match else ""

        if len(prefix) < MIN_PREFIX_CHARS:
            return ""
        return prefix
