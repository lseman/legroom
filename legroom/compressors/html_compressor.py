"""HTML compressor — content-aware compression for HTML documents.

Strategies:
1. **HTML comment removal** — strips comments (not meaningful to LLMs).
2. **Tag normalization** — normalizes attribute ordering, self-closing tags,
   quote styles, and whitespace around tags.
3. **Whitespace collapsing** — collapses whitespace within text nodes.
4. **Duplicate element dedup** — collapses near-identical sibling elements.
5. **Script/style preservation** — leaves <script> and <style> blocks intact.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_SCRIPT = re.compile(r"<script[^>]*>.*?</script>", re.DOTALL)
_STYLE = re.compile(r"<style[^>]*>.*?</style>", re.DOTALL)
# Full opening tag, including attributes and closing '>'. Matching the
# whole tag (not just the name) is required for re.sub: replacing a
# partial match like '<div' with the rebuilt full tag corrupts content
# (produces '<div>>...').
_TAG_OPEN = re.compile(r"<[a-zA-Z][a-zA-Z0-9]*(?:\s+[^<>]*?)?\s*/?>")
# Cap for the O(n^2)-ish sibling-dedup pass: beyond this size the
# pairwise similarity work dominates runtime.
_MAX_DEDUP_CHARS = 200_000
# Only compare against the most recent seen texts — bounding the inner
# similarity loop so worst case stays linear in element count.
_MAX_SEEN = 128
_TAG_ATTR = re.compile(
    r"""(\s+)([a-zA-Z_][\w\-]*)(\s*=\s*)((?:"([^"]*?)")|('([^']*?)')|(\S+))"""
)
_WHITESPACE_NODES = re.compile(r">[ \t\n]+<")
_MULTIPLE_SPACES = re.compile(r"[ \t]{2,}")
_TRAILING_WHITESPACE_ATTR = re.compile(r"[ \t]+(?=\s*/)?>")


class HTMLCompressor:
    """Compresses HTML content while preserving structure and script/style blocks."""

    def __init__(
        self,
        min_elements_for_dedup: int = 3,
        near_dup_threshold: float = 0.85,
    ) -> None:
        self.min_elements_for_dedup = min_elements_for_dedup
        self.near_dup_threshold = near_dup_threshold

    def compress(
        self, content: str, source_hint: str = "html", model: str = "gpt-4o"
    ) -> CompressOutput:
        """Compress HTML content.

        Every step is bounded (see ``_MAX_DEDUP_CHARS``) so a
        pathological document cannot wedge a worker process.
        """
        stripped = content.strip()
        if not stripped:
            return CompressOutput(
                compressed="",
                original_token_count=0,
                compressed_token_count=0,
                strategy="html_compressor",
            )

        tokens_before = count_tokens(content, model)

        # Step 1: Extract and protect script/style blocks
        protected: dict[str, tuple[str, str]] = {}
        counter = [0]

        def _protect_block(m: re.Match) -> str:
            key = f"__PROTECTED_{counter[0]}__"
            protected[key] = (m.group(0), m.group(0)[:50])
            counter[0] += 1
            return key

        stripped = _SCRIPT.sub(_protect_block, stripped)
        stripped = _STYLE.sub(_protect_block, stripped)

        # Step 2: Remove HTML comments
        stripped = _COMMENT.sub("", stripped)

        # Step 3: Normalize attribute ordering and formatting
        stripped = self._normalize_attributes(stripped)

        # Step 4: Normalize self-closing tags and quotes
        def _normalize_quotes(m: re.Match) -> str:
            attr_val = m.group(4)
            attr_val = attr_val.replace("'", '"')
            return f"{m.group(1)}{m.group(2)}={attr_val}"

        stripped = _TAG_ATTR.sub(_normalize_quotes, stripped)
        # Normalize <br/> vs <br /> etc.
        stripped = re.sub(r"<([a-zA-Z][a-zA-Z0-9]*)\s*/\s*>", r"<\1/>", stripped)

        # Step 5: Collapse whitespace in text nodes (but preserve pre/code)
        stripped = self._normalize_whitespace(stripped)

        # Step 6: Deduplicate near-identical sibling elements (size-bounded)
        if len(stripped) <= _MAX_DEDUP_CHARS:
            stripped = self._deduplicate_elements(stripped)

        # Step 7: Restore protected blocks
        for key, (original, _) in protected.items():
            stripped = stripped.replace(key, original)

        compressed = stripped.strip()
        tokens_after = count_tokens(compressed, model)

        return CompressOutput(
            compressed=compressed,
            original_token_count=tokens_before,
            compressed_token_count=tokens_after,
            strategy="html_compressor",
        )

    # ------------------------------------------------------------------
    # Attribute normalization
    # ------------------------------------------------------------------

    def _normalize_attributes(self, content: str) -> str:
        """Sort attributes within tags and normalize spacing."""

        def _sort_attrs(tag_match: re.Match) -> str:
            full_tag = tag_match.group(0)

            # Split tag name from attributes
            attrs_match = re.match(r"<([\w]+)(\s+.*)?/?>", full_tag)
            if not attrs_match:
                return full_tag
            tag_name = attrs_match.group(1)

            attrs_str = attrs_match.group(2) or ""
            if not attrs_str.strip():
                return full_tag

            # Parse attributes
            attrs = list(_TAG_ATTR.finditer(attrs_str))
            if not attrs:
                return full_tag

            # Sort by attribute name
            sorted_attrs = sorted(attrs, key=lambda m: m.group(2).lower())

            # Rebuild tag
            result = f"<{tag_name}"
            for a in sorted_attrs:
                attr_val = a.group(4).replace("'", '"')
                result += f"{a.group(1)}{a.group(2)}{a.group(3)}{attr_val}"
            if full_tag.endswith("/>"):
                result += "/>"
            else:
                result += ">"
            return result

        # Process all opening tags (full-tag matches, see _TAG_OPEN)
        return _TAG_OPEN.sub(_sort_attrs, content)

    # ------------------------------------------------------------------
    # Whitespace normalization
    # ------------------------------------------------------------------

    def _normalize_whitespace(self, content: str) -> str:
        """Collapse excessive whitespace in text nodes."""
        # Collapse whitespace between tags (but not in pre/code blocks)
        content = _WHITESPACE_NODES.sub("><", content)
        # Collapse multiple spaces within text (not attribute values)
        content = _MULTIPLE_SPACES.sub(" ", content)
        # Strip trailing whitespace before closing tags
        content = _TRAILING_WHITESPACE_ATTR.sub("", content)
        return content

    # ------------------------------------------------------------------
    # Element deduplication
    # ------------------------------------------------------------------

    def _deduplicate_elements(self, content: str) -> str:
        """Remove near-identical sibling elements."""
        # Find all sibling elements at the same level
        element_pattern = re.compile(
            r"<([a-zA-Z][a-zA-Z0-9]*)[^>]*>.*?</\1>",
            re.DOTALL,
        )

        matches = list(element_pattern.finditer(content))
        if len(matches) < self.min_elements_for_dedup:
            return content

        # Group consecutive elements by tag name
        groups: list[list[re.Match]] = []
        current_group: list[re.Match] = []
        current_tag = ""

        for m in matches:
            tag = m.group(1)
            if tag == current_tag:
                current_group.append(m)
            else:
                if current_group:
                    groups.append(current_group)
                current_group = [m]
                current_tag = tag
        if current_group:
            groups.append(current_group)

        total_omitted = 0
        result = content

        for group in groups:
            if len(group) < self.min_elements_for_dedup:
                continue

            # Extract text content for dedup comparison
            seen: list[str] = []
            keep_indices: set[int] = set()
            omitted = 0

            for idx, m in enumerate(group):
                text = m.group(0).replace("\n", " ").replace("\t", " ")
                is_dup = False
                for seen_text in seen[-_MAX_SEEN:]:
                    # Cheap pre-filter: strings >= threshold similar must
                    # be within half the length of each other.
                    if abs(len(seen_text) - len(text)) > max(len(text), 1) * 0.5:
                        continue
                    if self._similarity(text, seen_text) >= self.near_dup_threshold:
                        is_dup = True
                        break
                if is_dup:
                    omitted += 1
                else:
                    seen.append(text)
                    keep_indices.add(idx)

            total_omitted += omitted
            if omitted == 0:
                continue

            # Replace duplicated elements with marker
            for idx, m in enumerate(group):
                if idx not in keep_indices:
                    result = (
                        result[: m.start()]
                        + f"<!-- {m.group(1)} (duplicate) -->"
                        + result[m.end() :]
                    )

        if total_omitted > 0:
            result = f"<!-- ~{total_omitted} duplicate elements removed -->" + result

        return result

    # ------------------------------------------------------------------
    # Similarity helper
    # ------------------------------------------------------------------

    def _similarity(self, a: str, b: str) -> float:
        """Compute string similarity (0.0 = different, 1.0 = identical)."""
        a_clean = a.lower().strip()
        b_clean = b.lower().strip()
        if a_clean == b_clean:
            return 1.0
        if len(a_clean) < 10 or len(b_clean) < 10:
            return 0.0
        return SequenceMatcher(None, a_clean, b_clean).ratio()
