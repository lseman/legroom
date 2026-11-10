"""Compact HTML tag layout while preserving text, attributes, and elements."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

_QUOTED = re.compile(r'''("[^"]*"|'[^']*')''')
_SPACE = re.compile(r"[ \t\r\n\f]+")
_EQUALS = re.compile(r"[ \t\r\n\f]*=[ \t\r\n\f]*")


def _compact_tag(raw: str) -> str:
    # Preserve quoted attribute bytes, including whitespace, apostrophes,
    # entities, JSON, and embedded markup. Only HTML syntax whitespace changes.
    parts = _QUOTED.split(raw)
    for index in range(0, len(parts), 2):
        parts[index] = _EQUALS.sub("=", _SPACE.sub(" ", parts[index]))
    return "".join(parts)


class _LayoutParser(HTMLParser):
    def __init__(self, source: str, *, collect_edits: bool = False) -> None:
        super().__init__(convert_charrefs=False)
        self.events: list[tuple[Any, ...]] = []
        self.edits: list[tuple[int, int, str]] = []
        self._collect_edits = collect_edits
        self._literal_tail = False
        self._line_offsets = [0, *[match.end() for match in re.finditer("\n", source)]]
        self.feed(source)
        self.close()

    def _start(self, kind: str, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.events.append((kind, tag, tuple(attrs)))
        if self._collect_edits and not self._literal_tail:
            raw = self.get_starttag_text()
            if raw is None:
                return
            compact = _compact_tag(raw)
            if compact != raw:
                line, column = self.getpos()
                start = self._line_offsets[line - 1] + column
                self.edits.append((start, start + len(raw), compact))
        if tag == "plaintext":
            self._literal_tail = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._start("start", tag, attrs)
        if tag in {"script", "style", "textarea", "title", "xmp", "iframe", "noembed", "noframes", "noscript"}:
            self.set_cdata_mode(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._start("empty", tag, attrs)
        # HTML ignores the self-closing flag on these non-void elements.
        if tag in {"script", "style", "textarea", "title", "xmp", "iframe", "noembed", "noframes", "noscript"}:
            self.set_cdata_mode(tag)

    def handle_endtag(self, tag: str) -> None:
        self.events.append(("end", tag))

    def handle_data(self, data: str) -> None:
        self.events.append(("data", data))

    def handle_comment(self, data: str) -> None:
        self.events.append(("comment", data))

    def handle_entityref(self, name: str) -> None:
        self.events.append(("entity", name))

    def handle_charref(self, name: str) -> None:
        self.events.append(("charref", name))

    def handle_decl(self, decl: str) -> None:
        self.events.append(("declaration", decl))

    def handle_pi(self, data: str) -> None:
        self.events.append(("processing_instruction", data))

    def unknown_decl(self, data: str) -> None:
        self.events.append(("unknown_declaration", data))


class HTMLCompressor:
    """Compact only opening-tag syntax, validated against parser events.

    Text nodes (including whitespace), comments, script/style bodies, attribute
    values/order, and element multiplicity survive. Legacy deduplication options
    remain accepted but do not remove elements. Validation uses Python's HTML
    parser, not browser execution or a full HTML5 DOM implementation.
    """

    def __init__(self, min_elements_for_dedup: int = 3, near_dup_threshold: float = 0.85) -> None:
        self.min_elements_for_dedup = min_elements_for_dedup
        self.near_dup_threshold = near_dup_threshold

    def compress(self, content: str, source_hint: str = "html", model: str = "gpt-4o") -> CompressOutput:
        before = count_tokens(content, model)
        compressed = content
        try:
            parsed = _LayoutParser(content, collect_edits=True)
            if parsed.edits:
                pieces: list[str] = []
                end = 0
                for start, stop, replacement in parsed.edits:
                    pieces.extend((content[end:start], replacement))
                    end = stop
                pieces.append(content[end:])
                candidate = "".join(pieces)
                if (_LayoutParser(candidate).events == parsed.events
                        and count_tokens(candidate, model) < before):
                    compressed = candidate
        except (AssertionError, ValueError):
            # Malformed declarations can be rejected by HTMLParser. Preserve
            # the complete original rather than applying partial edits.
            pass
        return CompressOutput(
            compressed, before, count_tokens(compressed, model), "html_compressor",
            content_type="html",
            metadata={"validation_policy": "html_parser_event_equivalence", "text_nodes_preserved": True},
        )
