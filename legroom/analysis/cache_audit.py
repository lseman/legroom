"""Read-only diagnostics for prompt prefix reuse."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

# Keep prefix context attached to the ID so a request label cannot cause
# unrelated numbers elsewhere in a message to be replaced.
VOLATILE_PATTERN = re.compile(
    r"(?P<uuid>\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b)"
    r"|(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)"
    r"|(?P<hex_id>\b[0-9a-f]{32,64}\b)"
    r"|(?P<hex_prefix>(?P<label>\b(?:req|session|job|run|tx|correlation|trace|span|event|id|uuid)[_:-])"
    r"[0-9a-f]{8,32}\b(?!-))"
    r"|(?P<epoch>\b1\d{9}(?:\d{3})?\b)"
    r"|(?P<pid>\.pid\d{3,7}\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CacheFinding:
    message_index: int
    block_index: int | None
    kind: str
    first_offset: int
    count: int


@dataclass(frozen=True)
class CacheAudit:
    message_count: int
    findings: tuple[CacheFinding, ...]
    shared_prefix_messages: int | None
    previous_message_count: int | None


def _texts(message: dict[str, Any]) -> Iterator[tuple[int | None, str]]:
    field = "output" if message.get("type") == "function_call_output" else "content"
    content = message.get(field, message.get("content"))
    if isinstance(content, str):
        yield None, content
    elif isinstance(content, list):
        for index, block in enumerate(content):
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                yield index, block["text"]


def _shared_prefix(current: list[dict[str, Any]], previous: list[dict[str, Any]]) -> int:
    # Preserve field order and distinguish JSON values Python considers equal
    # (e.g. true, 1, 1.0). Include opaque fields in the comparison.
    for index, (left, right) in enumerate(zip(current, previous, strict=False)):
        if json.dumps(left, allow_nan=False) != json.dumps(right, allow_nan=False):
            return index
    return min(len(current), len(previous))


def _validate_messages(value: object) -> None:
    if not isinstance(value, list) or any(not isinstance(msg, dict) for msg in value):
        raise ValueError("Expected an array of message objects")


def audit_cache(
    messages: list[dict[str, Any]], *, previous: list[dict[str, Any]] | None = None
) -> CacheAudit:
    """Locate possible cache breaks without retaining text or rewriting messages.

    Offsets count Unicode characters within each content string or text block.
    Shared prefix length counts whole matching JSON messages, before tokenization.
    """
    _validate_messages(messages)
    if previous is not None:
        _validate_messages(previous)

    findings = []
    for index, message in enumerate(messages):
        for block, text in _texts(message):
            hits: dict[str, tuple[int, int]] = {}
            for match in VOLATILE_PATTERN.finditer(text):
                kind = match.lastgroup
                assert kind is not None
                first, count = hits.get(kind, (match.start(), 0))
                hits[kind] = first, count + 1
            for kind, (offset, count) in hits.items():
                findings.append(CacheFinding(index, block, kind, offset, count))
    return CacheAudit(
        message_count=len(messages),
        findings=tuple(findings),
        shared_prefix_messages=None if previous is None else _shared_prefix(messages, previous),
        previous_message_count=None if previous is None else len(previous),
    )
