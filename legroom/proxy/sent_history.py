"""Remember compressed payloads so cache mode can resend them unchanged.

Clients resend their original history every turn. Cache mode compresses only the
live item, so without this memory the next request would revert that item to its
original text and break the provider's prompt-prefix match from there on.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any

from .protocols import CompressionView


def _payload_field(item: dict[str, Any]) -> str:
    return "output" if item.get("type") == "function_call_output" else "content"


def _without_cache_markers(value: Any) -> Any:
    """Clients move cache breakpoints between turns without changing the content."""
    if isinstance(value, dict):
        return {key: _without_cache_markers(item) for key, item in value.items() if key != "cache_control"}
    if isinstance(value, list):
        return [_without_cache_markers(item) for item in value]
    return value


def _merge_payload(original: Any, sent: Any) -> Any:
    """Reapply compressed text while keeping the current request's block metadata."""
    if not isinstance(original, list) or not isinstance(sent, list) or len(original) != len(sent):
        return sent
    return [
        {**block, "text": previous["text"]}
        if isinstance(block, dict) and isinstance(previous, dict) and "text" in block and "text" in previous
        else block
        for block, previous in zip(original, sent, strict=True)
    ]


class SentHistory:
    """Bounded LRU from an original payload to the payload sent in its place."""

    def __init__(self, maxsize: int = 4096, max_bytes: int = 32 * 1024 * 1024) -> None:
        self._entries: OrderedDict[str, str] = OrderedDict()
        self._maxsize = maxsize
        self._max_bytes = max_bytes
        self._bytes = 0

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _key(view: CompressionView, item: dict[str, Any]) -> str:
        document = [
            view.protocol, view.model, item.get("role"), item.get("type"),
            item.get("tool_call_id") or item.get("call_id"),
            _without_cache_markers(item.get(_payload_field(item))),
        ]
        return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()

    def record(self, view: CompressionView, sent: list[dict[str, Any]]) -> None:
        """Remember each live payload that compression changed."""
        # Retrieval instructions may be inserted ahead of the selected items.
        for original, replacement in zip(view.messages, sent[len(sent) - len(view.messages):], strict=True):
            field = _payload_field(original)
            if field not in original or replacement.get(field) == original[field]:
                continue
            key = self._key(view, original)
            payload = json.dumps(replacement.get(field))
            self._bytes += len(payload) - len(self._entries.pop(key, ""))
            self._entries[key] = payload
            while self._entries and (len(self._entries) > self._maxsize or self._bytes > self._max_bytes):
                _, evicted = self._entries.popitem(last=False)
                self._bytes -= len(evicted)

    def replay(self, view: CompressionView, body: dict[str, Any]) -> bool:
        """Restore earlier replacements outside the live view. Edits ``body``."""
        if not self._entries:
            return False
        changed = False
        live = set(view.indices or (view.adapted.indices if view.adapted else ()))
        live_blocks = set(view.tool_blocks)
        for index, item in enumerate(body[view.field]):
            if view.protocol != "anthropic":
                if index not in live:
                    changed |= self._restore(view, item, item)
                continue
            blocks = item.get("content")
            if item.get("role") != "user" or not isinstance(blocks, list):
                continue
            for position, block in enumerate(blocks):
                if (isinstance(block, dict) and block.get("type") == "tool_result"
                        and not block.get("is_error") and (index, position) not in live_blocks):
                    identity = {"role": "tool", "tool_call_id": block.get("tool_use_id"),
                                "content": block.get("content")}
                    changed |= self._restore(view, identity, block)
        return changed

    def _restore(self, view: CompressionView, identity: dict[str, Any], target: dict[str, Any]) -> bool:
        field = _payload_field(identity)
        if field not in identity:
            return False
        key = self._key(view, identity)
        payload = self._entries.get(key)
        if payload is None:
            return False
        self._entries.move_to_end(key)
        target[field] = _merge_payload(target[field], json.loads(payload))
        return True
