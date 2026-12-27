"""Native-document adapters for proxy compression protocols."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from ..analysis.query_relevance import request_text
from ..analysis.read_lifecycle import is_read_tool
from ..analysis.tokenizer import count_tokens, count_tokens_messages
from ..integration.provider_adapters import (
    AdaptedConversation,
    adapter_for_path,
    is_responses_message,
)
from ..runtime.ir import Conversation

ProxyMode = Literal["token", "cache"]


@dataclass(frozen=True)
class CompressionView:
    """A compressible message view over a provider-native request document."""

    protocol: str
    model: str
    messages: list[dict[str, Any]]
    field: str
    offset: int = 0
    indices: tuple[int, ...] | None = None
    adapted: AdaptedConversation | None = None
    tool_blocks: tuple[tuple[int, int], ...] = ()
    # The user request each message was produced for, when the view omits it.
    queries: tuple[str, ...] | None = None

    def apply(self, body: dict[str, Any], compressed: list[dict[str, Any]], *, allow_system_prefix: bool = False) -> bool:
        if self.tool_blocks:
            changed = False
            for (index, block_index), message in zip(self.tool_blocks, compressed, strict=True):
                block = body[self.field][index]["content"][block_index]
                if block["content"] != message["content"]:
                    block["content"] = message["content"]
                    changed = True
            return changed
        if self.adapted is not None:
            return self.adapted.apply(body, Conversation.from_mappings(compressed), allow_system_prefix=allow_system_prefix)
        original = body[self.field]
        if self.indices is not None:
            if len(compressed) != len(self.indices):
                raise ValueError("Responses compression must preserve message item count")
            replacement = list(original)
            for index, item in zip(self.indices, compressed, strict=True):
                replacement[index] = item
        elif self.offset:
            replacement = [*original[: self.offset], *compressed]
        else:
            replacement = compressed
        if replacement == original:
            return False
        body[self.field] = replacement
        return True


def compression_view(
    path: str,
    body: dict[str, Any],
    mode: ProxyMode,
) -> CompressionView | None:
    """Return a lossless view only for request shapes Legroom understands."""
    if path == "/v1/messages":
        # Only expose successful tool results. Thinking signatures, inputs,
        # instructions and cache markers stay in the native document. File
        # reads stay exact too, because later edits must match their text.
        native = body.get("messages")
        if not isinstance(native, list) or not all(isinstance(item, dict) for item in native):
            return None
        locations = []
        tools = []
        queries = []
        reads: set[str] = set()
        query = ""
        for index, message in enumerate(native):
            blocks = message.get("content")
            if message.get("role") == "assistant" and isinstance(blocks, list):
                reads.update(
                    block["id"] for block in blocks
                    if isinstance(block, dict) and block.get("type") == "tool_use"
                    and isinstance(block.get("id"), str) and is_read_tool(block.get("name"))
                )
            # Results answer the request that preceded them. Text beside a
            # result arrives after it, so it applies from the next message on.
            preceding = query
            if message.get("role") == "user":
                query = request_text(message) or query
            if mode == "cache" and index != len(native) - 1:
                continue
            if message.get("role") != "user" or not isinstance(blocks, list):
                continue
            for pos, block in enumerate(blocks):
                if (isinstance(block, dict) and block.get("type") == "tool_result"
                        and not block.get("is_error") and isinstance(block.get("tool_use_id"), str)
                        and block["tool_use_id"] not in reads
                        and isinstance(block.get("content"), (str, list))):
                    locations.append((index, pos))
                    tools.append({"role": "tool", "tool_call_id": block["tool_use_id"],
                                  "content": block["content"]})
                    queries.append(preceding)
        return CompressionView("anthropic", str(body.get("model", "claude")), tools,
                               "messages", tool_blocks=tuple(locations), queries=tuple(queries))
    adapter = adapter_for_path(path)
    if adapter is None:
        return None
    adapted = adapter.parse(body, cache_mode=mode == "cache")
    if adapted is None:
        return None

    return CompressionView(
        protocol=adapted.provider,
        model=str(body.get("model", "gpt-4o")),
        messages=adapted.conversation.to_mappings(),
        field=adapted.field,
        indices=adapted.indices,
        adapted=adapted,
    )


def normalize_mode(value: str) -> ProxyMode:
    normalized = value.strip().lower()
    if normalized not in {"token", "cache"}:
        raise ValueError("mode must be 'token' or 'cache'")
    return normalized  # type: ignore[return-value]


def estimate_request_tokens(body: dict[str, Any], view: CompressionView) -> int:
    """Estimate full native input, including frozen items and request metadata.

    This is a local estimate, not provider billing or a multimodal token count.
    Opaque Responses items and request-level fields (including tools/instructions)
    use their serialized JSON cost rather than disappearing from the budget.
    """
    if view.protocol == "anthropic":
        return count_tokens(json.dumps(body, ensure_ascii=False, separators=(",", ":")), view.model)
    items = body.get(view.field, [])
    if view.protocol == "openai_chat":
        messages = items
        opaque = []
    else:
        messages = [item for item in items if is_responses_message(item)]
        opaque = [item for item in items if not is_responses_message(item)]
    total = count_tokens_messages(messages, view.model, protocol="openai_chat" if view.protocol == "openai_chat" else "openai_responses")
    # Preserve the cost of provider fields not handled by message framing.
    residual = [{key: value for key, value in message.items()
                 if key not in {"role", "content", "name", "tool_call_id", "call_id", "tool_calls", "function_call"}}
                for message in messages]
    residual = [item for item in residual if item]
    if residual:
        total += count_tokens(json.dumps(residual, ensure_ascii=False, separators=(",", ":")), view.model)
    if opaque:
        total += count_tokens(json.dumps(opaque, ensure_ascii=False, separators=(",", ":")), view.model)
    overhead = {key: value for key, value in body.items()
                if key not in {view.field, "model", "stream"}}
    if overhead:
        total += count_tokens(json.dumps(overhead, ensure_ascii=False, separators=(",", ":")), view.model)
    return total
