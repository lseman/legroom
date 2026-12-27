"""Lossless provider-document adapters for the Legroom IR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ..runtime.ir import Conversation

ProviderName = Literal["openai_chat", "openai_responses"]


def is_responses_message(item: dict[str, Any]) -> bool:
    """Recognize editable messages without interpreting opaque provider fields."""
    role = item.get("role")
    return (item.get("type", "message") == "message" and isinstance(role, str)
            and role in {"system", "developer", "user", "assistant"} and "content" in item)


@dataclass(frozen=True)
class AdaptedConversation:
    provider: ProviderName
    conversation: Conversation
    field: str
    indices: tuple[int, ...]

    def apply(
        self, body: dict[str, Any], conversation: Conversation, *, allow_system_prefix: bool = False,
    ) -> bool:
        extra = len(conversation.messages) - len(self.indices)
        prefix = conversation.messages[:extra] if extra > 0 else ()
        if extra != 0:
            if not allow_system_prefix or extra != 1 or self.provider != "openai_chat":
                raise ValueError("Compression must preserve provider message count")
            for message in prefix:
                native = message.to_mapping()
                if native.get("role") != "system" or not isinstance(native.get("content"), str) or set(native) != {"role", "content"}:
                    raise ValueError("Only plain system instruction prefixes may be inserted")
        selected = conversation.messages[extra:] if extra > 0 else conversation.messages
        original = body[self.field]
        replacement = list(original)
        for index, message in zip(self.indices, selected, strict=True):
            replacement[index] = message.to_mapping()
        if prefix:
            # Cache mode freezes earlier history. Insert at the start of the
            # selected view rather than rewriting that frozen prefix.
            insertion = self.indices[0] if self.indices else 0
            replacement[insertion:insertion] = [message.to_mapping() for message in prefix]
        if replacement == original:
            return False
        body[self.field] = replacement
        return True



class ProviderAdapter(Protocol):
    """Seam for turning provider documents into the Legroom IR."""

    def parse(self, body: dict[str, Any], *, cache_mode: bool = False) -> AdaptedConversation | None:
        ...


class OpenAIChatAdapter:
    def parse(self, body: dict[str, Any], *, cache_mode: bool = False) -> AdaptedConversation | None:
        native = body.get("messages")
        if not isinstance(native, list) or not all(isinstance(item, dict) for item in native):
            return None
        indices = tuple(range(len(native)))
        if cache_mode and indices:
            last = indices[-1]
            indices = (last,)
            # The immutable call names the tool, so file reads can stay exact.
            if native[last].get("role") == "tool":
                call_id = native[last].get("tool_call_id")
                match = next((index for index in range(last - 1, -1, -1)
                              if isinstance(native[index].get("tool_calls"), list)
                              and any(isinstance(call, dict) and call.get("id") == call_id
                                      for call in native[index]["tool_calls"])), None)
                if match is not None:
                    indices = (match, last)
        selected = [native[index] for index in indices]
        return AdaptedConversation(
            "openai_chat", Conversation.from_mappings(selected), "messages", indices
        )


class OpenAIResponsesAdapter:
    def parse(self, body: dict[str, Any], *, cache_mode: bool = False) -> AdaptedConversation | None:
        native = body.get("input")
        if not isinstance(native, list) or not all(isinstance(item, dict) for item in native):
            return None
        indices = tuple(
            index
            for index, item in enumerate(native)
            if is_responses_message(item)
            or (isinstance(item.get("type"), str) and item["type"] in {"function_call", "function_call_output"})
        )
        if cache_mode and indices:
            last = indices[-1]
            indices = (last,)
            # Include immutable call metadata when the editable tail is a tool
            # output, so fresh Read detection still has its file/range context.
            if native[last].get("type") == "function_call_output":
                call_id = native[last].get("call_id")
                match = next((index for index in range(last - 1, -1, -1)
                              if native[index].get("type") == "function_call"
                              and native[index].get("call_id") == call_id), None)
                if match is not None:
                    indices = (match, last)
        selected = [native[index] for index in indices]
        return AdaptedConversation(
            "openai_responses", Conversation.from_mappings(selected), "input", indices
        )


def adapter_for_path(path: str) -> ProviderAdapter | None:
    if path == "/v1/chat/completions":
        return OpenAIChatAdapter()
    if path == "/v1/responses":
        return OpenAIResponsesAdapter()
    return None
