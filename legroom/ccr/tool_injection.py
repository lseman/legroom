"""CCR tool injection — injects retrieval tool and instructions into LLM requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .marker_resolution import parse_markers


def create_ccr_tool_definition(provider: str = "openai") -> dict[str, Any]:
    """Create the CCR retrieval tool definition.

    The proxy's upstream target speaks the OpenAI chat-completions wire
    format (see LEGROOM_TARGET_URL / finish_reason handling in
    proxy_server.py), so the tool must be shaped as an OpenAI "function"
    tool — a top-level Anthropic-shaped {name, input_schema} tool is
    silently unusable to an OpenAI-compatible model and the model falls
    back to describing the call in plain text instead of a real tool call.
    """
    parameters = {
        "type": "object",
        "properties": {
            "hash": {
                "type": "string",
                "description": "The hash key of the compressed content to retrieve.",
            },
        },
        "required": ["hash"],
    }
    if provider == "anthropic":
        return {
            "name": "ccr_retrieve",
            "description": "Retrieve original content for a compressed output using its hash.",
            "input_schema": parameters,
        }
    return {
        "type": "function",
        "function": {
            "name": "ccr_retrieve",
            "description": "Retrieve original content for a compressed output using its hash.",
            "parameters": parameters,
        },
    }


def create_system_instructions(hash_list: list[str]) -> str:
    """Create system instructions about compressed content."""
    hash_str = ", ".join(f"`{h}`" for h in hash_list[:10])
    more = "" if len(hash_list) <= 10 else f" (and {len(hash_list) - 10} more)"
    return f"""Some tool outputs have been compressed to reduce context size. If you need
the full uncompressed data, you can retrieve it using the `ccr_retrieve` tool.

**How to retrieve:**
- Call `ccr_retrieve(hash="<hash>")` to get the full original content back

**Available hashes:** {hash_str}{more}

Look for markers like `[N items compressed. hash=abc123]` or `<<ccr:abc123>>`
in tool results to find the hash for each compressed output.
"""


@dataclass
class CCRToolInjector:
    """Manages CCR tool injection into LLM requests."""

    provider: str = "openai"
    inject_tool: bool = True
    _inject_system_instructions: bool = True

    _detected_hashes: list[str] = field(default_factory=list, repr=False)

    @property
    def has_compressed_content(self) -> bool:
        return len(self._detected_hashes) > 0

    @property
    def detected_hashes(self) -> list[str]:
        return list(self._detected_hashes)

    def scan_for_markers(self, messages: list[dict[str, Any]], *, store: Any | None = None) -> list[str]:
        """Scan messages for compression markers and extract hashes."""
        self._detected_hashes = []
        seen: set[str] = set()

        for message in messages:
            if message.get("type") == "function_call_output" and isinstance(message.get("output"), str):
                self._scan_text(message["output"], seen)
            content = message.get("content", "")

            if isinstance(content, str):
                self._scan_text(content, seen)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        btype = block.get("type", "")
                        if isinstance(btype, str) and btype in {"text", "input_text", "output_text"}:
                            self._scan_text(block.get("text", ""), seen)
                        elif btype == "tool_result":
                            tool_content = block.get("content", "")
                            if isinstance(tool_content, str):
                                self._scan_text(tool_content, seen)
                            elif isinstance(tool_content, list):
                                for part in tool_content:
                                    if isinstance(part, dict) and isinstance(part.get("type"), str) and part["type"] in {"text", "input_text", "output_text"}:
                                        self._scan_text(part.get("text", ""), seen)
            elif isinstance(content, dict):
                for value in content.values():
                    if isinstance(value, str):
                        self._scan_text(value, seen)

            parts = message.get("parts")
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict) and "text" in part:
                        self._scan_text(part["text"], seen)

        if store is not None:
            self._detected_hashes = [key for key in self._detected_hashes if store.retrieve(key) is not None]
        return list(self._detected_hashes)

    def _scan_text(self, text: str, seen: set[str]) -> None:
        """Scan text for compression markers."""
        if not isinstance(text, str):
            return
        for hash_key in parse_markers(text):
            if hash_key not in seen:
                seen.add(hash_key)
                self._detected_hashes.append(hash_key)

    def inject_tool_definition(self, tools: list[dict] | None) -> list[dict]:
        """Inject the CCR retrieval tool into the tools array."""
        if not self.inject_tool:
            return tools or []
        tools = list(tools or [])
        tool_def = create_ccr_tool_definition(self.provider)
        existing_names = {
            t.get("function", {}).get("name")
            if isinstance(t, dict) and "function" in t
            else t.get("name")
            for t in tools
            if isinstance(t, dict)
        }
        if "ccr_retrieve" not in existing_names:
            tools.append(tool_def)
        return tools

    def inject_system_instructions(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Inject CCR instructions into the system message."""
        if not self._inject_system_instructions or not self.has_compressed_content:
            return messages

        instructions = create_system_instructions(self.detected_hashes)

        # Keep caller-owned policy content and provider blocks exact. A
        # dedicated message also avoids mutating inputs behind phase validation.
        if any(msg.get("role") == "system" and msg.get("content") == instructions for msg in messages):
            return messages
        return [{"role": "system", "content": instructions}, *messages]

    def process_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict] | None]:
        """Process a request: scan for markers, inject tool + instructions."""
        self.scan_for_markers(messages)
        if self.has_compressed_content:
            if self.inject_tool:
                tools = self.inject_tool_definition(tools)
            messages = self.inject_system_instructions(messages)
        return messages, tools
