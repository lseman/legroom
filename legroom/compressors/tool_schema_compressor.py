"""Tool schema compression -- deduplicate and compress tool definitions.

Tool schemas (function definitions, tool lists) are often 10-50 KB and
repeated verbatim in every request. This module identifies tool schemas
in message content, deduplicates identical schemas across messages, and
replaces repeated occurrences with compact references.

Pipeline::

    from legroom.compressors.tool_schema_compressor import (
        ToolSchemaCompressor,
    )

    compressor = ToolSchemaCompressor()
    messages, meta = compressor.compress_messages(messages)

The compressor works in two passes:
  1. Extract -- detect tool schemas in message content and assign
     canonical IDs to each unique schema.
  2. Replace -- in messages beyond the first occurrence, replace the
     schema text with a compact reference like ``[tool: calc_temperature]``.

A ``# LEGROOM TOOLS`` header is injected into the first system message
so the downstream model still sees the full tool definitions.

This is semantically lossless: the model receives the same tools,
just with a more compact representation.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..analysis.tokenizer import count_tokens

logger = logging.getLogger(__name__)

# Regex patterns for common tool-schema formats in message text.
_OPENAI_TOOLS_RE = re.compile(
    r'\{"tools"\s*:\s*\[.*?\]\s*\}',
    re.DOTALL,
)
_TOOL_ARRAY_RE = re.compile(
    r'\[\s*\{\s*"name"\s*:',
    re.DOTALL,
)


def _normalize_tool_json(text: str) -> str:
    """Parse and re-serialize JSON to normalize whitespace and key order."""
    with contextlib.suppress(json.JSONDecodeError, ValueError):
        parsed = json.loads(text)
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return text


@dataclass
class ToolSchemaCompressResult:
    """Result from tool schema compression."""

    messages: list[dict[str, Any]]
    original_tool_tokens: int = 0
    compressed_tool_tokens: int = 0
    schemas_extracted: int = 0
    schemas_deduplicated: int = 0
    references_created: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def tokens_saved(self) -> int:
        return self.original_tool_tokens - self.compressed_tool_tokens

    @property
    def compression_ratio(self) -> float:
        if self.original_tool_tokens == 0:
            return 0.0
        return self.compressed_tool_tokens / self.original_tool_tokens


class ToolSchemaCompressor:
    """Compresses tool schemas in messages by deduplication and reference injection.

    Operates in three stages:
    1. Scans all messages for tool schema content
    2. Builds a canonical ID map (hash -> schema)
    3. Replaces repeated occurrences with compact references
    """

    def __init__(self, min_schema_tokens: int = 200) -> None:
        """
        Args:
            min_schema_tokens: Only process schemas larger than this
                threshold (small schemas are not worth the overhead).
        """
        self.min_schema_tokens = min_schema_tokens

    @staticmethod
    def has_candidates(messages: list[dict[str, Any]]) -> bool:
        """Both supported schema patterns require an array and a literal key."""
        for message in messages:
            text = message.get("content")
            if (isinstance(text, str) and len(text) >= 100 and "[" in text
                    and ('"tools"' in text or '"name"' in text)):
                return True
        return False

    def compress_messages(
        self,
        messages: list[dict[str, Any]],
        model: str = "gpt-4o",
    ) -> tuple[list[dict[str, Any]], ToolSchemaCompressResult]:
        """Compress tool schemas in a message list.

        Args:
            messages: Message list (may contain tool schemas in any message).
            model: Model name for token counting.

        Returns:
            Tuple of (compressed messages, result metadata).
        """
        # Pass 1: extract all tool schemas and build canonical map
        all_schemas: list[tuple[str, str, int]] = []  # (source_hint, schema_text, msg_index)
        total_tokens = 0

        for idx, msg in enumerate(messages):
            content = msg.get("content", "")
            if not isinstance(content, str) or len(content) < 100:
                continue
            extracted = self._extract_schemas(content, idx)
            all_schemas.extend(extracted)
            total_tokens += sum(
                count_tokens(schema_text, model) for _, schema_text, _ in extracted
            )

        if not all_schemas:
            return messages, ToolSchemaCompressResult(messages=messages)

        # Pass 2: deduplicate schemas
        unique_schemas: dict[str, list[dict[str, Any]]] = {}
        for _, schema_text, _ in all_schemas:
            normalized = _normalize_tool_json(schema_text)
            if normalized not in unique_schemas:
                with contextlib.suppress(json.JSONDecodeError, ValueError):
                    parsed = json.loads(normalized)
                    if isinstance(parsed, dict) and "tools" in parsed:
                        unique_schemas[normalized] = parsed["tools"]
                    elif isinstance(parsed, list):
                        unique_schemas[normalized] = parsed
                    else:
                        unique_schemas[normalized] = [parsed]

        if not unique_schemas:
            return messages, ToolSchemaCompressResult(messages=messages)

        # Pass 3: assign compact IDs based on first tool name
        schema_id_map: dict[str, str] = {}
        for normalized in unique_schemas:
            tools = unique_schemas[normalized]
            first_name = "tool"
            if tools and isinstance(tools[0], dict):
                first_name = tools[0].get("name", "tool")
            first_name = re.sub(r"[^a-zA-Z0-9_]", "_", first_name)[:32]
            schema_id_map[normalized] = f"tool:{first_name}"

        # Pass 4: replace repeated schemas with references
        compressed_messages = list(messages)
        total_refs = 0
        duplicates_removed = 0
        seen_schemas: set[str] = set()

        for idx, msg in enumerate(compressed_messages):
            content = msg.get("content", "")
            if not isinstance(content, str):
                continue

            new_content = content

            for match in _OPENAI_TOOLS_RE.finditer(content):
                schema_text = match.group(0)
                normalized = _normalize_tool_json(schema_text)
                if normalized not in schema_id_map:
                    continue

                ref_id = schema_id_map[normalized]
                if normalized in seen_schemas:
                    ref_str = f"[{ref_id}]"
                    new_content = new_content.replace(schema_text, ref_str, 1)
                    total_refs += 1
                    duplicates_removed += 1
                else:
                    seen_schemas.add(normalized)

            # Check for standalone tool arrays
            for match in _TOOL_ARRAY_RE.finditer(content):
                start = match.start()
                # Extract the full array by finding matching brackets
                bracket_count = 0
                end = start
                for ci in range(start, len(content)):
                    if content[ci] == "[":
                        bracket_count += 1
                    elif content[ci] == "]":
                        bracket_count -= 1
                        if bracket_count == 0:
                            end = ci + 1
                            break

                if end > start:
                    full_match = content[start:end]
                    normalized = _normalize_tool_json(full_match)
                    if normalized in schema_id_map and normalized not in seen_schemas:
                        ref_id = schema_id_map[normalized]
                        ref_str = f"[{ref_id}]"
                        new_content = new_content.replace(full_match, ref_str, 1)
                        total_refs += 1
                        seen_schemas.add(normalized)

            compressed_messages[idx]["content"] = new_content

        # Pass 5: inject consolidated tool header into first system message
        self._inject_tool_header(compressed_messages, unique_schemas, schema_id_map)

        # Calculate compressed token count
        compressed_tokens = sum(
            count_tokens(msg.get("content", ""), model) for msg in compressed_messages
        )

        return compressed_messages, ToolSchemaCompressResult(
            messages=compressed_messages,
            original_tool_tokens=total_tokens,
            compressed_tool_tokens=compressed_tokens,
            schemas_extracted=len(all_schemas),
            schemas_deduplicated=duplicates_removed,
            references_created=total_refs,
        )

    def _extract_schemas(
        self,
        content: str,
        msg_index: int,
    ) -> list[tuple[str, str, int]]:
        """Extract tool schemas from message content."""
        results: list[tuple[str, str, int]] = []

        for match in _OPENAI_TOOLS_RE.finditer(content):
            schema_text = match.group(0)
            if count_tokens(schema_text, "gpt-4o") >= self.min_schema_tokens:
                results.append(("openai_tools", schema_text, msg_index))

        for match in _TOOL_ARRAY_RE.finditer(content):
            start = match.start()
            bracket_count = 0
            end = start
            for ci in range(start, len(content)):
                if content[ci] == "[":
                    bracket_count += 1
                elif content[ci] == "]":
                    bracket_count -= 1
                    if bracket_count == 0:
                        end = ci + 1
                        break

            if end > start:
                full_match = content[start:end]
                if count_tokens(full_match, "gpt-4o") >= self.min_schema_tokens:
                    results.append(("tool_array", full_match, msg_index))

        return results

    def _inject_tool_header(
        self,
        messages: list[dict[str, Any]],
        unique_schemas: dict[str, list[dict[str, Any]]],
        schema_id_map: dict[str, str],
    ) -> None:
        """Inject a consolidated tool header into the first system message."""
        system_idx = None
        for idx, msg in enumerate(messages):
            if msg.get("role") == "system":
                system_idx = idx
                break

        if system_idx is None:
            messages.insert(0, {"role": "system", "content": ""})
            system_idx = 0

        current = messages[system_idx].get("content", "")
        existing_header = "# LEGROOM TOOLS" in current
        if existing_header:
            return

        lines = ["# LEGROOM TOOLS"]
        for normalized, tools in unique_schemas.items():
            ref_id = schema_id_map[normalized]
            lines.append(f"## [{ref_id}]")
            for tool in tools:
                if isinstance(tool, dict):
                    lines.append(json.dumps(tool, indent=2, ensure_ascii=False))
                    lines.append("---")
            lines.append("")

        header = "\n".join(lines)
        messages[system_idx]["content"] = header + "\n" + current
