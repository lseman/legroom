"""JSON decoding for request and subprocess boundaries."""

from __future__ import annotations

import json
import math
import re
from typing import Any


class InvalidJSONValue(ValueError):
    """Syntactically valid input with ambiguous keys or unsupported numbers."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidJSONValue(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise InvalidJSONValue(f"nonstandard JSON constant: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise InvalidJSONValue("JSON number exceeds finite floating-point range")
    return number


def strict_loads(raw: str | bytes) -> Any:
    """Reject duplicate keys, nonstandard constants and floating-point overflow."""
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant,
                      parse_float=_finite_float)


def parse_tool_arguments(raw: Any) -> Any:
    """Ignore malformed or ambiguous tool calls during best-effort inspection."""
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, TypeError, RecursionError):
        return None


_SURROGATE_CODEPOINT = re.compile(r"[\ud800-\udfff]")


def load_conversation_json(raw: str) -> Any:
    """Decode strict JSON and reject unpaired surrogates before UTF-8 processing."""
    document = strict_loads(raw)
    pending = [document]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            if _SURROGATE_CODEPOINT.search(value):
                raise json.JSONDecodeError("unpaired Unicode surrogate", "", 0)
        elif isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return document


def load_tagged_object(content: str, tag: str) -> dict[str, Any] | None:
    """Validate packed objects without imposing JSON rules on plain input."""
    try:
        data = strict_loads(content)
    except InvalidJSONValue:
        # Only inspect the tag on this fallback path. Never decode from
        # the ambiguous object, and preserve untagged input verbatim.
        try:
            candidate = json.loads(content)
        except ValueError:
            return None
        if isinstance(candidate, dict) and tag in candidate:
            raise
        return None
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) and tag in data else None
