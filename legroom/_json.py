"""JSON decoding for request and subprocess boundaries."""

from __future__ import annotations

import json
import math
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
