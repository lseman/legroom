"""Lossless JSON record factoring and bounded matrix expansion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import copysign
from typing import Any

from ..analysis.query_relevance import distinguishing_query_terms, query_relevance
from ..analysis.tokenizer import count_tokens
from ._expansion import validate_limits
from .compressor_registry import CompressOutput


def _same_record_value(left: Any, right: Any) -> bool:
    """Compare parsed JSON values without reserializing repeated constants."""
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and left == 0 and right == 0:
        return copysign(1.0, left) == copysign(1.0, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_record_value(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_record_value(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _exact_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate object keys cannot be factored losslessly")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"nonstandard JSON constant: {value}")


def _exact_json_float(value: str) -> float:
    parsed = float(value)
    # JSON may contain more decimal precision/range than a Python float can
    # reserialize. Preserve the original document instead of rounding evidence.
    try:
        exact = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("decimal exponent is outside supported range") from exc
    if exact != Decimal(str(parsed)):
        raise ValueError("decimal value cannot round-trip through float serialization")
    return parsed


@dataclass
class SmartCrusherConfig:
    """Controls for lossless, ordered JSON record factoring."""

    protect_recent: int = 0
    min_group_size: int = 3
    query_relevance_threshold: float = 0.3


class SmartCrusher:
    """Factor contiguous record groups without dropping or rewriting values."""

    def __init__(self, config: SmartCrusherConfig | None = None) -> None:
        self.config = config or SmartCrusherConfig()


    def compress(
        self,
        content: str,
        source_hint: str = "unknown",
        model: str = "gpt-4o",
        query_terms: set[str] | None = None,
    ) -> CompressOutput:
        """Compress JSON content."""
        try:
            data = json.loads(content, object_pairs_hook=_exact_json_object, parse_float=_exact_json_float, parse_constant=_reject_json_constant)
            if isinstance(data, list):
                tokens_before = count_tokens(content, model)
                crushed = self._pack_ordered_templates(data, query_terms or set(), model)
                compressed = json.dumps(crushed, ensure_ascii=False, separators=(",", ":"))
                tokens_after = count_tokens(compressed, model)
                # Do not hold a serialized source copy while selecting matrices.
                baseline = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                baseline.encode("utf-8")  # Invalid Unicode remains a source-preserving no-op.
                baseline_tokens = count_tokens(baseline, model)
                # Never inflate: if crushing did not beat the compact
                # baseline, fall back to it (whitespace canonicalization
                # may still save tokens).
                if tokens_after >= baseline_tokens:
                    compressed, tokens_after = baseline, baseline_tokens
                if tokens_after > tokens_before:
                    compressed, tokens_after = content, tokens_before
                return CompressOutput(
                    compressed=compressed,
                    original_token_count=tokens_before,
                    compressed_token_count=tokens_after,
                    strategy="smart_crusher",
                )
        except (json.JSONDecodeError, ValueError, UnicodeError):
            pass
        return CompressOutput(
            compressed=content,
            original_token_count=count_tokens(content, model),
            compressed_token_count=count_tokens(content, model),
            strategy="smart_crusher",
        )


    def _pack_ordered_templates(
        self, items: list, query_terms: set[str], model: str,
    ) -> list:
        """Lossless matrix factoring over contiguous, same-key record runs.

        Full values are retained, so diversity/entropy does not justify dropping
        records or skipping factoring. Reserved source keys bypass this encoding
        to avoid confusing application fields with matrix metadata.
        """
        reserved = {"_legroom_records", "_keys", "_values", "_compressed_summary", "_count", "_content", "_field_stats", "_varying_samples"}
        if any(isinstance(item, dict) and reserved.intersection(item) for item in items):
            return items
        protect_recent = max(0, self.config.protect_recent)
        protected_from = len(items) - protect_recent
        eligible = {index for index, item in enumerate(items)
                    if isinstance(item, dict) and index < protected_from}
        relevant_indices: set[int] = set()
        if query_terms:
            texts = {index: json.dumps(items[index], ensure_ascii=False) for index in eligible}
            evidence_terms = distinguishing_query_terms(list(texts.values()), query_terms)
            relevant_indices = {index for index, text in texts.items() if query_relevance(
                text, evidence_terms,
            ) >= self.config.query_relevance_threshold}
        # A document-wide question does not distinguish any particular row.
        # All values and relationships still survive matrix factoring; pinning
        # every row verbatim would prevent even this lossless representation.
        if relevant_indices == eligible:
            relevant_indices.clear()
        result: list = []
        group: list[dict] = []
        keys: set[str] | None = None

        def flush() -> None:
            if len(group) >= self.config.min_group_size:
                candidate = self._summarize_group(group)
                encoded = json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))
                original = json.dumps(group, ensure_ascii=False, separators=(",", ":"))
                if count_tokens(encoded, model) < count_tokens(original, model):
                    result.append(candidate)
                else:
                    result.extend(group)
            else:
                result.extend(group)
            group.clear()

        for index, item in enumerate(items):
            if not isinstance(item, dict) or index >= protected_from or index in relevant_indices:
                flush()
                keys = None
                result.append(item)
                continue
            item_keys = set(item)
            if item_keys != keys:
                flush()
                keys = item_keys
            group.append(item)
        flush()
        return result


    def _summarize_group(self, group: list[dict]) -> dict:
        varying = self._find_varying_fields(group)
        summary = {key: value for key, value in group[0].items() if key not in varying}
        summary["_legroom_records"] = 2
        summary["_count"] = len(group)
        if varying:
            summary["_keys"] = varying
            summary["_values"] = [[item[key] for key in varying] for item in group]
        return summary

    def _find_varying_fields(self, items: list) -> list[str]:
        """Find which fields vary across a group."""
        if not items or not all(isinstance(i, dict) for i in items):
            return []

        # First-seen order is deterministic and matches the source schema.
        all_keys = dict.fromkeys(key for item in items for key in item)

        varying = []
        for key in all_keys:
            values = (item[key] for item in items if key in item)
            first = next(values)
            if any(not _same_record_value(first, value) for value in values):
                varying.append(key)

        return varying



def expand_records(
    content: str, *, max_records: int = 100_000, max_output_chars: int = 16 * 1024 * 1024,
) -> str:
    """Restore version-2 lossless record matrices to a JSON array.

    Literal array members and nested values stay literal. Untagged content,
    including legacy lossy summaries, passes through. Expansion is bounded by
    record count and canonical serialized characters before materialization.
    """
    validate_limits(max_records=max_records, max_output_chars=max_output_chars)
    try:
        data = json.loads(content)
    except ValueError:
        return content
    if not isinstance(data, list) or not any(
        isinstance(item, dict) and "_legroom_records" in item for item in data
    ):
        return content
    # Avoid silently rounding precision-sensitive literal members or accepting
    # duplicate keys while expanding an otherwise valid matrix.
    data = json.loads(content, object_pairs_hook=_exact_json_object, parse_float=_exact_json_float, parse_constant=_reject_json_constant)
    metadata = {"_legroom_records", "_compressed_summary", "_keys", "_values", "_count"}
    restored: list[Any] = []
    size = 2  # Surrounding array brackets.

    def append_records(records: list[Any], *, repeat: int = 1) -> None:
        nonlocal size
        count = len(records) * repeat
        if len(restored) + count > max_records:
            raise ValueError("expanded records exceed record limit")
        added = sum(len(json.dumps(record, ensure_ascii=False, separators=(",", ":"))) for record in records) * repeat
        size += added + count - (1 if not restored and count else 0)
        if size > max_output_chars:
            raise ValueError("expanded records exceed character limit")
        for _ in range(repeat):
            restored.extend(records)

    for item in data:
        if not isinstance(item, dict) or "_legroom_records" not in item:
            append_records([item])
            continue
        version = item["_legroom_records"]
        if type(version) is not int or version != 2:
            raise ValueError("unsupported record encoding version")
        if "_compressed_summary" in item:
            raise ValueError("version 2 records do not use prose summaries")
        if "_values" in item or "_keys" in item:
            if not isinstance(item.get("_values"), list) or not isinstance(item.get("_keys"), list):
                raise ValueError("invalid record matrix shape")
            count, width = item.get("_count", 0), len(item["_keys"])
        else:
            count, width = item.get("_count", 0), 0
        if type(count) is not int or count < 1 or len(restored) + count > max_records:
            raise ValueError("expanded records exceed record limit")
        fixed = {key: value for key, value in item.items() if key not in metadata}
        if {"_field_stats", "_varying_samples", "_content"}.intersection(fixed):
            raise ValueError("lossy summaries cannot be expanded as exact records")
        if "_values" in item or "_keys" in item:
            keys, values = item.get("_keys"), item.get("_values")
            if (not isinstance(keys, list) or not isinstance(values, list)
                    or len(keys) != width or len(values) != count
                    or not all(isinstance(key, str) for key in keys)):
                raise ValueError("invalid record matrix shape")
            if len(set(keys)) != len(keys) or set(keys).intersection(fixed) or set(keys).intersection(metadata):
                raise ValueError("record matrix keys overlap or repeat")
            for row in values:
                if not isinstance(row, list) or len(row) != len(keys):
                    raise ValueError("invalid record matrix row width")
                append_records([{**fixed, **dict(zip(keys, row, strict=True))}])
        else:
            if width != 0 or type(item.get("_count")) is not int or item["_count"] != count:
                raise ValueError("invalid repeated record count")
            append_records([fixed], repeat=count)
    return json.dumps(restored, ensure_ascii=False, separators=(",", ":"))
