"""SmartCrusher — intelligent JSON compression with value-aware grouping.

Improvements over the original:
1. **Value-aware grouping**: Items are grouped by both structure AND value
   similarity (via value fingerprints), preventing structurally-similar but
   semantically-different items from being collapsed.
2. **Value entropy analysis**: Before compressing a group, check if the
   compression is worth it. High entropy → keep items as-is.
3. **Nested object compression**: Recursively compress nested objects
   within item fields.
4. **Key name shortening**: Replace repeated key names in a summary with
   a compact ``_keys`` / ``_values`` matrix representation.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import copysign
from typing import Any

from ..analysis.query_relevance import distinguishing_query_terms, query_relevance
from ..analysis.tokenizer import count_tokens
from .adaptive_sizer import compute_optimal_k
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
    """Configuration for SmartCrusher."""

    max_items: int = 50
    adaptive_sizing: bool = False
    size_bias: float = 1.0
    protect_recent: int = 0
    min_group_size: int = 3
    # Field-level compression settings
    compress_varying_fields: bool = True
    max_varying_field_chars: int = 40
    max_varying_samples: int = 5
    # Value-aware grouping threshold — items with fingerprint distance
    # above this are placed in separate groups.
    value_fingerprint_max_distance: int = 3
    # Query-aware retention
    query_relevance_threshold: float = 0.3
    # Enable key name shortening in summaries (replaces repeated key names
    # with a compact _keys/_values matrix).
    key_shortening: bool = True
    # Enable nested object compression within item fields.
    nested_compression: bool = True


class SmartCrusher:
    """Compresses arrays of items with value-aware grouping and field-level dedup.

    Value-aware grouping:
    - Items are grouped by both structural fingerprint AND value fingerprint.
    - The value fingerprint captures the "shape" of values (hash of first N
      chars for strings, exact value for numbers/bools, structural fingerprint
      for nested objects).
    - This prevents grouping items that have the same keys but very different
      values (e.g. {"id": 1, "name": "foo"} and {"id": 2, "name": "bar"}).

    Key name shortening:
    - In summaries, repeated key names are replaced with a compact
      ``_keys`` / ``_values`` matrix representation, saving tokens.

    Nested compression:
    - Nested objects within item fields are recursively compressed.
    """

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
                crushed = self._crush_array(data, {}, query_terms or set(), model)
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

    def _crush_array(
        self, items: list, metadata: dict, query_terms: set[str] | None = None, model: str = "gpt-4o"
    ) -> list:
        """Compress an array of items."""
        if len(items) <= 1:
            return items
        if self.config.key_shortening and self.config.compress_varying_fields:
            return self._pack_ordered_templates(items, metadata, query_terms or set(), model)

        # Protect recent items (rolling window)
        protect_recent = metadata.get("protect_recent", self.config.protect_recent)
        recent = items[-protect_recent:] if protect_recent > 0 else []
        to_compress = items[:-protect_recent] if protect_recent > 0 else items

        # Query-aware retention
        relevant: list = []
        if query_terms:
            still_to_compress = []
            for item in to_compress:
                item_text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                if query_relevance(
                    item_text, query_terms
                ) >= self.config.query_relevance_threshold:
                    relevant.append(item)
                else:
                    still_to_compress.append(item)
            to_compress = still_to_compress

        # Value-aware grouping with cached fingerprints
        groups, item_fingerprints = self._find_value_aware_groups(to_compress)

        result = []
        undersized: list = []
        for group in groups:
            if len(group) < self.config.min_group_size:
                undersized.extend(group)
                continue

            # _summarize_group assumes dict items (key/value fields). Groups
            # of scalars or lists — e.g. a JSON array of strings or ints —
            # have nothing to summarize by field, so pass them through
            # untouched rather than crashing on `.items()`.
            if not all(isinstance(item, dict) for item in group):
                result.extend(group)
                continue

            if self.config.adaptive_sizing:
                serialized = [json.dumps(item, sort_keys=True) for item in group]
                k = compute_optimal_k(serialized, bias=self.config.size_bias)
                if k >= len(group) * 0.75:
                    result.extend(group)
                    continue

            # Skip entropy check for large groups — O(n²) is too expensive
            # and adaptive_sizing already decided to compress them.
            if len(group) > 50:
                result.append(self._summarize_group(group))
                continue

            # Value entropy check: don't compress if the group is too diverse
            entropy = self._compute_group_entropy(
                group, item_fingerprints.get(id(group), [])
            )
            if entropy > 0.7:
                result.extend(group)
                continue

            result.append(self._summarize_group(group))

        # Template grouping for items exact-value grouping could not
        # cluster: record arrays where every row carries a unique id.
        # Items share a template when they have identical structure; the
        # summary keeps constant fields once and stores varying fields as
        # a lossless per-row matrix (one row per item), so no value is
        # lost. Only done when key_shortening is on — without it the
        # summary would sample at most max_varying_samples values per
        # field and be lossy.
        if self.config.key_shortening and undersized:
            dict_items = [item for item in undersized if isinstance(item, dict)]
            non_dict = [item for item in undersized if not isinstance(item, dict)]
            for tgroup in self._find_template_groups(dict_items):
                if len(tgroup) < self.config.min_group_size:
                    result.extend(tgroup)
                    continue
                result.append(self._summarize_group(tgroup))
            result.extend(non_dict)
        else:
            result.extend(undersized)

        result.extend(relevant)
        result.extend(recent)
        return result

    def _pack_ordered_templates(
        self, items: list, metadata: dict, query_terms: set[str], model: str,
    ) -> list:
        """Lossless matrix factoring over contiguous, same-key record runs.

        Full values are retained, so diversity/entropy does not justify dropping
        records or skipping factoring. Reserved source keys bypass this encoding
        to avoid confusing application fields with matrix metadata.
        """
        reserved = {"_legroom_records", "_keys", "_values", "_compressed_summary", "_count", "_content", "_field_stats", "_varying_samples"}
        if any(isinstance(item, dict) and reserved.intersection(item) for item in items):
            return items
        protect_recent = max(0, metadata.get("protect_recent", self.config.protect_recent))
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

    # ------------------------------------------------------------------
    # Value-aware grouping
    # ------------------------------------------------------------------

    def _find_value_aware_groups(self, items: list) -> tuple[list[list], dict[int, list[str]]]:
        """Group items by both structural fingerprint AND value fingerprint.

        The structural fingerprint captures key names and types.
        The value fingerprint captures the "shape" of values to ensure
        items in a group are actually similar, not just structurally similar.

        Returns (groups, per-group fingerprints) so entropy computation
        can reuse the fingerprints instead of recomputing them.
        """
        groups: dict[str, list] = defaultdict(list)
        fingerprints: dict[int, list[str]] = {}
        for item in items:
            if isinstance(item, dict):
                struct_key = self._structural_key(item)
                value_key = self._value_fingerprint(item)
                group_id = id(groups[f"{struct_key}|{value_key}"])
                if group_id not in fingerprints:
                    fingerprints[group_id] = []
                fingerprints[group_id].append(value_key)
                groups[f"{struct_key}|{value_key}"].append(item)
            else:
                group_id = id(groups[str(type(item))])
                if group_id not in fingerprints:
                    fingerprints[group_id] = []
                fingerprints[group_id].append(str(type(item)))
                groups[str(type(item))].append(item)
        return list(groups.values()), fingerprints

    def _find_template_groups(self, items: list) -> list[list]:
        """Group dict items by structural key (record template).

        Unlike :meth:`_find_value_aware_groups`, this ignores per-row value
        differences: items that share a structure land in one template group
        even when every row carries a unique id. Summarizing such a group is
        lossless — the key-shortening matrix stores one row per item — so no
        per-row distinction is lost.
        """
        by_struct: dict[str, list] = defaultdict(list)
        for item in items:
            if isinstance(item, dict):
                by_struct[self._structural_key(item)].append(item)
        return list(by_struct.values())

    def _structural_key(self, item: dict) -> str:
        """Create a structural fingerprint for an item."""
        parts = []
        for key in sorted(item.keys()):
            val = item[key]
            parts.append(f"{key}:{type(val).__name__}")
        return "|".join(parts)

    def _value_fingerprint(self, item: dict) -> str:
        """Create a value-level fingerprint for an item.

        Captures the "shape" of values — not exact values, but enough to
        distinguish items with very different values from items with similar
        values. This prevents grouping items like
        {"id": 1, "name": "foo"} and {"id": 2, "name": "bar"}.
        """
        parts = []
        for key in sorted(item.keys()):
            val = item[key]
            parts.append(f"{key}:{self._value_fp_for(val)}")
        return "|".join(parts)

    def _value_fp_for(self, value: Any) -> str:
        """Value fingerprint for a single value."""
        if isinstance(value, str):
            # Hash the first 50 chars — captures the "shape" without
            # requiring exact match. Two strings that start differently
            # get different fingerprints.
            if len(value) <= 50:
                return f"str:{value}"
            return f"str:{value[:50]}"
        elif isinstance(value, (int, float)):
            # Numbers: use the exact value (or a bucketed version for floats)
            if isinstance(value, float):
                return f"num:{round(value, 2)}"
            return f"num:{value}"
        elif isinstance(value, bool):
            return f"bool:{value}"
        elif value is None:
            return "null"
        elif isinstance(value, dict):
            # Nested object: structural fingerprint of the nested object
            return f"obj:{self._structural_key(value)}"
        elif isinstance(value, list):
            # Array: length + structural fingerprint of first element
            first_fp = (
                self._value_fp_for(value[0]) if value else "empty"
            )
            return f"arr:{len(value)}:{first_fp}"
        else:
            return f"other:{str(value)[:30]}"

    # ------------------------------------------------------------------
    # Value entropy analysis
    # ------------------------------------------------------------------

    def _compute_group_entropy(
        self, group: list, cached_fingerprints: list[str] | None = None
    ) -> float:
        """Compute the entropy of a group of items.

        Returns a value in [0, 1] where 0 = all items identical,
        1 = all items completely different. Groups with entropy > 0.7
        are too diverse to compress safely.

        Uses a fast pre-filter (unique fingerprint count) before the
        expensive O(n²) pairwise distance computation.
        """
        if len(group) <= 1:
            return 0.0

        # Reuse cached fingerprints if available (avoids recomputation)
        if cached_fingerprints is None:
            cached_fingerprints = [self._value_fingerprint(item) for item in group]

        # Fast pre-filter: if all fingerprints are unique, entropy is
        # likely high — use a cheap heuristic to skip the O(n²) work.
        unique_fps = set(cached_fingerprints)
        if len(unique_fps) == len(cached_fingerprints):
            # All unique: quick check on fingerprint length variance.
            # If lengths are similar, items are likely structurally similar
            # but with different values → moderate entropy.
            fps = cached_fingerprints
            avg_len = sum(len(f) for f in fps) / len(fps)
            if avg_len > 0:
                length_variance = sum(
                    (len(f) - avg_len) ** 2 for f in fps
                ) / len(fps)
                normalized_var = length_variance / (avg_len ** 2)
                # High length variance → high entropy
                if normalized_var > 0.5:
                    return 0.8  # Skip pairwise, assume too diverse

        # Full pairwise distance computation
        total_distance = 0
        count = 0
        for i in range(len(cached_fingerprints)):
            for j in range(i + 1, len(cached_fingerprints)):
                dist = self._fingerprint_distance(
                    cached_fingerprints[i], cached_fingerprints[j]
                )
                total_distance += dist
                count += 1

        if count == 0:
            return 0.0

        avg_distance = total_distance / count
        # Normalize: distance of 0 = identical, distance of max = different
        # Max possible distance is roughly len(fingerprint) * 2
        max_dist = max(1, len(cached_fingerprints[0]) * 2)
        return min(avg_distance / max_dist, 1.0)

    def _fingerprint_distance(self, fp1: str, fp2: str) -> int:
        """Compute the edit distance between two value fingerprints."""
        # Simple character-level edit distance (Levenshtein)
        # Optimized: early exit if distance exceeds threshold
        n, m = len(fp1), len(fp2)
        if abs(n - m) > self.config.value_fingerprint_max_distance:
            return self.config.value_fingerprint_max_distance + 1

        # Use a simplified distance: count differing segments
        # This is faster than full Levenshtein and good enough
        parts1 = fp1.split("|")
        parts2 = fp2.split("|")
        distance = 0
        for p1, p2 in zip(parts1, parts2, strict=False):
            if p1 != p2:
                # Count character differences within the segment
                distance += self._segment_distance(p1, p2)
        return min(distance, self.config.value_fingerprint_max_distance + 1)

    def _segment_distance(self, s1: str, s2: str) -> int:
        """Approximate distance between two fingerprint segments."""
        if s1 == s2:
            return 0
        # Quick heuristic: different prefixes → high distance
        for i in range(min(len(s1), len(s2))):
            if s1[i] != s2[i]:
                return max(1, abs(len(s1) - len(s2)) + 1)
        return max(1, abs(len(s1) - len(s2)))

    # ------------------------------------------------------------------
    # Summary with key name shortening and nested compression
    # ------------------------------------------------------------------

    def _summarize_group(self, group: list) -> dict:
        """Create a summary of a group of similar items.

        Improvements:
        - Key name shortening: replaces repeated key names with a compact
          _keys / _values matrix representation.
        - Nested object compression: recursively compresses nested objects
          within item fields.
        """
        if not group:
            return {}

        varying = self._find_varying_fields(group)
        fixed_fields = {
            k: v for k, v in group[0].items() if k not in varying
        }

        # Matrix encoding retains all source values, including nested objects.
        # Avoid computing sampled field statistics that the matrix discards.
        if self.config.key_shortening and self.config.compress_varying_fields:
            summary = dict(fixed_fields)
            summary["_legroom_records"] = 2
            summary["_count"] = len(group)
            if varying:
                self._apply_key_shortening(summary, group, varying)
            return summary

        # Compress nested objects if enabled
        if self.config.nested_compression:
            fixed_fields = {
                k: self._compress_nested(v) for k, v in fixed_fields.items()
            }

        summary = dict(fixed_fields)

        # Build varying field summaries
        field_stats = {}
        compressed_varying = {}
        for vf in varying:
            stats = self._compute_field_stats(group, vf)
            field_stats[vf] = stats

            seen: dict[str, Any] = {}
            for item in group:
                if isinstance(item, dict) and vf in item:
                    raw = item[vf]
                    dedup_key = (
                        json.dumps(raw, sort_keys=True)
                        if isinstance(raw, (dict, list))
                        else str(raw)
                    )
                    if dedup_key not in seen and len(seen) < self.config.max_varying_samples:
                        seen[dedup_key] = self._compress_field_value(raw, vf, len(group))
            compressed_varying[vf] = list(seen.values())

        summary["_compressed_summary"] = (
            f"{len(group)} structurally similar items "
            f"({len(varying)} varying fields)"
        )

        if self.config.compress_varying_fields and varying:
            summary["_field_stats"] = field_stats
            summary["_varying_samples"] = compressed_varying

            # Key name shortening: replace repeated key names with
            # a compact matrix representation
            if self.config.key_shortening and len(group) >= 3:
                self._apply_key_shortening(summary, group, varying)
        else:
            summary["_content"] = json.dumps(group[0])

        return summary

    def _apply_key_shortening(
        self,
        summary: dict,
        group: list,
        varying_fields: list[str],
    ) -> None:
        """Replace repeated key names with a compact _keys / _values matrix.

        For a group of N items with M varying fields, the original
        representation repeats key names N times. The shortened version
        stores key names once and values as a matrix.

        Example:
            Before: {"status": "active", "id": 1, "name": "foo"}
                    {"status": "active", "id": 2, "name": "bar"}
                    {"status": "active", "id": 3, "name": "baz"}
            After:  {"status": "active", "_keys": ["id", "name"],
                    "_values": [[1, "foo"], [2, "bar"], [3, "baz"]]}
        """
        # Collect all varying field names
        keys = list(varying_fields)

        # Build value matrix: each row is one item's values for the varying fields
        values = []
        for item in group:
            row = []
            for key in keys:
                if isinstance(item, dict) and key in item:
                    row.append(item[key])
                else:
                    row.append(None)
            values.append(row)

        summary["_keys"] = keys
        summary["_values"] = values

        # Remove the verbose _varying_samples and _field_stats since
        # the matrix representation is more compact
        summary.pop("_varying_samples", None)
        summary.pop("_field_stats", None)

    def _compress_nested(self, value: Any) -> Any:
        """Recursively compress nested objects within field values.

        For nested dicts/lists, replaces them with a compact representation
        that captures the structure without full serialization.
        """
        if isinstance(value, dict):
            if len(value) > 5:
                # Large nested object — replace with summary
                return {
                    "_nested": True,
                    "type": "dict",
                    "keys_count": len(value),
                    "keys": list(value.keys())[:10],  # Top 10 keys
                    "summary": f"{len(value)} keys",
                }
            # Small nested object — recurse into values
            return {k: self._compress_nested(v) for k, v in value.items()}
        elif isinstance(value, list):
            if len(value) > 10:
                # Large nested array — replace with summary
                first_sample = (
                    self._compress_nested(value[0]) if value else None
                )
                return {
                    "_nested": True,
                    "type": "list",
                    "length": len(value),
                    "first_sample": first_sample,
                    "summary": f"{len(value)} elements",
                }
            # Small nested array — recurse into elements
            return [self._compress_nested(v) for v in value]
        return value

    # ------------------------------------------------------------------
    # Field-level compression (unchanged from original)
    # ------------------------------------------------------------------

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

    def _compute_field_stats(
        self, group: list, field_name: str
    ) -> dict[str, Any]:
        """Compute statistics for a varying field across a group."""
        values = []
        for item in group:
            if isinstance(item, dict) and field_name in item:
                values.append(item[field_name])

        if not values:
            return {"type": "missing"}

        unique_values: set[str] = set()
        for v in values:
            unique_values.add(json.dumps(v, sort_keys=True))

        n = len(values)
        unique_count = len(unique_values)

        # Number stats
        numbers = [v for v in values if isinstance(v, (int, float))]
        if numbers:
            return {
                "type": "number",
                "count": n,
                "unique": unique_count,
                "min": min(numbers),
                "max": max(numbers),
                "avg": round(sum(numbers) / n, 3),
            }

        # Bool stats
        bools = [v for v in values if isinstance(v, bool)]
        if bools:
            return {
                "type": "bool",
                "count": n,
                "true_count": sum(1 for v in bools if v),
                "false_count": n - sum(1 for v in bools if v),
                "unique": unique_count,
            }

        # String stats
        strings = [v for v in values if isinstance(v, str)]
        if strings:
            avg_len = sum(len(s) for s in strings) / len(strings)
            samples: list[str] = []
            seen: set[str] = set()
            for s in strings:
                if s not in seen and len(samples) < 2:
                    seen.add(s)
                    samples.append(s)
            return {
                "type": "string",
                "count": n,
                "unique": unique_count,
                "avg_len": round(avg_len),
                "sample": samples[0] if samples else None,
            }

        # Complex (dict/list)
        return {
            "type": "complex",
            "count": n,
            "unique": unique_count,
            "sample_keys": (
                list(values[0].keys()) if isinstance(values[0], dict) else None
            ),
        }

    def _compress_field_value(
        self, value: Any, field_name: str, group_size: int
    ) -> Any:
        """Compress a single varying field value."""
        if isinstance(value, str):
            max_chars = self.config.max_varying_field_chars
            if len(value) > max_chars:
                return (
                    f"{value[:max_chars // 2]}..."
                    f"{value[-max_chars // 3:]}"
                )
            return value
        elif isinstance(value, (int, float, bool)):
            return value
        elif isinstance(value, (dict, list)):
            return {
                "_truncated": True,
                "type": "dict" if isinstance(value, dict) else "list",
                "keys_count": len(value),
                "summary": f"{group_size} items with {len(value)} keys/elements",
            }
        elif value is None:
            return None
        else:
            return str(value)


def expand_records(
    content: str, *, max_records: int = 100_000, max_output_chars: int = 16 * 1024 * 1024,
) -> str:
    """Restore versioned lossless record matrices to a JSON array.

    Literal array members and nested values stay literal. Untagged content,
    including legacy lossy summaries, passes through. Expansion is bounded by
    record count and canonical serialized characters before materialization.
    """
    if max_records <= 0 or max_output_chars <= 0:
        raise ValueError("record expansion limits must be positive")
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
        if type(version) is not int or version not in {1, 2}:
            raise ValueError("unsupported record encoding version")
        if version == 1:
            summary = item.get("_compressed_summary")
            match = re.fullmatch(r"(\d+) structurally similar items \((\d+) varying fields\)", summary) if isinstance(summary, str) else None
            if match is None:
                raise ValueError("invalid record summary")
            count, width = map(int, match.groups())
        else:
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
            if ((version == 1 and "_count" in item) or not isinstance(keys, list) or not isinstance(values, list)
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
