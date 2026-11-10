"""Reproducible quality, cost, latency, and memory evaluation for Legroom."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import statistics
import time
import tracemalloc
import unicodedata
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from math import copysign
from pathlib import Path
from typing import Any, Literal, Protocol

from ..runtime.compress import compress
from ..runtime.config import CompressConfig
from ..runtime.risk_policy import RiskPolicy
from .provenance import callable_metadata, evaluation_provenance
from .query_relevance import has_query_evidence
from .replay_summary import PairedReplaySummary, summarize_model_replays
from .tokenizer import count_tokens_messages

Messages = list[dict[str, Any]]
Strategy = Callable[[Messages, str], Messages]
EvidenceKind = Literal["unknown", "heuristic", "model_graded", "task_verified"]
_EVIDENCE_RANK = {"unknown": -1, "heuristic": 0, "model_graded": 1, "task_verified": 2}


@dataclass(frozen=True)
class QualityEvidence:
    """Typed provenance for a quality score.

    A numeric score without its provenance is easy to overinterpret.  Evidence
    explicitly distinguishes cheap retention heuristics from model grading and
    executable downstream task verification.
    """

    kind: EvidenceKind
    score: float | None
    passed: bool | None
    details: dict[str, Any]

    def __post_init__(self) -> None:
        if self.kind not in {"unknown", "heuristic", "model_graded", "task_verified"}:
            raise ValueError("unsupported quality evidence kind")
        if self.score is not None and (
            isinstance(self.score, bool) or not isinstance(self.score, (int, float)) or not 0 <= self.score <= 1
        ):
            raise ValueError("quality evidence score must be numeric and between 0 and 1")
        if self.passed is not None and not isinstance(self.passed, bool):
            raise ValueError("quality evidence passed must be boolean or None")
        if not isinstance(self.details, dict):
            raise ValueError("quality evidence details must be an object")
        if self.kind == "unknown" and (self.score is not None or self.passed is not None):
            raise ValueError("unknown quality evidence cannot claim a score or outcome")


@dataclass(frozen=True)
class TaskEvaluation:
    score: float
    passed: bool
    details: dict[str, Any]
    evidence_kind: EvidenceKind = "task_verified"

    def __post_init__(self) -> None:
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)) or not 0 <= self.score <= 1:
            raise ValueError("task evaluation score must be numeric and between 0 and 1")
        if not isinstance(self.passed, bool):
            raise ValueError("task evaluation passed must be boolean")
        if not isinstance(self.details, dict):
            raise ValueError("task evaluation details must be an object")
        if self.evidence_kind not in {"unknown", "heuristic", "model_graded", "task_verified"}:
            raise ValueError("unsupported task evaluation evidence kind")
        if self.evidence_kind == "unknown":
            raise ValueError("a scored task evaluation cannot have unknown evidence")

    @property
    def evidence(self) -> QualityEvidence:
        return QualityEvidence(
            self.evidence_kind, self.score, self.passed, dict(self.details)
        )


class TaskEvaluator(Protocol):
    """Seam for executable downstream task evaluation."""

    def evaluate(self, fixture: Fixture, output: Messages) -> TaskEvaluation: ...


def _keyword_text(value: Any) -> str:
    """Preserve lexical boundaries instead of matching JSON escape spellings."""
    parts: list[str] = []
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        else:
            parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(parts)


class ExpectedTermsEvaluator:
    def evaluate(self, fixture: Fixture, output: Messages) -> TaskEvaluation:
        context = list(output)
        query_excluded = False
        current = next((message for message in reversed(fixture.messages) if message.get("role") == "user"), None)
        if current is not None:
            for index in range(len(context) - 1, -1, -1):
                if not _same_json_values(current, context[index]):
                    continue
                message = dict(context[index])
                content = message.get("content")
                if isinstance(content, str):
                    message["content"] = ""
                    query_excluded = True
                elif isinstance(content, list):
                    message["content"] = [block for block in content if not (
                        isinstance(block, dict) and block.get("type") in ("text", "input_text")
                    )]
                    query_excluded = len(message["content"]) != len(content)
                context[index] = message
                break
        text = unicodedata.normalize("NFC", _keyword_text(context)).casefold()
        matched = []
        for term in fixture.expected_terms:
            normalized = unicodedata.normalize("NFC", term).casefold()
            if not normalized:
                continue
            word_like = re.fullmatch(r"\w+", normalized) is not None
            prefix = r"(?<!\w)" if word_like else ""
            suffix = r"(?!\w)" if word_like else ""
            literal_match = re.search(prefix + re.escape(normalized) + suffix, text) is not None
            if not literal_match and word_like and normalized.isascii() and not text.isascii():
                # Han/kana prose can touch a complete Latin/decimal identifier.
                # Match its exact script-boundary fragment, never an ASCII
                # substring or an identifier mentioned only in the query.
                literal_match = has_query_evidence(text, {normalized})
            if literal_match:
                matched.append(term)
        score = len(matched) / len(fixture.expected_terms) if fixture.expected_terms else 1.0
        return TaskEvaluation(
            score,
            score == 1.0,
            {"matched_terms": matched, "expected_terms": list(fixture.expected_terms),
             "current_query_text_excluded": query_excluded},
            "heuristic",
        )


@dataclass(frozen=True)
class DeclaredCheck:
    """One deterministic, manifest-declared context preservation check."""

    name: str
    path: tuple[str | int, ...]
    expected: Any
    match: Literal["exact", "contains", "python_ast", "json_records", "table_cells", "diff_bytes"] = "exact"

    def __post_init__(self) -> None:
        if self.match not in {"exact", "contains", "python_ast", "json_records", "table_cells", "diff_bytes"}:
            raise ValueError("unsupported fixture check match")
        if self.match != "exact" and (not isinstance(self.expected, str) or not self.expected):
            raise ValueError(f"{self.match} checks require a non-empty expected string")


def _same_json_values(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and left == 0 and right == 0:
        return copysign(1.0, left) == copysign(1.0, right)
    if isinstance(left, Decimal) and left.is_zero() and right.is_zero():
        return left.is_signed() == right.is_signed()
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_json_values(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_json_values(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _roundtrip_matches(kind: str, actual: str, expected: str) -> bool:
    from ..compressors.csv_compressor import expand_table, parse_table
    from ..compressors.git_diff_compressor import expand_diff
    from ..compressors.smart_crusher import expand_records

    if kind == "diff_bytes":
        return expand_diff(actual) == expected
    if kind == "table_cells":
        _, header, rows = parse_table(expected)
        _, actual_header, actual_rows = parse_table(expand_table(actual))
        return header is not None and rows is not None and header == actual_header and rows == actual_rows

    def reject_constant(value: str) -> None:
        raise ValueError(f"nonstandard JSON constant: {value}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    decoded = json.loads(expand_records(actual), parse_float=Decimal, parse_constant=reject_constant, object_pairs_hook=unique_object)
    source = json.loads(expected, parse_float=Decimal, parse_constant=reject_constant, object_pairs_hook=unique_object)
    return isinstance(decoded, list) and isinstance(source, list) and _same_json_values(decoded, source)


class DeclaredChecksEvaluator:
    """Evaluate exact JSON values declared by a fixture manifest.

    This remains a deterministic context grader rather than a downstream task
    replay, so its evidence is deliberately labelled ``heuristic``.
    """

    def evaluate(self, fixture: Fixture, output: Messages) -> TaskEvaluation:
        results: list[dict[str, Any]] = []
        for check in fixture.declared_checks:
            found, actual = _resolve_path(output, check.path)
            if check.match in {"json_records", "table_cells", "diff_bytes"}:
                matched = False
                if found and isinstance(actual, str):
                    with suppress(ValueError, TypeError, RecursionError):
                        matched = _roundtrip_matches(check.match, actual, check.expected)
            elif check.match == "python_ast":
                matched = False
                if found and isinstance(actual, str):
                    with suppress(SyntaxError, ValueError, RecursionError):
                        matched = ast.dump(ast.parse(actual, type_comments=True)) == ast.dump(
                            ast.parse(check.expected, type_comments=True)
                        )
            else:
                matched = found and (
                    _same_json_values(actual, check.expected) if check.match == "exact"
                    else isinstance(actual, str) and check.expected in actual
                )
            results.append(
                {
                    "name": check.name,
                    "path": list(check.path),
                    "matched": matched,
                    "match": check.match,
                    "actual": actual if found else None,
                    "expected": check.expected,
                }
            )
        if not results:
            return TaskEvaluation(1.0, True, {"declared_checks": []}, "heuristic")
        score = sum(bool(result["matched"]) for result in results) / len(results)
        return TaskEvaluation(score, score == 1.0, {"declared_checks": results}, "heuristic")


class CompositeTaskEvaluator:
    """Require all supplied evaluators and retain their individual evidence."""

    def __init__(self, evaluators: Sequence[TaskEvaluator]) -> None:
        if not evaluators:
            raise ValueError("composite evaluator requires at least one evaluator")
        self._evaluators = tuple(evaluators)

    def evaluate(self, fixture: Fixture, output: Messages) -> TaskEvaluation:
        results = [
            evaluator.evaluate(
                replace(fixture, messages=deepcopy(fixture.messages)), deepcopy(output),
            )
            for evaluator in self._evaluators
        ]
        kind = min((result.evidence_kind for result in results), key=_EVIDENCE_RANK.__getitem__)

        return TaskEvaluation(
            min(result.score for result in results),
            all(result.passed for result in results),
            {"evaluations": [asdict(result.evidence) for result in results]},
            kind,
        )


class CallableTaskEvaluator:
    """Adapter for running repository tests, model calls, or agent tasks."""

    def __init__(self, callback: Callable[[Fixture, Messages], TaskEvaluation]) -> None:
        self._callback = callback

    def evaluate(self, fixture: Fixture, output: Messages) -> TaskEvaluation:
        result = self._callback(fixture, output)
        return result


@dataclass(frozen=True)
class Fixture:
    name: str
    description: str
    messages: Messages
    expected_terms: tuple[str, ...]
    declared_checks: tuple[DeclaredCheck, ...] = ()
    task: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationTrial:
    iteration: int
    tokens_after: int
    latency_ms: float
    peak_memory_bytes: int
    invariant_score: float
    task_success_score: float
    task_passed: bool
    quality_evidence: EvidenceKind
    output_sha256: str
    task_details: dict[str, Any]


@dataclass(frozen=True)
class EvaluationPoint:
    fixture: str
    strategy: str
    tokens_before: int
    tokens_after: int
    compression_ratio: float
    latency_ms_p50: float
    latency_ms_p95: float
    peak_memory_bytes: int
    invariant_score: float
    task_success_score: float
    task_passed: bool
    quality_evidence: EvidenceKind
    task_details: dict[str, Any]
    token_budget: int | None = None
    budget_met: bool | None = None
    trials: tuple[EvaluationTrial, ...] = ()
    output_variants: int = 1


@dataclass(frozen=True)
class StrategySummary:
    strategy: str
    mean_compression_ratio: float
    mean_quality_score: float
    mean_invariant_score: float
    latency_ms_p50: float
    peak_memory_bytes: int
    pareto_optimal: bool
    budget_met_fraction: float | None = None
    task_pass_fraction: float = 1.0
    constraints_satisfied: bool = False
    qualified_pareto_optimal: bool = False


@dataclass(frozen=True)
class EvaluationReport:
    schema_version: int
    suite: str
    model: str
    points: tuple[EvaluationPoint, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def strategies(self) -> tuple[StrategySummary, ...]:
        grouped: dict[str, list[EvaluationPoint]] = {}
        for point in self.points:
            grouped.setdefault(point.strategy, []).append(point)
        declared_fixtures = self.metadata.get("fixture_names")
        expected_fixtures: set[str] = set()
        coverage_known = False
        if (isinstance(declared_fixtures, list) and declared_fixtures
                and all(isinstance(name, str) and name for name in declared_fixtures)):
            expected_fixtures = set(declared_fixtures)
            coverage_known = len(expected_fixtures) == len(declared_fixtures)
        raw = [
            StrategySummary(
                strategy=name,
                mean_compression_ratio=statistics.fmean(p.compression_ratio for p in points),
                mean_quality_score=statistics.fmean(p.task_success_score for p in points),
                mean_invariant_score=statistics.fmean(p.invariant_score for p in points),
                latency_ms_p50=statistics.median(p.latency_ms_p50 for p in points),
                peak_memory_bytes=max(p.peak_memory_bytes for p in points),
                pareto_optimal=False,
                task_pass_fraction=statistics.fmean(p.task_passed for p in points),
                constraints_satisfied=(
                    coverage_known and {p.fixture for p in points} == expected_fixtures
                    and len(points) == len(expected_fixtures)
                    and all(p.task_passed and p.invariant_score == 1.0
                            and (p.token_budget is None or p.budget_met is True) for p in points)
                ),
                budget_met_fraction=(statistics.fmean(p.budget_met is True for p in points)
                                     if all(p.budget_met is not None for p in points) else None),
            )
            for name, points in grouped.items()
        ]
        def dominates(other: StrategySummary, candidate: StrategySummary) -> bool:
            return (
                other.strategy != candidate.strategy
                and other.mean_compression_ratio >= candidate.mean_compression_ratio
                and other.mean_quality_score >= candidate.mean_quality_score
                and other.mean_invariant_score >= candidate.mean_invariant_score
                and other.task_pass_fraction >= candidate.task_pass_fraction
                and (candidate.budget_met_fraction is None or (
                    other.budget_met_fraction is not None
                    and other.budget_met_fraction >= candidate.budget_met_fraction
                ))
                and (
                    other.mean_compression_ratio > candidate.mean_compression_ratio
                    or other.mean_quality_score > candidate.mean_quality_score
                    or other.mean_invariant_score > candidate.mean_invariant_score
                    or other.task_pass_fraction > candidate.task_pass_fraction
                    or (candidate.budget_met_fraction is not None
                        and other.budget_met_fraction is not None
                        and other.budget_met_fraction > candidate.budget_met_fraction)
                )
            )

        summaries: list[StrategySummary] = []
        for candidate in raw:
            dominated = any(dominates(other, candidate) for other in raw)
            qualified_dominated = any(
                other.constraints_satisfied and dominates(other, candidate) for other in raw
            )
            summaries.append(StrategySummary(
                **{**asdict(candidate), "pareto_optimal": not dominated,
                   "qualified_pareto_optimal": candidate.constraints_satisfied and not qualified_dominated},
            ))
        return tuple(summaries)

    @property
    def paired_model_replay(self) -> tuple[PairedReplaySummary, ...]:
        return summarize_model_replays(self.points)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "schema_version": self.schema_version,
            "suite": self.suite,
            "model": self.model,
            "metadata": self.metadata,
            "points": [asdict(point) for point in self.points],
            "quality_token_frontier": [asdict(summary) for summary in self.strategies],
            "qualified_quality_token_frontier": [asdict(summary) for summary in self.strategies
                                                 if summary.qualified_pareto_optimal],
        }
        replays = self.paired_model_replay
        if replays:
            result["paired_model_replay"] = [asdict(summary) for summary in replays]
        return result


def _identity(messages: Messages, model: str) -> Messages:
    return messages


def _recent_window(messages: Messages, model: str, keep: int = 3) -> Messages:
    if len(messages) <= keep:
        return messages
    omitted = len(messages) - keep
    return [{"role": "system", "content": f"[{omitted} earlier messages omitted]"}, *messages[-keep:]]


def _head_tail(messages: Messages, model: str, chars: int = 800) -> Messages:
    output: Messages = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and len(content) > chars:
            half = chars // 2
            output.append({**message, "content": f"{content[:half]}\n[…truncated…]\n{content[-half:]}"})
        else:
            output.append(message)
    return output


class _LegroomStrategy:
    def __init__(self, overrides: dict[str, Any]) -> None:
        self._overrides = overrides

    def _legroom_config_provider(self) -> CompressConfig:
        values: dict[str, Any] = {"protect_recent": 2, "ccr_enabled": False}
        values.update(self._overrides)
        return CompressConfig(**values)

    def __call__(self, messages: Messages, model: str) -> Messages:
        return compress(messages, model=model, config=self._legroom_config_provider()).messages


def legroom_strategy(**config_overrides: Any) -> Strategy:
    """Build a named benchmark strategy from validated ``CompressConfig`` fields."""
    unknown = sorted(set(config_overrides) - set(CompressConfig.__dataclass_fields__))
    if unknown:
        raise ValueError(f"unknown CompressConfig fields: {', '.join(unknown)}")
    return _LegroomStrategy(config_overrides)


STRATEGIES: dict[str, Strategy] = {
    "identity": _identity,
    "recent_window": _recent_window,
    "head_tail": _head_tail,
    "legroom": legroom_strategy(),
}


def _resolve_path(document: Any, path: tuple[str | int, ...]) -> tuple[bool, Any]:
    current = document
    for segment in path:
        if isinstance(segment, int) and isinstance(current, list):
            index = segment if segment >= 0 else len(current) + segment
            if index < 0 or index >= len(current):
                return False, None
            current = current[index]
        elif isinstance(segment, str) and isinstance(current, dict) and segment in current:
            current = current[segment]
        else:
            return False, None
    return True, current


def _load_declared_checks(definition: Mapping[str, Any], messages: Messages) -> tuple[DeclaredCheck, ...]:
    checks: list[DeclaredCheck] = []
    for index, raw in enumerate(definition.get("checks", ())):
        if not isinstance(raw, dict):
            raise TypeError("fixture checks must be objects")
        path = raw.get("path")
        if not isinstance(path, list) or not all(type(item) in {str, int} for item in path):
            raise ValueError("fixture check path must be a list of strings or integers")
        if ("expected" in raw) == ("expected_from" in raw):
            raise ValueError("fixture check requires exactly one of expected or expected_from")
        if "expected_from" in raw:
            source_path = raw["expected_from"]
            if not isinstance(source_path, list) or not all(type(item) in {str, int} for item in source_path):
                raise ValueError("expected_from must be a path of strings or integers")
            found, expected = _resolve_path(messages, tuple(source_path))
            if not found:
                raise ValueError("expected_from path does not exist in original messages")
            expected = deepcopy(expected)
        else:
            expected = raw["expected"]
        checks.append(
            DeclaredCheck(
                str(raw.get("name", f"check_{index}")), tuple(path), expected,
                raw.get("match", "exact"),
            )
        )
    return tuple(checks)


def _manifest_strategies(
    definitions: Sequence[Mapping[str, Any]],
) -> dict[str, Strategy]:
    strategies = dict(STRATEGIES)
    for definition in definitions:
        name = definition.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("strategy definition requires a non-empty name")
        if name in strategies:
            raise ValueError(f"duplicate strategy name: {name}")
        base = definition.get("base", "legroom")
        if base != "legroom":
            raise ValueError(f"unsupported strategy base: {base}")
        config = definition.get("config", {})
        if not isinstance(config, dict):
            raise TypeError("strategy config must be an object")
        strategies[name] = legroom_strategy(**config)
    return strategies


def _serialized(messages: Messages) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True)


def _invariant_score(original: Messages, output: Messages) -> float:
    """Score structural fields and the current turn, which must remain exact."""
    checks: list[bool] = []
    protected = set(RiskPolicy().assess_mappings(original).protected_indices)
    exact_positions: dict[bytes, list[int]] | None = None

    def fingerprint(message: dict[str, Any]) -> bytes | None:
        try:
            return hashlib.sha256(_serialized([message]).encode()).digest()
        except (TypeError, ValueError, RecursionError):
            return None

    def later_exact(message: dict[str, Any], start: int) -> int | None:
        nonlocal exact_positions
        key = fingerprint(message)
        if key is None:
            return next((index for index in range(start, len(output))
                         if _same_json_values(message, output[index])), None)
        if exact_positions is None:
            exact_positions = {}
            for index, candidate in enumerate(output):
                candidate_key = fingerprint(candidate)
                if candidate_key is not None:
                    exact_positions.setdefault(candidate_key, []).append(index)
        positions = exact_positions.get(key, [])
        for offset in range(bisect_left(positions, start), len(positions)):
            index = positions[offset]
            # Verify actual values: fingerprints never establish equivalence.
            if _same_json_values(message, output[index]):
                return index
        return None

    field_positions: dict[tuple[str, bytes], list[int]] | None = None

    def structural_fields(message: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in message.items() if key != "content"
                and not (message.get("type") == "function_call_output" and key == "output" and isinstance(value, str))}

    def index_fields() -> dict[tuple[str, bytes], list[int]]:
        indexed: dict[tuple[str, bytes], list[int]] = {}
        wanted = {key for message in original for key in structural_fields(message)}
        for index, candidate in enumerate(output):
            for key, value in candidate.items():
                if key not in wanted:
                    continue
                signature = fingerprint({key: value})
                if signature is not None:
                    indexed.setdefault((key, signature), []).append(index)
        return indexed

    def indexed_match(fields: dict[str, Any], start: int) -> int | None:
        assert field_positions is not None
        best: list[int] | None = None
        for key, value in fields.items():
            signature = fingerprint({key: value})
            if signature is None:
                continue
            positions = field_positions.get((key, signature), [])
            if not positions:
                return None
            if best is None or len(positions) < len(best):
                best = positions
            if len(best) == 1:
                break
        if best is None:
            candidates = range(start, len(output))
            return next((index for index in candidates
                         if all(key in output[index] and _same_json_values(output[index][key], value)
                                for key, value in fields.items())), None)
        for offset in range(bisect_left(best, start), len(best)):
            index = best[offset]
            if all(key in output[index] and _same_json_values(output[index][key], value)
                   for key, value in fields.items()):
                return index
        return None

    # Consume structural matches in conversation order. Inserted messages may
    # appear between matches, but reordered calls/results are not equivalent.
    cursor = 0
    for original_index, message in enumerate(original):
        fields = structural_fields(message)
        if field_positions is None:
            match = next((
                index for index in range(cursor, len(output))
                if all(key in output[index] and _same_json_values(output[index][key], value) for key, value in fields.items())
            ), None)
            if match is None:
                field_positions = index_fields()
        else:
            match = indexed_match(fields, cursor)
        if original_index in protected and match is not None and not _same_json_values(message, output[match]):
            exact = later_exact(message, cursor)
            if exact is not None:
                match = exact
        checks.append(match is not None)
        if match is not None:
            candidate = output[match]
            cursor = match + 1
            if message.get("type") == "function_call_output" and isinstance(message.get("output"), str):
                checks.append(isinstance(candidate.get("output"), str))
        if original_index in protected:
            checks.append(match is not None and _same_json_values(message, output[match]))
    if original:
        checks.append(bool(output) and _same_json_values(original[-1], output[-1]))
    return sum(checks) / len(checks) if checks else 1.0



class EvaluationSuite:
    def __init__(
        self,
        name: str,
        fixtures: tuple[Fixture, ...],
        evaluator: TaskEvaluator | None = None,
        strategies: Mapping[str, Strategy] | None = None,
    ) -> None:
        fixture_names: set[str] = set()
        for fixture in fixtures:
            if not isinstance(fixture.name, str) or not fixture.name.strip():
                raise ValueError("fixture names must be nonempty strings")
            if fixture.name in fixture_names:
                raise ValueError(f"duplicate fixture name: {fixture.name!r}")
            fixture_names.add(fixture.name)
        self.name = name
        self.fixtures = fixtures
        self.evaluator = evaluator if evaluator is not None else CompositeTaskEvaluator(
            (ExpectedTermsEvaluator(), DeclaredChecksEvaluator())
        )
        self.strategies = dict(STRATEGIES if strategies is None else strategies)

    @classmethod
    def load(
        cls, manifest_path: Path, *, evaluator: TaskEvaluator | None = None
    ) -> EvaluationSuite:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        schema_version = manifest.get("schema_version")
        if schema_version not in {1, 2}:
            raise ValueError("unsupported evaluation suite schema")
        fixtures: list[Fixture] = []
        for definition in manifest["fixtures"]:
            path = manifest_path.parent / definition["path"]
            document = json.loads(path.read_text(encoding="utf-8"))
            task = definition.get("task", {})
            if not isinstance(task, dict):
                raise TypeError("fixture task metadata must be an object")
            fixtures.append(
                Fixture(
                    definition.get("name", path.stem),
                    document["description"],
                    document["messages"],
                    tuple(definition.get("expected_terms", ())),
                    _load_declared_checks(definition, document["messages"]),
                    dict(task),
                )
            )
        strategy_definitions = manifest.get("strategies", []) if schema_version == 2 else []
        if not isinstance(strategy_definitions, list):
            raise TypeError("manifest strategies must be a list")
        strategies = _manifest_strategies(strategy_definitions)
        return cls(manifest["name"], tuple(fixtures), evaluator, strategies)

    def run(
        self,
        *,
        model: str,
        repeat: int = 3,
        strategy_names: Sequence[str] | None = None,
    ) -> EvaluationReport:
        if not isinstance(repeat, int) or isinstance(repeat, bool) or repeat < 1:
            raise ValueError("repeat must be a positive integer")
        if isinstance(strategy_names, (str, bytes)):
            raise ValueError("strategy selection must be a sequence of names")
        selected = tuple(self.strategies) if strategy_names is None else tuple(strategy_names)
        if any(not isinstance(name, str) or not name for name in selected):
            raise ValueError("strategy names must be non-empty strings")
        if len(set(selected)) != len(selected):
            raise ValueError("strategy names must be unique")
        unknown = sorted(set(selected) - set(self.strategies))
        if unknown:
            raise ValueError(f"unknown evaluation strategies: {', '.join(unknown)}")
        if not selected:
            raise ValueError("at least one evaluation strategy is required")
        metadata = evaluation_provenance(self.fixtures, repeat=repeat)
        metadata['fixture_names'] = [fixture.name for fixture in self.fixtures]
        metadata['strategy_definitions'] = {
            name: callable_metadata(self.strategies[name]) for name in selected
        }
        evaluator_type = type(self.evaluator)
        metadata['evaluator'] = {
            'implementation': f'{evaluator_type.__module__}.{evaluator_type.__qualname__}',
            'configuration_recorded': False,
        }
        metadata['trial_aggregation'] = {
            'tokens_after': 'maximum', 'invariant_score': 'minimum',
            'task_success_score': 'mean', 'task_passed': 'all',
            'quality_evidence': 'weakest_trial',
        }
        points: list[EvaluationPoint] = []
        for fixture in self.fixtures:
            before = count_tokens_messages(fixture.messages, model)
            for strategy_name in selected:
                strategy = self.strategies[strategy_name]
                latencies: list[float] = []
                peaks: list[int] = []
                trials: list[EvaluationTrial] = []
                tasks: list[TaskEvaluation] = []
                for iteration in range(1, repeat + 1):
                    # Strategy isolation is outside the timing/memory window:
                    # mutating baselines must not alter later trials or truth.
                    source = deepcopy(fixture.messages)
                    tracemalloc.start()
                    try:
                        started = time.perf_counter()
                        output = strategy(source, model)
                        latencies.append((time.perf_counter() - started) * 1000)
                        _, peak = tracemalloc.get_traced_memory()
                        peaks.append(peak)
                    finally:
                        tracemalloc.stop()
                    # Grade every output, outside the measured compression
                    # window. Copies prevent grader mutations from changing
                    # output fingerprints or original message truth.
                    after = count_tokens_messages(output, model)
                    invariants = _invariant_score(fixture.messages, output)
                    output_hash = hashlib.sha256(_serialized(output).encode()).hexdigest()
                    grading_fixture = replace(fixture, messages=deepcopy(fixture.messages))
                    task = self.evaluator.evaluate(grading_fixture, deepcopy(output))
                    tasks.append(task)
                    trials.append(EvaluationTrial(
                        iteration, after, latencies[-1], peaks[-1], invariants,
                        task.score, task.passed, task.evidence_kind, output_hash,
                        deepcopy(task.details),
                    ))
                after = max(trial.tokens_after for trial in trials)
                evidence = min((task.evidence_kind for task in tasks), key=_EVIDENCE_RANK.__getitem__)
                ordered = sorted(latencies)
                p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
                points.append(
                    EvaluationPoint(
                        fixture.name,
                        strategy_name,
                        before,
                        after,
                        1.0 - after / before if before else 0.0,
                        statistics.median(latencies),
                        ordered[p95_index],
                        max(peaks),
                        min(trial.invariant_score for trial in trials),
                        statistics.fmean(task.score for task in tasks),
                        all(task.passed for task in tasks),
                        evidence,
                        deepcopy(tasks[-1].details),
                        trials=tuple(trials),
                        output_variants=len({trial.output_sha256 for trial in trials}),
                    )
                )
        return EvaluationReport(2, self.name, model, tuple(points), metadata)


def format_markdown(report: EvaluationReport) -> str:
    lines = [
        f"# {report.suite} ({report.model})",
        "",
        "| Fixture | Strategy | Saved | Quality | Passed | Trials | Variants | Evidence | Invariants | p50 ms | Peak KiB |",
        "|---|---|---:|---:|:---:|---:|---:|---|---:|---:|---:|",
    ]
    for point in report.points:
        lines.append(
            f"| {point.fixture} | {point.strategy} | {point.compression_ratio:.1%} | "
            f"{point.task_success_score:.0%} | {'yes' if point.task_passed else 'no'} | "
            f"{len(point.trials) or 'unknown'} | {point.output_variants} | {point.quality_evidence} | "
            f"{point.invariant_score:.0%} | "
            f"{point.latency_ms_p50:.2f} | {point.peak_memory_bytes / 1024:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Quality-token tradeoff",
            "",
            "| Strategy | Mean saved | Mean quality | Tasks passed | Mean invariants | Tradeoff Pareto | Constraints verified | Qualified Pareto |",
            "|---|---:|---:|---:|---:|:---:|:---:|:---:|",
        ]
    )
    for summary in report.strategies:
        lines.append(
            f"| {summary.strategy} | {summary.mean_compression_ratio:.1%} | "
            f"{summary.mean_quality_score:.0%} | {summary.task_pass_fraction:.0%} | "
            f"{summary.mean_invariant_score:.0%} | "
            f"{'yes' if summary.pareto_optimal else 'no'} | "
            f"{'yes' if summary.constraints_satisfied else 'no'} | "
            f"{'yes' if summary.qualified_pareto_optimal else 'no'} |"
        )
    lines.extend(["", "The qualified frontier requires complete fixture coverage, passed declared checks, "
                  "exact invariants, and every requested budget met; this does not establish downstream answer quality."])
    if any(point.token_budget is not None for point in report.points):
        lines.extend([
            "", "## Token-budget adherence", "",
            "| Fixture | Strategy | Target | Actual | Met | Overflow |",
            "|---|---|---:|---:|:---:|---:|",
        ])
        for point in report.points:
            if point.token_budget is not None:
                lines.append(
                    f"| {point.fixture} | {point.strategy} | {point.token_budget} | "
                    f"{point.tokens_after} | {'yes' if point.budget_met else 'no'} | "
                    f"{max(0, point.tokens_after - point.token_budget)} |"
                )
    floors = report.metadata.get("policy_protection_by_fixture")
    if isinstance(floors, dict) and floors:
        lines.extend([
            "", "## Policy-protected token cost", "",
            "| Fixture | Target | Protected estimate | Exceeds target |",
            "|---|---:|---:|:---:|",
        ])
        for fixture, floor in floors.items():
            lines.append(
                f"| {fixture} | {floor['token_budget']} | {floor['policy_protected_message_tokens']} | "
                f"{'yes' if floor['policy_protected_messages_exceed_budget'] else 'no'} |"
            )
        lines.extend(["", "Other retention rules and framing can prevent fitting even when the policy estimate is below target."])
    replays = report.paired_model_replay
    if replays:
        lines.extend([
            "", "## Paired model-answer replay", "",
            "| Config | Model | Endpoint | Token limit | Timeout | Prompt | Evidence control |",
            "|---:|---|---|---|---:|---|:---:|",
        ])
        configurations: dict[str, tuple[int, dict[str, Any]]] = {}
        for replay in replays:
            key = json.dumps(replay.configuration, sort_keys=True)
            configurations.setdefault(key, (len(configurations) + 1, replay.configuration))
        for index, config in configurations.values():
            lines.append(
                f"| {index} | {config.get('model')} | {config.get('api_base')} | "
                f"{config.get('token_limit_field')}={config.get('max_completion_tokens')} | "
                f"{config.get('timeout_seconds')}s | {config.get('prompt_version')} | "
                f"{'yes' if config.get('require_evidence_control') else 'no'} |"
            )
        lines.extend([
            "", "| Strategy | Fixture | Config | Pairs | Eligible baselines | Candidate correct | Errors B/C | Control rejected/errors | Not run | Pass given eligible baseline |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for replay in replays:
            index = configurations[json.dumps(replay.configuration, sort_keys=True)][0]
            fraction = replay.candidate_pass_fraction_given_eligible_baseline
            conditional = f"{fraction:.0%}" if fraction is not None else "n/a"
            lines.append(
                f"| {replay.strategy} | {replay.fixture} | {index} | {replay.pairs} | "
                f"{replay.baseline_eligible}/{replay.pairs} | {replay.candidate_correct}/{replay.baseline_eligible} | "
                f"{replay.baseline_errors}/{replay.candidate_errors} | {replay.control_rejected}/{replay.control_errors} | "
                f"{replay.not_run} | {conditional} |"
            )
        lines.extend(["", "Candidate errors remain in the eligible-baseline denominator; no eligible baseline gives n/a."])
    return "\n".join(lines)
