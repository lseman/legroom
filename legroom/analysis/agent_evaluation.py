"""Paired execution of complete downstream tasks using an explicit runner.

Each runner invocation must execute ONE independent trajectory using the supplied
context, provision its own isolated workspace, and validate the resulting task.
The existing JSON-over-stdio TaskRunner transport is reused, but both message
fields contain only that side's context: compressed runs cannot read originals.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from statistics import median
from time import perf_counter
from typing import Any, Literal, overload

from ..runtime.config import CompressResult
from .evaluation import Fixture, Messages
from .task_replay import TaskReplayRequest, TaskRunner, TaskRunnerProtocolError

FAILURE_CATEGORIES = frozenset(
    {
        "lost_evidence",
        "stale_evidence",
        "broken_association",
        "unavailable_retrieval",
        "task_failure",
        "runner_error",
        "preparation_error",
    }
)


@overload
def _metric(details: dict[str, Any], name: str, *, integer: Literal[True]) -> int | None: ...


@overload
def _metric(
    details: dict[str, Any], name: str, *, integer: Literal[False] = False
) -> float | None: ...


def _metric(details: dict[str, Any], name: str, *, integer: bool = False) -> float | int | None:
    value = details.get(name)
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise TaskRunnerProtocolError(f"{name} must be a finite non-negative number")
    if integer and not isinstance(value, int):
        raise TaskRunnerProtocolError(f"{name} must be an integer")
    return value


@dataclass(frozen=True)
class AgentTrial:
    fixture: str
    iteration: int
    strategy: str
    passed: bool
    elapsed_seconds: float
    total_cost: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    tool_calls: int | None = None
    retrieval_calls: int | None = None
    retries: int | None = None
    failure_category: str | None = None
    planner: dict[str, Any] = field(default_factory=dict)


def _wilson(successes: int, count: int) -> list[float] | None:
    if not count:
        return None
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


@dataclass(frozen=True)
class AgentEvaluationReport:
    trials: tuple[AgentTrial, ...]

    def to_dict(self) -> dict[str, Any]:
        summaries: dict[str, Any] = {}
        for strategy in ("identity", "candidate"):
            rows = [row for row in self.trials if row.strategy == strategy]
            successes = sum(row.passed for row in rows)
            costs = [row.total_cost for row in rows if row.total_cost is not None]
            complete = bool(rows) and len(costs) == len(rows)
            total = sum(costs) if complete else None
            summaries[strategy] = {
                "trials": len(rows),
                "successes": successes,
                "success_fraction": successes / len(rows) if rows else None,
                "success_fraction_wilson_95": _wilson(successes, len(rows)),
                "cost_observations": len(costs),
                "total_cost": total,
                "cost_per_success": total / successes if total is not None and successes else None,
                "elapsed_seconds": sum(row.elapsed_seconds for row in rows),
                "latency_seconds_p50": median(row.elapsed_seconds for row in rows)
                if rows
                else None,
                "latency_seconds_p95": sorted(row.elapsed_seconds for row in rows)[
                    math.ceil(0.95 * len(rows)) - 1
                ]
                if rows
                else None,
                "failures": dict(Counter(row.failure_category for row in rows if not row.passed)),
            }
        pairs: dict[tuple[str, int], dict[str, AgentTrial]] = {}
        for row in self.trials:
            pairs.setdefault((row.fixture, row.iteration), {})[row.strategy] = row
        eligible = preserved = regressions = recoveries = 0
        paired_cost_deltas = []
        for pair in pairs.values():
            original, candidate = pair["identity"], pair["candidate"]
            eligible += original.passed
            preserved += original.passed and candidate.passed
            regressions += original.passed and not candidate.passed
            recoveries += not original.passed and candidate.passed
            if original.total_cost is not None and candidate.total_cost is not None:
                paired_cost_deltas.append(candidate.total_cost - original.total_cost)
        return {
            "schema_version": 1,
            "evidence_kind": "task_verified",
            "uncertainty_note": "Wilson intervals describe trial pass fractions; repeated fixtures are not independent task samples.",
            "summaries": summaries,
            "paired": {
                "pairs": len(pairs),
                "baseline_successes": eligible,
                "preserved_successes": preserved,
                "regressions": regressions,
                "recoveries": recoveries,
                "candidate_pass_fraction_given_baseline_success": preserved / eligible
                if eligible
                else None,
                "cost_pairs": len(paired_cost_deltas),
                "mean_candidate_minus_identity_cost": sum(paired_cost_deltas)
                / len(paired_cost_deltas)
                if paired_cost_deltas
                else None,
            },
            "trials": [asdict(row) for row in self.trials],
        }


def evaluate_agent_tasks(
    fixtures: Sequence[Fixture],
    *,
    runner: TaskRunner,
    prepare: Callable[[Messages], CompressResult],
    repeat: int = 3,
    preparation_cost: float = 0.0,
    clock: Callable[[], float] = perf_counter,
) -> AgentEvaluationReport:
    """Execute both sides independently, alternating which side runs first.

    Runner details may report ``total_cost`` (all model/tool/retrieval/retry
    charges, in one caller-selected currency), aggregate input/output/cached
    tokens, tool/retrieval call counts, retries, and a failure category. Omitted
    metrics remain unknown. Local preparation wall time and caller-supplied
    preparation cost are added to the candidate. Do not use the paired-answer
    replay runner here: it executes two answers rather than one agent trajectory.
    Runner errors are failed trials, with unknown billing, and never disappear
    from success denominators. Raw runner output and exception text are omitted.
    """
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    if (
        isinstance(preparation_cost, bool)
        or not isinstance(preparation_cost, (int, float))
        or not math.isfinite(preparation_cost)
        or preparation_cost < 0
    ):
        raise ValueError("preparation_cost must be a finite non-negative number")
    names = [fixture.name for fixture in fixtures]
    if len(set(names)) != len(names) or any(
        not isinstance(name, str) or not name for name in names
    ):
        raise ValueError("fixtures must have unique non-empty names")
    trials: list[AgentTrial] = []
    for index, fixture in enumerate(fixtures):
        for iteration in range(repeat):
            order = (
                ("identity", "candidate")
                if (iteration + index) % 2 == 0
                else ("candidate", "identity")
            )
            for strategy in order:
                start = clock()
                planner: dict[str, Any] = {}
                try:
                    context = deepcopy(fixture.messages)
                    if strategy == "candidate":
                        prepared = prepare(context)
                        context = prepared.messages
                        planner = deepcopy(prepared.metadata.get("planner", {}))
                except Exception:  # noqa: BLE001 -- preserve the paired denominator at the trial boundary.
                    trials.append(
                        AgentTrial(
                            fixture.name,
                            iteration,
                            strategy,
                            False,
                            clock() - start,
                            failure_category="preparation_error",
                        )
                    )
                    continue
                request = TaskReplayRequest(
                    1,
                    fixture.name,
                    fixture.description,
                    deepcopy(context),
                    deepcopy(context),
                    {
                        **deepcopy(fixture.task),
                        "agent_evaluation": {"strategy": strategy, "iteration": iteration},
                    },
                )
                try:
                    result = runner.run(request)
                    metrics = {
                        name: _metric(result.details, name, integer=True)
                        for name in (
                            "input_tokens",
                            "output_tokens",
                            "cached_tokens",
                            "tool_calls",
                            "retrieval_calls",
                            "retries",
                        )
                    }
                    if (
                        metrics["cached_tokens"] is not None
                        and metrics["input_tokens"] is not None
                        and metrics["cached_tokens"] > metrics["input_tokens"]
                    ):
                        raise TaskRunnerProtocolError("cached_tokens exceeds input_tokens")
                    category = result.details.get("failure_category", "task_failure")
                    if not isinstance(category, str) or category not in FAILURE_CATEGORIES:
                        raise TaskRunnerProtocolError("invalid failure_category")
                    if result.details.get("runner_error"):
                        if result.passed:
                            raise TaskRunnerProtocolError(
                                "runner_error cannot report a successful task"
                            )
                        category = "runner_error"
                    cost = _metric(result.details, "total_cost")
                    trials.append(
                        AgentTrial(
                            fixture.name,
                            iteration,
                            strategy,
                            result.passed,
                            clock() - start,
                            total_cost=None
                            if cost is None
                            else cost + (preparation_cost if strategy == "candidate" else 0),
                            input_tokens=metrics["input_tokens"],
                            output_tokens=metrics["output_tokens"],
                            cached_tokens=metrics["cached_tokens"],
                            tool_calls=metrics["tool_calls"],
                            retrieval_calls=metrics["retrieval_calls"],
                            retries=metrics["retries"],
                            failure_category=None if result.passed else category,
                            planner=planner,
                        )
                    )
                except Exception:  # noqa: BLE001 -- provider/protocol failures count at the runner boundary.
                    trials.append(
                        AgentTrial(
                            fixture.name,
                            iteration,
                            strategy,
                            False,
                            clock() - start,
                            failure_category="runner_error",
                            planner=planner,
                        )
                    )
    return AgentEvaluationReport(tuple(trials))
