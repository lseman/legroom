"""Baseline eligibility and conditional outcomes for paired model-answer runs."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .evaluation import EvaluationPoint

MODEL_ANSWER_RUNNER_KIND = "paired_model_answer_v1"
_CONFIGURATION_FIELDS = (
    "model", "api_base", "max_completion_tokens", "token_limit_field", "timeout_seconds", "prompt_version",
    "require_evidence_control",
)


@dataclass(frozen=True)
class PairedReplaySummary:
    strategy: str
    fixture: str
    configuration: dict[str, Any]
    pairs: int
    not_run: int
    baseline_correct: int
    baseline_incorrect: int
    baseline_errors: int
    candidate_correct: int
    candidate_incorrect: int
    candidate_errors: int
    baseline_eligibility_fraction: float
    candidate_pass_fraction_given_correct_baseline: float | None
    baseline_eligible: int
    control_rejected: int
    control_errors: int
    candidate_pass_fraction_given_eligible_baseline: float | None


def _observations(details: dict[str, Any]) -> Iterator[dict[str, Any]]:
    pending = [details]
    while pending:
        current = pending.pop()
        if current.get("runner_kind") == MODEL_ANSWER_RUNNER_KIND:
            yield current
            continue
        evaluations = current.get("evaluations")
        if isinstance(evaluations, list):
            pending.extend(item["details"] for item in reversed(evaluations)
                           if isinstance(item, dict) and isinstance(item.get("details"), dict))


def summarize_model_replays(points: Sequence[EvaluationPoint]) -> tuple[PairedReplaySummary, ...]:
    groups: dict[tuple[str, str, str], tuple[dict[str, Any], Counter[str]]] = {}
    for point in points:
        # The point-level diagnostic is only the final trial; never count it
        # again when complete per-trial evidence is present.
        diagnostics = [trial.task_details for trial in point.trials] if point.trials else [point.task_details]
        for details in diagnostics:
            for observation in _observations(details):
                configuration = {key: observation.get(key) for key in _CONFIGURATION_FIELDS}
                configuration["require_evidence_control"] = observation.get("require_evidence_control", False)
                key = (point.strategy, point.fixture, json.dumps(configuration, sort_keys=True))
                _, counts = groups.setdefault(key, (configuration, Counter()))
                counts["pairs"] += 1
                if "runner_error" in observation:
                    counts["not_run"] += 1
                elif observation.get("baseline_passed") is not True:
                    baseline = observation.get("baseline")
                    category = "baseline_incorrect" if isinstance(baseline, dict) and baseline.get("passed") is False else "baseline_errors"
                    counts[category] += 1
                else:
                    counts["baseline_correct"] += 1
                    if observation.get("require_evidence_control") is True and observation.get("baseline_eligible") is not True:
                        control = observation.get("control")
                        category = "control_rejected" if isinstance(control, dict) and control.get("passed") is True else "control_errors"
                        counts[category] += 1
                        continue
                    counts["baseline_eligible"] += 1
                    candidate = observation.get("candidate")
                    if observation.get("candidate_evaluated") is True and isinstance(candidate, dict) and type(candidate.get("passed")) is bool:
                        counts["candidate_correct" if candidate["passed"] else "candidate_incorrect"] += 1
                    else:
                        counts["candidate_errors"] += 1
    summaries = []
    for (strategy, fixture, _), (configuration, counts) in groups.items():
        correct_baselines = counts["baseline_correct"]
        eligible = counts["baseline_eligible"]
        summaries.append(PairedReplaySummary(
            strategy=strategy, fixture=fixture, configuration=configuration,
            pairs=counts["pairs"], not_run=counts["not_run"], baseline_correct=correct_baselines,
            baseline_incorrect=counts["baseline_incorrect"], baseline_errors=counts["baseline_errors"],
            candidate_correct=counts["candidate_correct"], candidate_incorrect=counts["candidate_incorrect"],
            candidate_errors=counts["candidate_errors"], baseline_eligibility_fraction=eligible / counts["pairs"],
            candidate_pass_fraction_given_correct_baseline=(
                counts["candidate_correct"] / correct_baselines
                if correct_baselines and correct_baselines == eligible else None
            ),
            baseline_eligible=eligible, control_rejected=counts["control_rejected"], control_errors=counts["control_errors"],
            candidate_pass_fraction_given_eligible_baseline=counts["candidate_correct"] / eligible if eligible else None,
        ))
    return tuple(summaries)
