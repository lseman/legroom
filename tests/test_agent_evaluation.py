from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from legroom import evaluate_agent_tasks
from legroom.analysis.evaluation import Fixture
from legroom.analysis.task_replay import SubprocessTaskRunner, TaskRunResult
from legroom.runtime.config import CompressResult


def _prepared(messages):
    return CompressResult(messages, 10, 10, 0, [])


def _fixture():
    return Fixture(
        "coding",
        "Implement increment and execute its tests",
        [{"role": "tool", "content": "def increment(x):\n    return x + 1\n"}],
        (),
        task={"kind": "coding"},
    )


def test_executes_coding_task_in_independent_workspaces():
    script = """
import json, pathlib, subprocess, sys, tempfile
request = json.load(sys.stdin)
assert request["original_messages"] == request["compressed_messages"]
with tempfile.TemporaryDirectory() as workspace:
    path = pathlib.Path(workspace)
    (path / "solution.py").write_text(request["compressed_messages"][0]["content"])
    (path / "check.py").write_text("from solution import increment\\nassert increment(41) == 42\\nassert increment(-1) == 0\\n")
    completed = subprocess.run([sys.executable, "check.py"], cwd=path, capture_output=True)
    passed = completed.returncode == 0
json.dump({"score": int(passed), "passed": passed, "details": {"tool_calls": 2}}, sys.stdout)
"""
    report = evaluate_agent_tasks(
        [_fixture()],
        runner=SubprocessTaskRunner([sys.executable, "-c", script]),
        prepare=_prepared,
        repeat=2,
    ).to_dict()
    assert report["summaries"]["identity"]["successes"] == 2
    assert report["paired"]["preserved_successes"] == 2
    assert report["summaries"]["candidate"]["total_cost"] is None
    assert all(row["tool_calls"] == 2 for row in report["trials"])
    json.dumps(report, allow_nan=False)


def test_pairs_keep_failures_costs_and_no_original_evidence_leaks():
    calls = []

    class Runner:
        def run(self, request):
            variant = request.task["agent_evaluation"]["strategy"]
            iteration = request.task["agent_evaluation"]["iteration"]
            calls.append(variant)
            if variant == "candidate":
                assert (
                    request.original_messages
                    == request.compressed_messages
                    == [{"role": "tool", "content": "short"}]
                )
            passed = variant == "identity" or iteration == 1
            return TaskRunResult(
                float(passed),
                passed,
                {
                    "total_cost": 2 if variant == "identity" else 1,
                    "failure_category": "lost_evidence",
                },
            )

    def prepare(messages):
        return CompressResult([{"role": "tool", "content": "short"}], 100, 10, 90, [])

    report = evaluate_agent_tasks(
        [_fixture()], runner=Runner(), prepare=prepare, repeat=2, preparation_cost=0.25
    ).to_dict()
    assert calls == ["identity", "candidate", "candidate", "identity"]
    assert report["paired"]["regressions"] == 1
    assert report["paired"]["candidate_pass_fraction_given_baseline_success"] == 0.5
    assert report["paired"]["mean_candidate_minus_identity_cost"] == -0.75
    candidate = report["summaries"]["candidate"]
    assert candidate["cost_per_success"] == 2.5  # Include the failed trajectory's cost.
    assert candidate["failures"] == {"lost_evidence": 1}
    assert (
        candidate["success_fraction_wilson_95"][0]
        < 0.5
        < candidate["success_fraction_wilson_95"][1]
    )


@pytest.mark.parametrize(
    "details",
    [
        {"total_cost": float("nan")},
        {"input_tokens": True},
        {"input_tokens": 2, "cached_tokens": 3},
        {"retries": 1.5},
        {"failure_category": "invented"},
    ],
)
def test_malformed_runner_metrics_count_as_failed_trials(details):
    class Runner:
        def run(self, request):
            return TaskRunResult(1, True, details)

    report = evaluate_agent_tasks(
        [_fixture()], runner=Runner(), prepare=_prepared, repeat=1
    ).to_dict()
    assert report["summaries"]["candidate"]["failures"] == {"runner_error": 1}
    assert report["summaries"]["candidate"]["total_cost"] is None


def test_preparation_errors_keep_identity_trial_and_sanitize_exception():
    class Runner:
        def run(self, request):
            return TaskRunResult(1, True, {"total_cost": 0})

    def prepare(messages):
        raise RuntimeError("SECRET provider response")

    report = evaluate_agent_tasks(
        [_fixture()], runner=Runner(), prepare=prepare, repeat=1
    ).to_dict()
    assert report["paired"]["regressions"] == 1
    assert report["summaries"]["candidate"]["failures"] == {"preparation_error": 1}
    assert "SECRET" not in json.dumps(report)


def test_baseline_failure_does_not_skip_candidate_or_invent_conditional_success():
    class Runner:
        def run(self, request):
            return TaskRunResult(0, False, {})

    report = evaluate_agent_tasks(
        [_fixture()], runner=Runner(), prepare=_prepared, repeat=1
    ).to_dict()
    assert report["paired"]["pairs"] == 1
    assert report["paired"]["candidate_pass_fraction_given_baseline_success"] is None
    assert len(report["trials"]) == 2


@pytest.mark.parametrize("repeat", [0, True, 1.5])
def test_invalid_repeat(repeat):
    with pytest.raises(ValueError, match="repeat"):
        evaluate_agent_tasks([], runner=None, prepare=_prepared, repeat=repeat)


def test_agent_benchmark_cli_runs_explicit_runner_and_emits_report(tmp_path):
    fixture = tmp_path / "fixture.json"
    fixture.write_text(
        json.dumps({"description": "execute a coding task", "messages": _fixture().messages})
    )
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "coding",
                "fixtures": [
                    {"name": "coding", "path": "fixture.json", "task": {"kind": "coding"}}
                ],
            }
        )
    )
    runner = tmp_path / "runner.py"
    runner.write_text("""
import json, sys
request = json.load(sys.stdin)
namespace = {}
exec(request["compressed_messages"][0]["content"], namespace)
passed = namespace["increment"](41) == 42
json.dump({"score": int(passed), "passed": passed, "details": {"total_cost": 0}}, sys.stdout)
""")
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "benchmarks" / "run_agent_benchmark.py"),
            "--suite",
            str(suite),
            "--runner-command",
            f"{sys.executable} {runner}",
            "--input-price",
            "2",
            "--cached-input-price",
            "0.2",
            "--repeat",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(completed.stdout)
    assert report["paired"]["preserved_successes"] == 1
    assert report["summaries"]["candidate"]["total_cost"] == 0
    assert len(report["configuration"]["fixtures_sha256"]) == 64
