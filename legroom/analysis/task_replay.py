"""Opt-in downstream task replay for compression evaluation.

Suite manifests may carry inert task metadata, but only the caller can select a
runner.  This keeps opening or benchmarking an untrusted suite from executing
commands implicitly.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .evaluation import Fixture, Messages, TaskEvaluation
from .subprocess_io import process_environment, run_bounded_process, validate_process_options

_MAX_CAPTURE_BYTES = 1_000_000
_MAX_DETAIL_CHARS = 4_000


@dataclass(frozen=True)
class TaskReplayRequest:
    """Serializable input supplied to a downstream task runner."""

    schema_version: int
    fixture: str
    description: str
    original_messages: Messages
    compressed_messages: Messages
    task: dict[str, Any]

    @classmethod
    def from_fixture(cls, fixture: Fixture, output: Messages) -> TaskReplayRequest:
        return cls(
            1,
            fixture.name,
            fixture.description,
            fixture.messages,
            output,
            dict(fixture.task),
        )


@dataclass(frozen=True)
class TaskRunResult:
    """Outcome returned by a runner after executing the downstream task."""

    score: float
    passed: bool
    details: dict[str, Any]

    def __post_init__(self) -> None:
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)) or not 0 <= self.score <= 1:
            raise ValueError("task run score must be numeric and between 0 and 1")
        if not isinstance(self.passed, bool):
            raise ValueError("task run passed must be boolean")
        if not isinstance(self.details, dict):
            raise ValueError("task run details must be an object")


class TaskRunner(Protocol):
    """Deep seam for model replay, patch execution, or repository tests."""

    def run(self, request: TaskReplayRequest) -> TaskRunResult: ...


class TaskRunnerProtocolError(RuntimeError):
    """The configured runner did not satisfy the JSON protocol."""


class TaskRunnerEvaluator:
    """Adapt a downstream runner to the evaluation suite interface."""

    def __init__(self, runner: TaskRunner) -> None:
        self._runner = runner

    def evaluate(self, fixture: Fixture, output: Messages) -> TaskEvaluation:
        result = self._runner.run(TaskReplayRequest.from_fixture(fixture, output))
        return TaskEvaluation(result.score, result.passed, result.details, "task_verified")


class SubprocessTaskRunner:
    """Run an explicitly selected JSON-over-stdio task harness.

    The command receives one JSON request on stdin and must write one JSON object
    with ``score``, ``passed``, and optional ``details`` fields to stdout.  A
    non-zero process without a valid result is recorded as a failed downstream
    task; a zero-exit process with malformed output is a protocol error.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout_seconds: float = 300.0,
        cwd: Path | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        self.command = validate_process_options(command, timeout_seconds, label="task runner")
        self.timeout_seconds = timeout_seconds
        self.cwd = cwd
        self.environment = process_environment(environment, label="task runner")

    def run(self, request: TaskReplayRequest) -> TaskRunResult:
        payload = json.dumps(asdict(request), ensure_ascii=False)
        try:
            completed = self._run_bounded(payload)
        except subprocess.TimeoutExpired:
            return TaskRunResult(
                0.0,
                False,
                {"runner_error": "timeout", "timeout_seconds": self.timeout_seconds},
            )
        except OSError as exc:
            raise TaskRunnerProtocolError(f"could not start task runner: {exc}") from exc

        stdout = completed.stdout
        stderr = completed.stderr[-_MAX_DETAIL_CHARS:]
        if len(stdout.encode("utf-8")) > _MAX_CAPTURE_BYTES:
            raise TaskRunnerProtocolError("task runner output exceeded 1 MB")
        try:
            document = json.loads(
                stdout, object_pairs_hook=_unique_result_object,
                parse_constant=_reject_result_constant, parse_float=_finite_result_float,
            )
        except json.JSONDecodeError as exc:
            if completed.returncode != 0:
                return TaskRunResult(
                    0.0,
                    False,
                    {
                        "runner_error": "nonzero_exit",
                        "exit_code": completed.returncode,
                        "stderr": stderr,
                    },
                )
            raise TaskRunnerProtocolError("task runner did not emit valid JSON") from exc

        result = _parse_result(document)
        details = {
            **result.details,
            "runner_exit_code": completed.returncode,
        }
        if stderr:
            details["runner_stderr"] = stderr
        if completed.returncode != 0 and result.passed:
            raise TaskRunnerProtocolError(
                "task runner reported passed=true with a non-zero exit code"
            )
        return TaskRunResult(result.score, result.passed, details)


    def _run_bounded(self, payload: str) -> subprocess.CompletedProcess[str]:
        return run_bounded_process(
            self.command, payload, timeout_seconds=self.timeout_seconds, cwd=self.cwd,
            environment=self.environment, error_type=TaskRunnerProtocolError, label="task runner",
            max_capture_bytes=_MAX_CAPTURE_BYTES, max_detail_chars=_MAX_DETAIL_CHARS,
        )


def _unique_result_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TaskRunnerProtocolError(f"duplicate task runner result field: {key}")
        result[key] = value
    return result


def _reject_result_constant(value: str) -> None:
    raise TaskRunnerProtocolError(f"nonstandard task runner JSON constant: {value}")


def _finite_result_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise TaskRunnerProtocolError("task runner JSON number must be finite")
    return result


def _parse_result(document: Any) -> TaskRunResult:
    if not isinstance(document, dict):
        raise TaskRunnerProtocolError("task runner result must be a JSON object")
    score = document.get("score")
    passed = document.get("passed")
    details = document.get("details", {})
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TaskRunnerProtocolError("task runner score must be numeric")
    if not isinstance(passed, bool):
        raise TaskRunnerProtocolError("task runner passed must be boolean")
    if not isinstance(details, dict):
        raise TaskRunnerProtocolError("task runner details must be an object")
    try:
        return TaskRunResult(float(score), passed, details)
    except ValueError as exc:
        raise TaskRunnerProtocolError(str(exc)) from exc
