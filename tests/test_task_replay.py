from __future__ import annotations

import json
import sys

import pytest

from legroom.analysis.evaluation import Fixture
from legroom.analysis.task_replay import (
    SubprocessTaskRunner,
    TaskReplayRequest,
    TaskRunnerEvaluator,
    TaskRunnerProtocolError,
)


def _fixture() -> Fixture:
    return Fixture(
        "patch_task",
        "apply a patch and run tests",
        [{"role": "user", "content": "preserve Python 3.10"}],
        (),
        task={"repository": "sample", "test_command": ["pytest", "-q"]},
    )


def test_subprocess_runner_round_trips_context_and_returns_verified_evidence():
    script = """
import json, sys
request = json.load(sys.stdin)
ok = (
    request["schema_version"] == 1
    and request["fixture"] == "patch_task"
    and request["compressed_messages"][-1]["content"] == "short context"
    and request["task"]["test_command"] == ["pytest", "-q"]
)
json.dump({"score": 1.0 if ok else 0.0, "passed": ok, "details": {"tests_passed": 4}}, sys.stdout)
"""
    runner = SubprocessTaskRunner((sys.executable, "-c", script), timeout_seconds=5)
    evaluator = TaskRunnerEvaluator(runner)

    result = evaluator.evaluate(
        _fixture(), [{"role": "user", "content": "short context"}]
    )

    assert result.passed
    assert result.score == 1.0
    assert result.evidence_kind == "task_verified"
    assert result.details["tests_passed"] == 4
    assert result.details["runner_exit_code"] == 0


def test_subprocess_runner_records_nonzero_process_as_failed_task():
    runner = SubprocessTaskRunner(
        (sys.executable, "-c", "import sys; print('test failed', file=sys.stderr); sys.exit(2)"),
        timeout_seconds=5,
    )
    result = runner.run(
        TaskReplayRequest.from_fixture(_fixture(), _fixture().messages)
    )
    assert not result.passed
    assert result.score == 0.0
    assert result.details["exit_code"] == 2
    assert "test failed" in result.details["stderr"]


def test_subprocess_runner_rejects_malformed_success_output():
    runner = SubprocessTaskRunner(
        (sys.executable, "-c", "print('not json')"), timeout_seconds=5
    )
    with pytest.raises(TaskRunnerProtocolError, match="valid JSON"):
        runner.run(TaskReplayRequest.from_fixture(_fixture(), _fixture().messages))


def test_subprocess_runner_rejects_claimed_success_on_nonzero_exit():
    document = json.dumps({"score": 1.0, "passed": True, "details": {}})
    runner = SubprocessTaskRunner(
        (sys.executable, "-c", f"import sys; print({document!r}); sys.exit(1)"),
        timeout_seconds=5,
    )
    with pytest.raises(TaskRunnerProtocolError, match="non-zero"):
        runner.run(TaskReplayRequest.from_fixture(_fixture(), _fixture().messages))


def test_subprocess_runner_timeout_is_a_failed_task():
    runner = SubprocessTaskRunner(
        (sys.executable, "-c", "import time; time.sleep(1)"),
        timeout_seconds=0.01,
    )
    result = runner.run(
        TaskReplayRequest.from_fixture(_fixture(), _fixture().messages)
    )
    assert not result.passed
    assert result.details["runner_error"] == "timeout"


@pytest.mark.parametrize('document,reason', [
    ('{"score":1,"passed":false,"passed":true}', 'duplicate'),
    ('{"score":1,"passed":true,"details":{"checks":0,"checks":10}}', 'duplicate'),
    ('{"score":1,"passed":true,"details":{"value":NaN}}', 'nonstandard'),
    ('{"score":1,"passed":true,"details":{"value":Infinity}}', 'nonstandard'),
    ('{"score":1,"passed":true,"details":{"value":1e9999}}', 'finite'),
])
def test_subprocess_runner_rejects_ambiguous_or_nonfinite_json(document, reason):
    runner = SubprocessTaskRunner((sys.executable, '-c', f'print({document!r})'), timeout_seconds=5)
    with pytest.raises(TaskRunnerProtocolError, match=reason):
        runner.run(TaskReplayRequest.from_fixture(_fixture(), _fixture().messages))


@pytest.mark.parametrize('timeout', [float('nan'), float('inf'), float('-inf'), 0, -1, True])
def test_subprocess_runner_requires_finite_positive_timeout(timeout):
    with pytest.raises(ValueError, match='finite and positive'):
        SubprocessTaskRunner((sys.executable, '-c', 'pass'), timeout_seconds=timeout)


def test_runner_stops_stdout_flood_before_timeout():
    import time

    script = "import os\nwhile True: os.write(1, b'x' * 65536)"
    runner = SubprocessTaskRunner((sys.executable, '-c', script), timeout_seconds=10)
    started = time.monotonic()
    with pytest.raises(TaskRunnerProtocolError, match='exceeded 1 MB'):
        runner.run(TaskReplayRequest.from_fixture(_fixture(), _fixture().messages))
    assert time.monotonic() - started < 5


def test_runner_drains_large_stderr_and_retains_only_tail():
    script = "import os,json\nos.write(2,b'x'*2000000+b'END_OF_DIAGNOSTICS')\nprint(json.dumps({'score':1,'passed':True}))"
    runner = SubprocessTaskRunner((sys.executable, '-c', script), timeout_seconds=5)
    result = runner.run(TaskReplayRequest.from_fixture(_fixture(), _fixture().messages))
    assert result.passed
    assert result.details['runner_stderr'].endswith('END_OF_DIAGNOSTICS')
    assert len(result.details['runner_stderr']) <= 4000


def test_runner_reports_invalid_utf8_as_protocol_error():
    runner = SubprocessTaskRunner((sys.executable, '-c', "import os;os.write(1,b'\\xff')"))
    with pytest.raises(TaskRunnerProtocolError, match='UTF-8'):
        runner.run(TaskReplayRequest.from_fixture(_fixture(), _fixture().messages))


def test_runner_passes_empty_argument_and_environment_value_verbatim():
    script = "import json,os,sys; assert sys.argv[1] == ''; assert os.environ['CHECK'] == ''; json.dump({'score':1.0,'passed':True},sys.stdout)"
    runner = SubprocessTaskRunner((sys.executable, '-c', script, ''), environment={'CHECK': ''})
    fixture = _fixture()
    result = runner.run(TaskReplayRequest.from_fixture(fixture, fixture.messages))
    assert result.passed
