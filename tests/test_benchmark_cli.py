from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_benchmark_cli_keeps_runner_evidence_without_promoting_composite(
    tmp_path: Path,
):
    fixture = tmp_path / "trace.json"
    fixture.write_text(
        json.dumps(
            {
                "description": "executable task",
                "messages": [{"role": "assistant", "content": "important constraint"}, {"role": "user", "content": "Run the task."}],
            }
        ),
        encoding="utf-8",
    )
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "name": "task-suite",
                "fixtures": [
                    {
                        "path": fixture.name,
                        "expected_terms": ["important"],
                        "task": {"expected_action": "edit"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    runner = tmp_path / "runner.py"
    runner.write_text(
        """\
import json
import sys

request = json.load(sys.stdin)
passed = request["task"].get("expected_action") == "edit"
json.dump(
    {"score": 1.0 if passed else 0.0, "passed": passed, "details": {"action": "edit"}},
    sys.stdout,
)
""",
        encoding="utf-8",
    )
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            str(project_root / "benchmarks" / "run_benchmark.py"),
            "--json",
            "--repeat",
            "1",
            "--suite",
            str(suite),
            "--strategies",
            "identity,legroom",
            "--task-runner-command",
            f"{sys.executable} {runner}",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=project_root,
    )

    report = json.loads(completed.stdout)
    assert len(report["points"]) == 2
    assert report["metadata"]["corpus_sha256"]
    assert report["metadata"]["source_sha256"]
    assert report["metadata"]["repeat"] == 1
    assert report["metadata"]["strategy_definitions"]["legroom"]["configuration_recorded"] is True
    assert report["metadata"]["evaluator"]["implementation"].endswith("CompositeTaskEvaluator")
    assert all(point["quality_evidence"] == "heuristic" for point in report["points"])
    for point in report["points"]:
        components = point["task_details"]["evaluations"]
        verified = [component for component in components if component["kind"] == "task_verified"]
        assert len(verified) == 1
        assert verified[0]["passed"] is True
        assert verified[0]["details"]["action"] == "edit"
    assert all(point["task_passed"] for point in report["points"])


def test_budget_sweep_cli_reports_targets_feasibility_and_provenance():
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run([
        sys.executable, "benchmarks/run_benchmark.py", "--json", "--repeat", "1",
        "--budget-fractions", "0.25,0.5", "--strategies", "identity,head_tail_budget",
    ], cwd=project_root, capture_output=True, text=True, check=True)
    reports = json.loads(completed.stdout)["budget_sweep"]
    assert len(reports) == 2
    for report in reports:
        assert report["metadata"]["corpus_sha256"]
        assert report["metadata"]["source_sha256"]
        assert report["metadata"]["dependency_versions"]["tiktoken"]
        for point in report["points"]:
            assert point["budget_met"] == (point["tokens_after"] <= point["token_budget"])
    assert reports[0]["metadata"]["source_sha256"] == reports[1]["metadata"]["source_sha256"]


def test_budget_sweep_cli_rejects_invalid_fraction():
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run([
        sys.executable, "benchmarks/run_benchmark.py", "--budget-fractions", "0,0.5",
    ], cwd=project_root, capture_output=True, text=True)
    assert completed.returncode == 2
    assert "retained fractions" in completed.stderr


def test_local_ml_benchmark_rejects_missing_artifacts_without_emitting_results(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run([
        sys.executable, 'benchmarks/run_ml_benchmark.py', '--json',
        '--model-path', str(tmp_path / 'missing.onnx'),
        '--tokenizer-path', str(tmp_path / 'missing-tokenizer.json'),
    ], cwd=project_root, capture_output=True, text=True)
    assert completed.returncode == 2
    assert completed.stdout == ''
    assert 'local ML inference is unavailable' in completed.stderr


@pytest.mark.parametrize('option,value', [
    ('--retention-threshold', 'nan'), ('--retention-threshold', '1.1'),
    ('--min-compression-ratio', '1'), ('--min-compression-ratio', '-0.1'),
])
def test_local_ml_benchmark_rejects_invalid_settings_before_artifact_access(tmp_path, option, value):
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run([
        sys.executable, 'benchmarks/run_ml_benchmark.py', '--json', option, value,
        '--model-path', str(tmp_path / 'missing.onnx'),
    ], cwd=project_root, capture_output=True, text=True)
    assert completed.returncode == 2
    assert completed.stdout == ''
    assert option + ' must be finite' in completed.stderr
    assert 'local ML inference is unavailable' not in completed.stderr


@pytest.mark.parametrize('budgeted', [False, True])
@pytest.mark.parametrize('drop_evidence', [False, True])
def test_external_compressor_cli_uses_same_grader_and_reports_unmet_budget(tmp_path, budgeted, drop_evidence):
    import shlex

    fixture = tmp_path / 'trace.json'
    fixture.write_text(json.dumps({'description': 'external baseline', 'messages': [
        {'role': 'assistant', 'content': 'Source evidence. ' * 100},
        {'role': 'user', 'content': 'Summarize.'},
    ]}))
    suite = tmp_path / 'suite.json'
    suite.write_text(json.dumps({'schema_version': 1, 'name': 'external',
                                 'fixtures': [{'path': fixture.name, 'expected_terms': ['Source evidence']}]}))
    runner = tmp_path / 'baseline.py'
    output_expression = "[]" if drop_evidence else "r['messages']"
    runner.write_text("import json,sys\nr=json.load(sys.stdin)\njson.dump({'messages':" + output_expression + "},sys.stdout)\n")
    command = shlex.join([sys.executable, str(runner)])
    args = [sys.executable, 'benchmarks/run_benchmark.py', '--json', '--repeat', '1', '--suite', str(suite),
            '--strategies', 'external', '--external-compressor-command', f'external={command}']
    if budgeted:
        args += ['--budget-fractions', '0.25']
    completed = subprocess.run(args, cwd=Path(__file__).parents[1], capture_output=True, text=True, check=True)
    document = json.loads(completed.stdout)
    report = document['budget_sweep'][0] if budgeted else document
    point, = report['points']
    assert point['quality_evidence'] == 'heuristic'
    if drop_evidence:
        assert point['tokens_after'] == 0
        assert point['task_passed'] is False
        assert point['invariant_score'] < 1
    else:
        assert point['tokens_after'] == point['tokens_before']
        assert point['task_passed']
    if budgeted:
        assert point['budget_met'] is drop_evidence
    configuration = report['metadata']['strategy_definitions']['external']['external_compressor_config']
    assert configuration['command'] == [sys.executable, str(runner)]
    assert configuration['protocol'] == 'compressor_json_stdio_v1'
    assert bool(report['qualified_quality_token_frontier']) is (not drop_evidence and not budgeted)


@pytest.mark.parametrize('options, diagnostic', [
    ([], 'local semantic inference unavailable'),
    (['--threshold', 'nan'], 'threshold must be finite'),
    (['--threshold', '1.1'], 'threshold must be finite'),
    (['--repeat', '0'], 'repeat must be positive'),
])
def test_semantic_benchmark_refuses_unmeasured_results(tmp_path, options, diagnostic):
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run([
        sys.executable, 'benchmarks/run_semantic_benchmark.py', *options,
        '--model-path', str(tmp_path / 'missing.onnx'),
        '--tokenizer-path', str(tmp_path / 'missing-tokenizer.json'),
    ], cwd=project_root, capture_output=True, text=True)
    assert completed.returncode == 2
    assert completed.stdout == ''
    assert diagnostic in completed.stderr
