from __future__ import annotations

import json
from pathlib import Path

import pytest

from legroom.analysis.evaluation import (
    CallableTaskEvaluator,
    CompositeTaskEvaluator,
    EvaluationSuite,
    ExpectedTermsEvaluator,
    Fixture,
    QualityEvidence,
    TaskEvaluation,
    format_markdown,
)


def test_versioned_evaluation_suite_runs(tmp_path: Path):
    (tmp_path / "trace.json").write_text(
        json.dumps({"description": "small trace", "messages": [{"role": "user", "content": "important term"}]}),
        encoding="utf-8",
    )
    manifest = tmp_path / "suite.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "name": "test-v1", "fixtures": [{"path": "trace.json", "expected_terms": ["important"]}]}),
        encoding="utf-8",
    )
    report = EvaluationSuite.load(manifest).run(model="gpt-4o", repeat=1)
    assert report.schema_version == 2
    assert {point.strategy for point in report.points} == {"identity", "recent_window", "head_tail", "legroom"}
    assert all(0 <= point.task_success_score <= 1 for point in report.points)
    assert len(report.strategies) == 4
    assert any(summary.pareto_optimal for summary in report.strategies)
    assert "quality_token_frontier" in report.to_dict()
    assert "| Fixture | Strategy |" in format_markdown(report)
    assert all(point.quality_evidence == "heuristic" for point in report.points)


def test_evaluation_rejects_unknown_schema(tmp_path: Path):
    manifest = tmp_path / "suite.json"
    manifest.write_text('{"schema_version": 3}', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        EvaluationSuite.load(manifest)


def test_evaluation_runs_executable_downstream_callback(tmp_path: Path):
    (tmp_path / "trace.json").write_text(
        json.dumps({"description": "task", "messages": [{"role": "user", "content": "x"}]}),
        encoding="utf-8",
    )
    manifest = tmp_path / "suite.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "name": "tasks", "fixtures": [{"path": "trace.json"}]}),
        encoding="utf-8",
    )
    calls: list[str] = []

    def execute(fixture, output):
        calls.append(fixture.name)
        return TaskEvaluation(0.75, False, {"tests_passed": 3, "tests_total": 4})

    report = EvaluationSuite.load(
        manifest, evaluator=CallableTaskEvaluator(execute)
    ).run(model="gpt-4o", repeat=1)
    assert calls == ["trace"] * 4
    assert all(point.task_success_score == 0.75 for point in report.points)
    assert all(point.task_details["tests_passed"] == 3 for point in report.points)
    assert all(point.quality_evidence == "task_verified" for point in report.points)


def test_schema_v2_declares_exact_checks_and_ablation_strategies(tmp_path: Path):
    messages = [
        {"role": "tool", "tool_call_id": "call_1", "content": {"status": "cancelled"}},
        {"role": "user", "content": "continue"},
    ]
    (tmp_path / "trace.json").write_text(
        json.dumps({"description": "structured trace", "messages": messages}),
        encoding="utf-8",
    )
    manifest = tmp_path / "suite.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "name": "structured-v2",
                "fixtures": [
                    {
                        "path": "trace.json",
                        "checks": [
                            {
                                "name": "tool result remains exact",
                                "path": [0, "content", "status"],
                                "expected": "cancelled",
                            }
                        ],
                    }
                ],
                "strategies": [
                    {
                        "name": "legroom_no_dedup",
                        "base": "legroom",
                        "config": {"cross_turn_dedup_enabled": False},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    suite = EvaluationSuite.load(manifest)
    report = suite.run(
        model="gpt-4o", repeat=1, strategy_names=("identity", "legroom_no_dedup")
    )
    assert {point.strategy for point in report.points} == {
        "identity",
        "legroom_no_dedup",
    }
    assert all(point.task_passed for point in report.points)
    assert all(point.quality_evidence == "heuristic" for point in report.points)


def test_evidence_rejects_unknown_numeric_claims():
    with pytest.raises(ValueError, match="unknown"):
        QualityEvidence("unknown", 1.0, True, {})


def test_composite_evaluator_keeps_strongest_evidence_kind():
    evaluator = CompositeTaskEvaluator(
        (
            ExpectedTermsEvaluator(),
            CallableTaskEvaluator(
                lambda _fixture, _output: TaskEvaluation(
                    0.8, False, {"exit_code": 1}, "task_verified"
                )
            ),
        )
    )
    result = evaluator.evaluate(
        Fixture("trace", "", [{"role": "user", "content": "needle"}], ("needle",)),
        [{"role": "user", "content": "needle"}],
    )
    assert result.score == 0.8
    assert not result.passed
    assert result.evidence_kind == "task_verified"


def test_contains_check_requires_relationship_in_one_scoped_payload():
    from legroom.analysis.evaluation import DeclaredCheck, DeclaredChecksEvaluator

    fixture = Fixture("association", "", [], (), (
        DeclaredCheck("order payment association", (0, "content"),
                      "order_id=ord_19 payment_ref=pay_731", "contains"),
    ))
    evaluator = DeclaredChecksEvaluator()
    correct = [{"role": "tool", "content": "INFO order_id=ord_19 payment_ref=pay_731 amount=82"}]
    disconnected = [{"role": "tool", "content": "order_id=ord_19 payment_ref=pay_002"},
                    {"role": "tool", "content": "order_id=ord_20 payment_ref=pay_731"}]
    assert evaluator.evaluate(fixture, correct).passed
    assert not evaluator.evaluate(fixture, disconnected).passed
    assert evaluator.evaluate(fixture, correct).evidence_kind == "heuristic"


def test_contains_checks_validate_their_contract():
    from legroom.analysis.evaluation import DeclaredCheck

    for expected in (None, 7, "", []):
        with pytest.raises(ValueError, match="non-empty"):
            DeclaredCheck("invalid", (), expected, "contains")
    with pytest.raises(ValueError, match="match"):
        DeclaredCheck("invalid", (), "x", "regex")


def test_invariants_require_structural_fields_on_same_message():
    from legroom.analysis.evaluation import _invariant_score

    original = [
        {"role": "tool", "tool_call_id": "a", "name": "alpha", "content": "1"},
        {"role": "tool", "tool_call_id": "b", "name": "beta", "content": "2"},
        {"role": "user", "content": "continue"},
    ]
    swapped = [
        {**original[0], "name": "beta"}, {**original[1], "name": "alpha"}, original[-1]
    ]
    assert _invariant_score(original, original) == 1
    assert _invariant_score(original, swapped) < 1
    assert _invariant_score([original[0], original[0]], [original[0]]) < 1


def test_suite_isolates_mutating_strategies_and_repeat_trials():
    messages = [{"role": "user", "content": "original"}]
    fixture = Fixture("isolation", "", messages, ("original",))
    calls = []

    def mutate(source, model):
        calls.append(source[0]["content"])
        source[0]["content"] = "changed"
        return source

    report = EvaluationSuite("isolated", (fixture,), strategies={
        "mutating": mutate, "identity": lambda source, model: source,
    }).run(model="gpt-4o", repeat=2)
    assert calls == ["original", "original"]
    assert messages[0]["content"] == "original"
    assert not report.points[0].task_passed
    assert report.points[1].task_passed


def test_python_ast_checks_reject_broken_code_even_when_keywords_survive():
    from legroom.analysis.evaluation import DeclaredCheck, DeclaredChecksEvaluator

    source = 'def compute(value):\n    return "important literal", value + 1\n'
    fixture = Fixture("python", "", [], ("important literal",), (
        DeclaredCheck("valid Python structure", (0, "content"), source, "python_ast"),
    ))
    evaluator = DeclaredChecksEvaluator()
    equivalent = [{"role": "tool", "content": 'def compute (value ):\n    return "important literal",value +1\n'}]
    corrupted = [{"role": "tool", "content": 'def compute(value):\nreturn "important literal", value + 1\n'}]
    assert evaluator.evaluate(fixture, equivalent).passed
    assert not evaluator.evaluate(fixture, corrupted).passed
    assert ExpectedTermsEvaluator().evaluate(fixture, corrupted).passed


def test_json_roundtrip_checks_detect_type_relationship_and_count_loss():
    from legroom.analysis.evaluation import DeclaredCheck, DeclaredChecksEvaluator, Fixture
    from legroom.compressors.smart_crusher import SmartCrusher

    source = json.dumps([{'id': index, 'active': True, 'policy': 'Exact approval evidence must remain attached to each identifier.'} for index in range(30)])
    fixture = Fixture('records', '', [], (), (
        DeclaredCheck('all record values', (0, 'content'), source, 'json_records'),
    ))
    evaluator = DeclaredChecksEvaluator()
    packed = SmartCrusher().compress(source).compressed
    assert evaluator.evaluate(fixture, [{'content': packed}]).passed
    for changed in [
        json.loads(source)[:-1],
        [{**item, 'active': 1} for item in json.loads(source)],
        [{**item, 'id': 0} for item in json.loads(source)],
    ]:
        assert not evaluator.evaluate(fixture, [{'content': json.dumps(changed)}]).passed


def test_json_roundtrip_checks_preserve_precision_and_reject_duplicate_keys():
    from legroom.analysis.evaluation import DeclaredCheck, DeclaredChecksEvaluator, Fixture

    source = '[{"amount":1.234567890123456789,"id":"A"}]'
    fixture = Fixture('precision', '', [], (), (
        DeclaredCheck('exact numeric value', (0, 'content'), source, 'json_records'),
    ))
    evaluator = DeclaredChecksEvaluator()
    assert evaluator.evaluate(fixture, [{'content': source}]).passed
    assert not evaluator.evaluate(fixture, [{'content': '[{"amount":1.2345678901234567,"id":"A"}]'}]).passed
    assert not evaluator.evaluate(fixture, [{'content': '[{"amount":1.234567890123456789,"id":"B","id":"A"}]'}]).passed
    zeros = Fixture('signed_zero', '', [], (), (
        DeclaredCheck('signed floating zero', (0, 'content'), '[-0.0]', 'json_records'),
    ))
    assert not evaluator.evaluate(zeros, [{'content': '[0.0]'}]).passed


def test_table_and_diff_checks_restore_source_before_comparison():
    from legroom.analysis.evaluation import DeclaredCheck, DeclaredChecksEvaluator, Fixture
    from legroom.compressors.csv_compressor import CSVCompressor

    source = 'id,policy\n' + ''.join(f'{index},Never rotate do-not-rotate-K73 before approval.\n' for index in range(30))
    fixture = Fixture('table', '', [], (), (
        DeclaredCheck('all cells', (0, 'content'), source, 'table_cells'),
    ))
    evaluator = DeclaredChecksEvaluator()
    assert evaluator.evaluate(fixture, [{'content': CSVCompressor().compress(source).compressed}]).passed
    assert not evaluator.evaluate(fixture, [{'content': source.replace('K73', 'K74', 1)}]).passed
    assert not evaluator.evaluate(fixture, [{'content': 'not a table'}]).passed
    patch = '--- a/policy\n+++ b/policy\n@@ -1 +1 @@\n-old\n+new\n'
    fixture = Fixture('patch', '', [], (), (
        DeclaredCheck('exact patch', (0, 'content'), patch, 'diff_bytes'),
    ))
    packed = json.dumps({'_legroom_diff': 1, 'dictionary': [patch], 'segments': [0]})
    assert evaluator.evaluate(fixture, [{'content': packed}]).passed
    assert not evaluator.evaluate(fixture, [{'content': patch.rstrip()}]).passed


def test_manifest_expected_from_uses_original_fixture_messages(tmp_path):
    from legroom.analysis.evaluation import EvaluationSuite

    fixture = {'description': 'Source checks', 'messages': [{'role': 'tool', 'content': '[{"id":1}]'}]}
    (tmp_path / 'source.json').write_text(json.dumps(fixture))
    manifest = {'schema_version': 2, 'name': 'source-checks', 'fixtures': [{
        'path': 'source.json', 'checks': [{'name': 'all rows', 'path': [0, 'content'],
                                         'match': 'json_records', 'expected_from': [0, 'content']}],
    }]}
    path = tmp_path / 'suite.json'
    path.write_text(json.dumps(manifest))
    suite = EvaluationSuite.load(path)
    assert suite.fixtures[0].declared_checks[0].expected == fixture['messages'][0]['content']
    for reference in [[9, 'content'], [True, 'content'], 'invalid']:
        manifest['fixtures'][0]['checks'][0]['expected_from'] = reference
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError):
            EvaluationSuite.load(path)
