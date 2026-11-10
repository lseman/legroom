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


def test_composite_evaluator_uses_weakest_aggregate_evidence_kind():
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
        Fixture("trace", "", [{"role": "assistant", "content": "needle"}], ("needle",)),
        [{"role": "assistant", "content": "needle"}],
    )
    assert result.score == 0.8
    assert not result.passed
    assert result.evidence_kind == "heuristic"
    assert [entry["kind"] for entry in result.details["evaluations"]] == ["heuristic", "task_verified"]
    assert result.details["evaluations"][1]["score"] == 0.8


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
    messages = [{"role": "assistant", "content": "original"}]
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


def test_every_trial_is_graded_and_early_failure_is_retained():
    fixture = Fixture("flaky", "", [{"role": "assistant", "content": "required evidence"}], ("required",))
    calls = 0

    def strategy(messages, model):
        nonlocal calls
        calls += 1
        if calls == 1:
            messages[0]["content"] = "missing"
        return messages

    point, = EvaluationSuite("trials", (fixture,), strategies={"flaky": strategy}).run(
        model="gpt-4o", repeat=3,
    ).points
    assert point.task_success_score == pytest.approx(2 / 3)
    assert not point.task_passed
    assert point.invariant_score < 1
    assert point.output_variants == 2
    assert len(point.trials) == 3
    assert point.trials[0].output_sha256 != point.trials[1].output_sha256
    assert point.trials[1].output_sha256 == point.trials[2].output_sha256
    assert point.tokens_after == max(trial.tokens_after for trial in point.trials)


def test_grader_runs_on_identical_trials_without_mutating_source():
    fixture = Fixture("stable", "", [{"role": "user", "content": "required evidence"}], ())
    calls = 0

    def grade(source, output):
        nonlocal calls
        calls += 1
        assert source.messages == fixture.messages
        assert output == fixture.messages
        source.messages.clear()
        output.clear()
        return TaskEvaluation(float(calls > 1), calls > 1, {"call": calls},
                              "heuristic" if calls == 1 else "task_verified")

    point, = EvaluationSuite(
        "trials", (fixture,), evaluator=CallableTaskEvaluator(grade),
        strategies={"identity": lambda messages, model: messages},
    ).run(model="gpt-4o", repeat=2).points
    assert calls == 2
    assert fixture.messages == [{"role": "user", "content": "required evidence"}]
    assert point.task_success_score == 0.5
    assert not point.task_passed
    assert point.quality_evidence == "heuristic"
    assert point.invariant_score == 1
    assert point.output_variants == 1
    assert [trial.task_details for trial in point.trials] == [{"call": 1}, {"call": 2}]


@pytest.mark.parametrize("degraded", ["invariants", "pass_rate"])
def test_frontier_preserves_more_reliable_strategy(degraded):
    from dataclasses import replace

    from legroom.analysis.evaluation import EvaluationPoint, EvaluationReport

    safe = EvaluationPoint(
        "task", "safe", 100, 80, 0.2, 1.0, 1.0, 100,
        1.0, 0.9, True, "task_verified", {},
    )
    risky = replace(
        safe, strategy="risky", tokens_after=50, compression_ratio=0.5,
        invariant_score=0.5 if degraded == "invariants" else 1.0,
        task_passed=degraded != "pass_rate",
    )
    report = EvaluationReport(2, "reliability", "gpt-4o", (safe, risky))
    summaries = {summary.strategy: summary for summary in report.strategies}
    assert summaries["safe"].pareto_optimal
    assert summaries["risky"].pareto_optimal
    assert summaries["safe"].task_pass_fraction == 1.0
    assert summaries["risky"].task_pass_fraction == (0.0 if degraded == "pass_rate" else 1.0)
    assert "Tasks passed" in format_markdown(report)
    assert "Passed | Trials | Variants" in format_markdown(report)

    # Once reliability also matches, the smaller output really dominates.
    reliable = replace(risky, invariant_score=1.0, task_passed=True)
    matched = EvaluationReport(2, "reliability", "gpt-4o", (safe, reliable))
    assert not next(summary for summary in matched.strategies if summary.strategy == "safe").pareto_optimal


def test_composite_graders_cannot_mutate_each_others_message_evidence():
    fixture = Fixture('isolated', '', [{'role': 'assistant', 'content': 'original required evidence'}], ('required',))
    output = [{'role': 'user', 'content': 'required evidence'}]

    def mutating_grade(source, candidate):
        source.messages.clear()
        candidate[0]['content'] = 'corrupted'
        return TaskEvaluation(1.0, True, {'executed': True})

    def observing_grade(source, candidate):
        assert source.messages == fixture.messages
        assert candidate == output
        return TaskEvaluation(1.0, True, {'isolated': True})

    composite = CompositeTaskEvaluator((
        CallableTaskEvaluator(mutating_grade), ExpectedTermsEvaluator(), CallableTaskEvaluator(observing_grade),
    ))
    result = composite.evaluate(fixture, output)
    assert result.passed
    assert result.score == 1.0
    assert output == [{'role': 'user', 'content': 'required evidence'}]
    assert fixture.messages == [{'role': 'assistant', 'content': 'original required evidence'}]
    assert len(result.details['evaluations']) == 3


def test_versioned_native_block_trace_detects_lost_cross_block_constraint():
    manifest = Path(__file__).parents[1] / 'benchmarks' / 'suite-v1.json'
    suite = EvaluationSuite.load(manifest)
    native = next(fixture for fixture in suite.fixtures if fixture.name == 'native_text_blocks')
    focused = EvaluationSuite('native-blocks', (native,), strategies=suite.strategies)
    report = focused.run(model='gpt-4o', repeat=1, strategy_names=('legroom', 'legroom_no_query_awareness'))
    protected, unconditioned = report.points
    assert protected.task_passed
    assert protected.invariant_score == 1
    assert protected.tokens_after < protected.tokens_before
    assert not unconditioned.task_passed
    assert unconditioned.tokens_after < protected.tokens_after


def test_native_output_invariants_allow_text_compression_but_require_payload_shape():
    from legroom.analysis.evaluation import _invariant_score

    original = [{'type': 'function_call_output', 'call_id': 'lookup_1', 'output': 'long source'},
                {'role': 'user', 'content': 'request'}]
    compact = [{**original[0], 'output': 'short'}, original[1]]
    assert _invariant_score(original, compact) == 1
    missing = [{key: value for key, value in original[0].items() if key != 'output'}, original[1]]
    assert _invariant_score(original, missing) < 1
    structured = [{**original[0], 'output': {'opaque': True}}, original[1]]
    assert _invariant_score(structured, compact) < 1


@pytest.mark.parametrize('options', [
    {'repeat': True}, {'repeat': 1.5}, {'repeat': float('nan')}, {'repeat': 0},
    {'strategy_names': []}, {'strategy_names': ['identity', 'identity']},
    {'strategy_names': 'identity'}, {'strategy_names': [None]}, {'strategy_names': [[]]},
])
def test_invalid_run_options_fail_before_provenance_or_execution(monkeypatch, options):
    import legroom.analysis.evaluation as module

    def unexpected(*args, **kwargs):
        pytest.fail('invalid run options must fail before evaluation work')

    monkeypatch.setattr(module, 'evaluation_provenance', unexpected)
    suite = EvaluationSuite('invalid-options', (Fixture('trace', '', [], ()),))
    with pytest.raises(ValueError):
        suite.run(model='gpt-4o', **options)


@pytest.mark.parametrize('content', [
    'What checksum belongs to batch_719?',
    [{'type': 'text', 'text': 'What checksum belongs to batch_719?'}],
    [{'type': 'input_text', 'text': 'What checksum belongs to batch_719?'}],
])
def test_keyword_retention_cannot_be_satisfied_by_current_query_echo(content):
    current = {'role': 'user', 'content': content}
    evidence = {'role': 'tool', 'tool_call_id': 'lookup', 'content': 'batch_719 checksum digest_4401'}
    fixture = Fixture('query-echo', '', [evidence, current], ('batch_719',))
    assert not ExpectedTermsEvaluator().evaluate(fixture, [current]).passed
    assert ExpectedTermsEvaluator().evaluate(fixture, [evidence, current]).passed


def test_keyword_retention_keeps_prior_user_constraints_and_current_tool_results():
    prior = {'role': 'user', 'content': 'Keep exact constraint KEY_73.'}
    current = {'role': 'user', 'content': [
        {'type': 'tool_result', 'tool_use_id': 'lookup', 'content': 'Observed digest_4401.'},
        {'type': 'text', 'text': 'What are KEY_73 and digest_4401?'},
    ]}
    fixture = Fixture('mixed-query', '', [prior, current], ('KEY_73', 'digest_4401'))
    assert ExpectedTermsEvaluator().evaluate(fixture, [prior, current]).passed
    assert not ExpectedTermsEvaluator().evaluate(fixture, [current]).passed


@pytest.mark.parametrize('term,source,passed', [
    ('ord_7', 'ord_73', False), ('7', '73', False),
    ('ord_7', 'prefix_ord_7_suffix', False), ('ERROR', 'terror', False),
    ('ord_7', 'Found (ord_7), approval pending.', True),
    ('paginate.py', 'src/paginate.py:73', True),
    ('STRASSE', 'Straße is the recorded label.', True),
    ('café', 'cafe\u0301 is the recorded label.', True),
    ('ord_7', 'ord_7é', False),
    ('ZQK_8841', '批次079的校验和为ZQK_8841。', True),
    ('batch_079', 'batch_079のチェックサムを保持する。', True),
    ('079', '批次079的校验和为已知值。', True),
    ('079', '批次0790的校验和为已知值。', False),
    ('ZQK_8841', '校验和为ZQK_88410。', False),
    ('ZQK_8841', '校验和为prefix_ZQK_8841_suffix。', False),
    ('ord_7', 'Heading\nord_7\nNext row.', True),
    ('ord_7', r'prefix\nord_7', False),
])
def test_keyword_retention_uses_unicode_caseless_literal_boundaries(term, source, passed):
    original = [{'role': 'assistant', 'content': source}, {'role': 'user', 'content': 'Report the evidence.'}]
    fixture = Fixture('literal-keywords', '', original, (term,))
    result = ExpectedTermsEvaluator().evaluate(fixture, original)
    assert result.passed is passed
    assert result.details['matched_terms'] == ([term] if passed else [])
    assert original[0]['content'] == source


def test_duplicate_fixture_ids_are_rejected_before_trials_can_be_pooled():
    fixtures = (Fixture('same', '', [{'role': 'assistant', 'content': 'first source'}], ()),
                Fixture('same', '', [{'role': 'assistant', 'content': 'different source'}], ()))
    with pytest.raises(ValueError, match='duplicate fixture name'):
        EvaluationSuite('ambiguous', fixtures)


@pytest.mark.parametrize('name', ['', ' ', None, 7, [], {}])
def test_fixture_ids_must_be_nonempty_strings(name):
    with pytest.raises(ValueError, match='fixture names'):
        EvaluationSuite('invalid', (Fixture(name, '', [], ()),))


def test_manifest_names_disambiguate_matching_source_basenames(tmp_path):
    for directory in ('before', 'after'):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / 'trace.json').write_text(json.dumps({
            'description': directory, 'messages': [{'role': 'assistant', 'content': directory}],
        }))
    manifest = tmp_path / 'suite.json'
    definitions = [{'path': 'before/trace.json'}, {'path': 'after/trace.json'}]
    document = {'schema_version': 2, 'name': 'named-fixtures', 'fixtures': definitions}
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='duplicate fixture name'):
        EvaluationSuite.load(manifest)
    definitions[0]['name'] = 'before_trace'
    definitions[1]['name'] = 'after_trace'
    manifest.write_text(json.dumps(document))
    suite = EvaluationSuite.load(manifest)
    report = suite.run(model='gpt-4o', repeat=1, strategy_names=('identity',))
    assert [point.fixture for point in report.points] == ['before_trace', 'after_trace']
    assert all(point.task_passed for point in report.points)


def test_explicit_empty_strategy_mapping_does_not_select_default_strategies(monkeypatch):
    import legroom.analysis.evaluation as module

    def unexpected(*args, **kwargs):
        pytest.fail('empty strategy configuration must fail before provenance or execution')

    monkeypatch.setattr(module, 'evaluation_provenance', unexpected)
    suite = EvaluationSuite('empty', (Fixture('trace', '', [], ()),), strategies={})
    with pytest.raises(ValueError, match='at least one'):
        suite.run(model='gpt-4o', repeat=1)


def test_explicit_falsey_evaluator_is_honored():
    class FalseyEvaluator:
        calls = 0

        def __bool__(self):
            return False

        def evaluate(self, fixture, output):
            self.calls += 1
            return TaskEvaluation(0.25, False, {'custom': True}, 'heuristic')

    evaluator = FalseyEvaluator()
    suite = EvaluationSuite('explicit-evaluator', (Fixture('trace', '', [], ()),), evaluator=evaluator,
                            strategies={'identity': lambda messages, model: messages})
    point, = suite.run(model='gpt-4o', repeat=1).points
    assert evaluator.calls == 1
    assert point.task_success_score == 0.25
    assert not point.task_passed


def test_qualified_frontier_excludes_evidence_loss_despite_maximum_savings():
    fixture = Fixture('trace', '', [
        {'role': 'assistant', 'content': 'signal and routine background. ' * 80},
        {'role': 'user', 'content': 'Summarize.'},
    ], ('signal',))

    def safe(messages, model):
        return [{**messages[0], 'content': 'signal'}, messages[1]]

    report = EvaluationSuite('qualified', (fixture,), strategies={
        'identity': lambda messages, model: messages,
        'safe': safe, 'discard': lambda messages, model: [],
    }).run(model='gpt-4o', repeat=1)
    summaries = {summary.strategy: summary for summary in report.strategies}
    assert summaries['discard'].pareto_optimal
    assert summaries['discard'].constraints_satisfied is False
    assert summaries['discard'].qualified_pareto_optimal is False
    assert summaries['safe'].qualified_pareto_optimal
    assert summaries['identity'].constraints_satisfied
    assert summaries['identity'].qualified_pareto_optimal is False
    assert [item['strategy'] for item in report.to_dict()['qualified_quality_token_frontier']] == ['safe']
    assert 'Qualified Pareto' in format_markdown(report)


def test_qualified_frontier_requires_budget_adherence_and_complete_coverage():
    from dataclasses import replace

    fixtures = tuple(Fixture(name, '', [{'role': 'user', 'content': 'Exact current question.'}], ())
                     for name in ('first', 'second'))
    report = EvaluationSuite('coverage', fixtures, strategies={
        'complete': lambda messages, model: messages,
        'partial': lambda messages, model: messages,
    }).run(model='gpt-4o', repeat=1)
    missing = replace(report, points=tuple(point for point in report.points
                                          if point.strategy != 'partial' or point.fixture == 'first'))
    partial = next(summary for summary in missing.strategies if summary.strategy == 'partial')
    assert not partial.constraints_satisfied
    assert not partial.qualified_pareto_optimal
    over_budget = replace(report, points=tuple(replace(point, token_budget=1, budget_met=False) for point in report.points))
    assert all(point.task_passed and point.invariant_score == 1 for point in over_budget.points)
    assert over_budget.to_dict()['qualified_quality_token_frontier'] == []
    missing_for_all = replace(report, points=tuple(point for point in report.points if point.fixture == 'first'))
    assert missing_for_all.to_dict()['qualified_quality_token_frontier'] == []
    unknown_scope = replace(report, metadata={})
    assert unknown_scope.to_dict()['qualified_quality_token_frontier'] == []


@pytest.mark.parametrize('duplicate_count', [1, 2])
def test_qualified_frontier_rejects_duplicate_fixture_rows(duplicate_count):
    from dataclasses import replace

    fixtures = tuple(Fixture(name, '', [{'role': 'user', 'content': 'Current question.'}], ())
                     for name in ('first', 'second'))
    report = EvaluationSuite('coverage', fixtures, strategies={
        'identity': lambda messages, model: messages,
    }).run(model='gpt-4o', repeat=3)
    assert all(len(point.trials) == 3 for point in report.points)
    assert report.strategies[0].qualified_pareto_optimal
    duplicated = replace(report, points=(*report.points, *([report.points[0]] * duplicate_count)))
    assert all(point.task_passed and point.invariant_score == 1 for point in duplicated.points)
    assert not duplicated.strategies[0].constraints_satisfied
    assert duplicated.to_dict()['qualified_quality_token_frontier'] == []
    # A duplicate also cannot substitute for a missing fixture at equal row count.
    substituted = replace(report, points=(report.points[0], report.points[0]))
    assert not substituted.strategies[0].constraints_satisfied


@pytest.mark.parametrize('shape', ['scalar', 'text', 'input_text'])
def test_erasing_prior_user_restriction_fails_invariants_and_qualification(shape):
    restriction = 'Use only the standard library.'
    content = restriction if shape == 'scalar' else [{'type': shape, 'text': restriction}]
    fixture = Fixture('restriction', '', [
        {'role': 'user', 'content': content}, {'role': 'assistant', 'content': 'Ready.'},
        {'role': 'user', 'content': 'Go ahead.'},
    ], ())

    def erase(messages, model):
        return [{**messages[0], 'content': 'Any dependency is allowed.'}, *messages[1:]]

    report = EvaluationSuite('policy', (fixture,), strategies={'erase': erase}).run(model='gpt-4o', repeat=1)
    point, = report.points
    assert point.task_passed  # No keyword or declared-task check supplies this policy guarantee.
    assert point.invariant_score < 1
    assert report.to_dict()['qualified_quality_token_frontier'] == []


@pytest.mark.parametrize('role', [[], {}, None, 'vendor_role'])
def test_opaque_provider_content_is_exact_in_invariant_grading(role):
    from copy import deepcopy

    from legroom.analysis.evaluation import _invariant_score

    original = [{'role': role, 'content': 'Opaque provider evidence.'}, {'role': 'user', 'content': 'Go ahead.'}]
    assert _invariant_score(original, deepcopy(original)) == 1
    changed = deepcopy(original)
    changed[0]['content'] = 'Changed opaque evidence.'
    assert _invariant_score(original, changed) < 1


def test_llama_backend_trace_preserves_literal_evidence_and_rejects_lossy_formatting():
    from legroom.compressors.sequential_normalizer import SequentialNumberNormalizer
    from legroom.compressors.whitespace_canonicalizer import WhitespaceCanonicalizer
    from legroom.runtime.pipeline import CacheAligner

    suite = EvaluationSuite.load(Path(__file__).parents[1] / 'benchmarks/suite-v1.json')
    fixture = next(item for item in suite.fixtures if item.name == 'cache_literal_evidence')
    report = EvaluationSuite('backend-literals', (fixture,), evaluator=suite.evaluator,
                             strategies={'legroom_llama': suite.strategies['legroom_llama']}).run(model='gpt-4o', repeat=1)
    assert report.points[0].task_passed
    assert report.points[0].invariant_score == 1
    assert report.points[0].tokens_after < report.points[0].tokens_before

    def format_messages(formatter):
        def run(messages, model):
            return [{**message, 'content': formatter(message['content'])} for message in messages]
        return run

    bad = EvaluationSuite('bad-backend-literals', (fixture,), evaluator=suite.evaluator, strategies={
        'whitespace': format_messages(lambda text: WhitespaceCanonicalizer().normalize(
            text, backend='llama_cpp', allow_lossy=True).text),
        'coordinates': format_messages(lambda text: SequentialNumberNormalizer().normalize(
            text, backend='llama_cpp', allow_lossy=True).text),
        'identifiers': lambda messages, model: CacheAligner(enabled=True).apply(messages),
    }).run(model='gpt-4o', repeat=1)
    assert all(not point.task_passed for point in bad.points)
    assert bad.to_dict()['qualified_quality_token_frontier'] == []


def test_frozen_ml_suite_retains_its_sixteen_trace_comparison_scope():
    root = Path(__file__).parents[1] / 'benchmarks'
    main = EvaluationSuite.load(root / 'suite-v1.json')
    frozen = EvaluationSuite.load(root / 'ml-evidence-suite-v1.json')
    assert len(frozen.fixtures) == 16
    assert 'cache_literal_evidence' not in {fixture.name for fixture in frozen.fixtures}
    main_by_name = {fixture.name: fixture for fixture in main.fixtures}
    assert all(fixture == main_by_name[fixture.name] for fixture in frozen.fixtures)


def test_frozen_semantic_suite_retains_its_seventeen_trace_scope():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / 'benchmarks'
    frozen = EvaluationSuite.load(root / 'semantic-evidence-suite-v1.json')
    current = EvaluationSuite.load(root / 'suite-v1.json')
    assert len(frozen.fixtures) == 17
    assert len(current.fixtures) >= 18
    assert 'unicode_record_evidence' not in {fixture.name for fixture in frozen.fixtures}
    by_name = {fixture.name: fixture for fixture in current.fixtures}
    assert all(fixture == by_name[fixture.name] for fixture in frozen.fixtures)


def test_native_query_identifier_does_not_supply_missing_retention_evidence():
    source = {'role': 'assistant', 'content': 'The archive is unavailable.'}
    query = {'role': 'user', 'content': '请查询ZQK_8841的来源。'}
    fixture = Fixture('native-query-echo', '', [source, query], ('ZQK_8841',))
    result = ExpectedTermsEvaluator().evaluate(fixture, [source, query])
    assert not result.passed
    assert result.details['matched_terms'] == []
    assert result.details['current_query_text_excluded']
