"""In-process graders must obey the same typed contracts as subprocess graders."""

import pytest

from legroom.analysis.evaluation import QualityEvidence, TaskEvaluation
from legroom.analysis.task_replay import TaskRunResult


@pytest.mark.parametrize('result_type', [TaskEvaluation, TaskRunResult])
@pytest.mark.parametrize('score,passed,details', [
    (True, True, {}), ('1', True, {}), (None, True, {}),
    (float('nan'), True, {}), (float('inf'), True, {}),
    (1.0, 'false', {}), (1.0, 1, {}), (1.0, None, {}), (1.0, True, []),
])
def test_scored_results_reject_malformed_callback_values(result_type, score, passed, details):
    with pytest.raises(ValueError):
        result_type(score, passed, details)


@pytest.mark.parametrize('kind,score,passed,details', [
    ('invented', 1.0, True, {}), ('heuristic', True, True, {}),
    ('heuristic', 1.0, 'false', {}), ('heuristic', 1.0, True, []),
])
def test_quality_evidence_rejects_malformed_fields(kind, score, passed, details):
    with pytest.raises(ValueError):
        QualityEvidence(kind, score, passed, details)


def test_task_evaluation_rejects_unsupported_evidence_before_aggregation():
    with pytest.raises(ValueError, match='unsupported'):
        TaskEvaluation(1.0, True, {}, 'invented')
    assert QualityEvidence('unknown', None, None, {}).score is None
    assert TaskRunResult(1, True, {}).passed


@pytest.mark.parametrize('kinds,expected', [
    (('task_verified', 'task_verified'), 'task_verified'),
    (('model_graded', 'task_verified'), 'model_graded'),
    (('heuristic', 'task_verified'), 'heuristic'),
    (('task_verified', 'heuristic'), 'heuristic'),
])
def test_composite_provenance_cannot_promote_weaker_scores(kinds, expected):
    from legroom.analysis.evaluation import CallableTaskEvaluator, CompositeTaskEvaluator, Fixture

    fixture = Fixture('mixed', '', [{'role': 'user', 'content': 'source'}], ())
    graders = [CallableTaskEvaluator(
        lambda _fixture, _output, kind=kind: TaskEvaluation(0.5 if kind == expected else 1.0, True, {}, kind)
    ) for kind in kinds]
    nested = CompositeTaskEvaluator((CompositeTaskEvaluator(graders), graders[-1]))
    result = nested.evaluate(fixture, fixture.messages)
    assert result.score == 0.5
    assert result.evidence_kind == expected
    assert result.details['evaluations'][0]['kind'] == expected


@pytest.mark.parametrize('expected,actual', [
    (True, 1), (False, 0), (1, True), (0, False), (1, 1.0),
    (0.0, -0.0), (-0.0, 0.0), ({'reading': -0.0}, {'reading': 0.0}),
    ({'approved': True}, {'approved': 1}),
    ([{'count': 1}], [{'count': True}]),
])
def test_exact_checks_reject_json_type_changes(expected, actual):
    from legroom.analysis.evaluation import DeclaredCheck, DeclaredChecksEvaluator, Fixture

    original = [{'role': 'user', 'content': 'query', 'metadata': expected}]
    fixture = Fixture('typed', '', original, (), (DeclaredCheck('typed value', (0, 'metadata'), expected),))
    result = DeclaredChecksEvaluator().evaluate(fixture, [{'role': 'user', 'content': 'query', 'metadata': actual}])
    assert not result.passed
    assert result.score == 0
    assert DeclaredChecksEvaluator().evaluate(fixture, original).passed


@pytest.mark.parametrize('role', ['assistant', 'system', 'user'])
def test_invariants_reject_type_changes_in_nested_provider_fields(role):
    from legroom.analysis.evaluation import _invariant_score

    original = [{'role': role, 'content': 'exact source', 'metadata': {'approved': True}}]
    changed = [{'role': role, 'content': 'exact source', 'metadata': {'approved': 1}}]
    assert _invariant_score(original, original) == 1
    assert _invariant_score(original, changed) < 1


def test_structural_grader_requires_order_but_allows_inserted_messages():
    from legroom.analysis.evaluation import _invariant_score

    call = {'type': 'function_call', 'call_id': 'read', 'name': 'Read', 'arguments': '{"file_path":"a.py"}'}
    result = {'type': 'function_call_output', 'call_id': 'read', 'output': 'source'}
    current = {'role': 'user', 'content': 'Continue.'}
    original = [call, result, current]
    assert _invariant_score(original, original) == 1
    assert _invariant_score(original, [result, call, current]) < 1
    assert _invariant_score(original, [call, {'role': 'assistant', 'content': 'Inserted note.'}, result, current]) == 1
    assert _invariant_score(original, [*original, {'role': 'user', 'content': 'Different active question.'}]) < 1


def test_structural_grader_matches_policy_content_at_its_ordered_occurrence():
    from legroom.analysis.evaluation import _invariant_score

    original = [
        {'role': 'system', 'content': 'First policy.'},
        {'role': 'system', 'content': 'Second policy.'},
        {'role': 'user', 'content': 'Current question.'},
    ]
    assert _invariant_score(original, original) == 1
    assert _invariant_score(original, [original[1], original[0], original[2]]) < 1


def test_structural_grader_matches_original_policy_after_inserted_retrieval_preamble():
    from legroom.analysis.evaluation import _invariant_score

    original = [{'role': 'system', 'content': 'Original policy.'},
                {'role': 'user', 'content': 'Current question.'}]
    preamble = {'role': 'system', 'content': 'Retrieval tool usage instructions.'}
    assert _invariant_score(original, [preamble, *original]) == 1
    assert _invariant_score(original, [preamble, original[-1]]) < 1
    assert _invariant_score([original[0], original[0], original[-1]], [preamble, *original]) < 1


def test_structural_grader_skips_inserted_user_message_before_exact_prior_constraint():
    from legroom.analysis.evaluation import _invariant_score

    constraint = {'role': 'user', 'content': 'Use only the standard library.'}
    current = {'role': 'user', 'content': 'Go ahead.'}
    note = {'role': 'user', 'content': 'Inserted tool context.'}
    assert _invariant_score([constraint, current], [note, constraint, current]) == 1
    assert _invariant_score([constraint, current], [note, current]) < 1


def test_protected_matching_index_verifies_values_even_on_fingerprint_collisions(monkeypatch):
    from legroom.analysis.evaluation import _invariant_score

    class Collision:
        def digest(self):
            return b'collision'

    monkeypatch.setattr('legroom.analysis.evaluation.hashlib.sha256', lambda value: Collision())
    policy = {'role': 'system', 'content': 'Policy.', 'metadata': {'flag': 1}}
    current = {'role': 'user', 'content': 'Continue.'}
    wrong = {**policy, 'metadata': {'flag': True}}
    preamble = {**policy, 'content': 'Retrieval instructions.'}
    assert _invariant_score([policy, current], [preamble, wrong, policy, current]) == 1
    assert _invariant_score([policy, current], [preamble, wrong, current]) < 1
    missing = {'role': 'system', 'name': 'missing', 'content': 'Missing policy.'}
    assert _invariant_score([missing, policy, current], [wrong, current]) == pytest.approx(3 / 7)


def test_structural_index_retains_partial_credit_for_fields_on_extended_native_items():
    from legroom.analysis.evaluation import _invariant_score

    missing = {'role': 'system', 'name': 'missing', 'content': 'Missing policy.'}
    original = [missing, {'output': 'Exact evidence.'}, {'role': 'user', 'content': 'Continue.'}]
    output = [{'type': 'function_call_output', 'output': 'Exact evidence.'}, original[-1]]
    # The extra type prevents full protected-message equality, but output is
    # still a matching structural field; indexing must preserve that credit.
    assert _invariant_score(original, output) == pytest.approx(4 / 7)
