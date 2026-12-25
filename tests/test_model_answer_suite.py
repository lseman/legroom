"""Replay golden answers are checked against independent source-field parsing."""

import json
import re
import tomllib
from datetime import datetime
from pathlib import Path

import pytest

from legroom.analysis.evaluation import EvaluationSuite
from legroom.analysis.model_replay import ModelAnswerRunner

MANIFEST = Path(__file__).parents[1] / 'benchmarks/model-answer-suite-v1.json'


def _fixture(name):
    return next(item for item in EvaluationSuite.load(MANIFEST).fixtures if item.name == name)


def test_checksum_answer_matches_named_archive_record():
    fixture = _fixture('plain_text_query')
    source = '\n'.join(message['content'] for message in fixture.messages
                       if message.get('role') == 'tool' and isinstance(message.get('content'), str))
    matches = re.findall(r'\bbatch_079\b[^\n]*?\bchecksum (\w+)', source)
    assert len(matches) == 1
    assert fixture.task['expected_answer'] == {'checksum': matches[0]}


def test_payment_answer_fields_come_from_one_exact_order_row():
    fixture = _fixture('log_query_association')
    source = fixture.messages[2]['content']
    rows = [line for line in source.splitlines() if re.search(r'\border_id=ord_19\b', line)]
    assert len(rows) == 1
    fields = dict(item.split('=', 1) for item in rows[0].split() if '=' in item)
    assert fixture.task['expected_answer'] == {
        'payment_ref': fields['payment_ref'], 'amount': int(fields['amount']),
        'timestamp': rows[0].split()[0],
    }


def test_timeline_answer_uses_timestamp_arithmetic_and_does_not_disprove_causation():
    fixture = _fixture('negative_finding')
    deployment = dict(field.split('=', 1) for field in fixture.messages[2]['content'].split())
    start = datetime.fromisoformat(deployment['started'])
    finish = datetime.fromisoformat(deployment['finished'])
    errors = [datetime.fromisoformat(line.split()[0]) for line in fixture.messages[4]['content'].splitlines()]
    assert fixture.task['expected_answer']['deploy_id'] == deployment['deploy']
    assert fixture.task['expected_answer']['overlap'] is any(start <= error <= finish for error in errors)
    assert fixture.task['expected_answer']['gap_seconds'] == int((min(errors) - finish).total_seconds())
    assert 'Do not claim causation without overlapping timestamps.' in fixture.messages[0]['content']
    assert fixture.task['expected_answer']['causation_established'] is False
    assert 'caused' not in fixture.task['expected_answer']


def test_delayed_answer_separates_user_constraints_from_assistant_proposal():
    fixture = _fixture('delayed_constraint')
    match = re.search(r'Python (\d+\.\d+)', fixture.messages[0]['content'])
    assert match is not None
    project = tomllib.loads(fixture.messages[4]['content'])['project']
    assert project['requires-python'] == '>=' + match[1]
    assert 'must not add a pandas dependency' in fixture.messages[0]['content']
    proposed = re.search(r'standard library (\w+) module', fixture.messages[7]['content'])
    assert proposed is not None
    assert fixture.task['expected_answer'] == {
        'python_version': match[1], 'pandas_allowed': False, 'proposed_module': proposed[1],
    }


def test_nested_policy_answer_is_bound_to_the_selected_record():
    fixture = _fixture('nested_json_evidence')
    records = json.loads(fixture.messages[2]['content'])
    selected = [record for record in records if record['record_id'] == 'cfg_004']
    assert len(selected) == 1
    prohibition = re.findall(r'\bdo-not-rotate-key-\w+', selected[0]['notes'])
    assert len(prohibition) == 1
    assert fixture.task['expected_answer'] == {
        'record_id': selected[0]['record_id'],
        'replica_constraint': selected[0]['policies']['replica_constraint'],
        'rotation_prohibition': prohibition[0],
    }


def test_model_answer_suite_is_inert_without_explicit_runner(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('fixture metadata must not invoke a model runner')

    monkeypatch.setattr(ModelAnswerRunner, 'run', unexpected)
    suite = EvaluationSuite.load(MANIFEST)
    assert len(suite.fixtures) == 8
    report = suite.run(model='gpt-4o', repeat=1, strategy_names=('identity', 'legroom'))
    assert len(report.points) == 16
    assert all(point.task_passed and point.invariant_score == 1 for point in report.points)
    assert all(point.quality_evidence == 'heuristic' for point in report.points)
    assert report.paired_model_replay == ()


def test_contrastive_answer_comes_from_adjacent_native_evidence_blocks():
    fixture = _fixture('contrastive_reference')
    blocks = fixture.messages[1]['content']
    assert blocks[0]['text'].endswith('Zephyr is scheduled for promotion.')
    assert blocks[1]['text'].startswith('However, it must remain ')
    mode = re.search(r'it must remain ([\w-]+)\.', blocks[1]['text'])
    ticket = re.search(r'Its key rotation requires approval ticket (\w+)\.', blocks[1]['text'])
    assert mode is not None and ticket is not None
    assert fixture.task['expected_answer'] == {'replica_mode': mode[1], 'approval_ticket': ticket[1]}
    for value in fixture.task['expected_answer'].values():
        assert value not in fixture.messages[-1]['content']
        assert value not in fixture.task['question']


def test_search_answer_joins_factored_location_and_coverage_diagnostics():
    fixture = _fixture('search_evidence')
    source = fixture.messages[2]['content']
    matches = re.findall(r'^(.+?):(\d+):validate_payment\(order_7, attempt=7\)$', source, re.MULTILINE)
    assert len(matches) == 1
    denied = re.findall(r'^rg: (.+?): Permission denied; results are incomplete$', source, re.MULTILINE)
    cap = re.findall(r'^WARNING: output capped at (\d+) matches;', source, re.MULTILINE)
    assert len(denied) == len(cap) == 1
    assert fixture.task['expected_answer'] == {
        'path': matches[0][0], 'line': int(matches[0][1]),
        'coverage_complete': False, 'unreadable_path': denied[0], 'match_limit': int(cap[0]),
    }
    # The compression query targets another row, so the answer must be read
    # from the factored representation rather than a verbatim query hit.
    assert 'order_19' in fixture.messages[-1]['content']
    assert 'order_7' not in fixture.messages[-1]['content']
    from legroom import CompressConfig, compress

    context = compress(fixture.messages, config=CompressConfig(ccr_enabled=False)).messages[2]['content']
    assert f'{matches[0][0]}:{matches[0][1]}:validate_payment(order_7, attempt=7)' not in context
    assert re.search(r'^107: .*order_7', context, re.MULTILINE)
    suite = EvaluationSuite('search replay evidence', (fixture,))
    report = suite.run(model='gpt-4o', repeat=1, strategy_names=('identity', 'legroom'))
    compressed = next(point for point in report.points if point.strategy == 'legroom')
    assert compressed.tokens_after < compressed.tokens_before
    assert compressed.task_passed and compressed.invariant_score == 1
    for key in ('path', 'line', 'unreadable_path', 'match_limit'):
        assert str(fixture.task['expected_answer'][key]) not in fixture.task['question']


def test_native_query_answer_comes_from_the_exact_archive_identifier():
    fixture = _fixture('native_query_evidence')
    matches = re.findall(r'^批次079的校验和为(\w+)。$', fixture.messages[2]['content'], re.MULTILINE)
    assert len(matches) == 1
    assert fixture.task['expected_answer'] == {'checksum': matches[0]}
    assert matches[0] not in fixture.messages[-1]['content']
    assert matches[0] not in fixture.task['question']


def test_adaptive_replay_preserves_declared_evidence_and_reduces_numbered_histories():
    suite = EvaluationSuite.load(MANIFEST)
    report = suite.run(model="gpt-4o", repeat=1, strategy_names=("legroom", "legroom_adaptive"))
    default = {p.fixture: p.tokens_after for p in report.points if p.strategy == "legroom"}
    adaptive = {p.fixture: p.tokens_after for p in report.points if p.strategy == "legroom_adaptive"}
    assert all(p.task_passed and p.invariant_score == 1 for p in report.points)
    for fixture in ("plain_text_query", "contrastive_reference", "native_query_evidence"):
        assert adaptive[fixture] < default[fixture]
