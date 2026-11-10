"""Model replay uses real HTTP contracts with deterministic mock responses."""

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

from legroom.analysis.model_replay import ModelAnswerRunner, ModelReplayConfig
from legroom.analysis.task_replay import TaskReplayRequest


def _request(expected=None):
    return TaskReplayRequest(
        1, 'answer', 'Replay fixture.',
        [{'role': 'assistant', 'content': 'Original evidence.'}],
        [{'role': 'assistant', 'content': 'Compressed evidence.'}],
        {'kind': 'json_answer', 'question': 'Return the checksum as a JSON object with field checksum.',
         'expected_answer': expected if expected is not None else {'checksum': 'GOLD_ONLY_VALUE'}},
    )


def _completion(answer, **choice_updates):
    choice = {'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': json.dumps(answer)}}
    choice.update(choice_updates)
    return {'id': 'completion_1', 'model': 'test-model-snapshot', 'choices': [choice],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}


@pytest.mark.parametrize('candidate_correct', [False, True])
def test_replay_compares_original_then_compressed_without_sending_golden_values(candidate_correct):
    captured = []
    request = _request()

    def upstream(http_request):
        assert str(http_request.url) == 'https://model.test/root/v1/chat/completions'
        assert http_request.headers['authorization'] == 'Bearer fixture-secret'
        payload = json.loads(http_request.content)
        assert 'GOLD_ONLY_VALUE' not in http_request.content.decode()
        assert payload['response_format'] == {'type': 'json_object'}
        assert payload['max_completion_tokens'] == 1024
        assert payload['n'] == 1
        captured.append(payload)
        answer = request.task['expected_answer'] if len(captured) == 1 or candidate_correct else {'checksum': 'wrong'}
        return httpx.Response(200, json=_completion(answer))

    config = ModelReplayConfig('https://model.test/root/v1/', 'test-model', api_key='fixture-secret')
    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        result = ModelAnswerRunner(config, client=client).run(request)
    assert len(captured) == 2
    assert result.passed is candidate_correct
    assert result.score == float(candidate_correct)
    assert result.details['baseline_passed'] is True
    assert result.details['candidate_evaluated'] is True
    assert result.details['baseline']['usage']['total_tokens'] == 15
    assert json.loads(captured[0]['messages'][1]['content'])['conversation'] == request.original_messages
    assert json.loads(captured[1]['messages'][1]['content'])['conversation'] == request.compressed_messages
    assert 'fixture-secret' not in repr(config)
    assert 'fixture-secret' not in json.dumps(result.details)


def test_failed_baseline_does_not_invoke_candidate_or_claim_compression_failure():
    calls = []

    def upstream(request):
        calls.append(request)
        return httpx.Response(200, json=_completion({'checksum': 'wrong'}))

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        result = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client).run(_request())
    assert len(calls) == 1
    assert not result.passed
    assert result.details['baseline_passed'] is False
    assert result.details['candidate_evaluated'] is False


@pytest.mark.parametrize('content,finish,refusal,tools', [
    ('{"checksum":"GOLD_ONLY_VALUE"}', 'length', None, None),
    ('{"checksum":"GOLD_ONLY_VALUE"}', 'stop', 'refused', None),
    ('{"checksum":"GOLD_ONLY_VALUE"}', 'stop', None, [{'id': 'unexpected'}]),
    ('{"checksum":"first","checksum":"GOLD_ONLY_VALUE"}', 'stop', None, None),
    ('{"value":NaN}', 'stop', None, None), ('{"value":1e999}', 'stop', None, None),
    ('[]', 'stop', None, None), ('not JSON', 'stop', None, None),
    ('x' * (64 * 1024 + 1), 'stop', None, None),
])
def test_unusable_model_output_is_failed_evidence_without_candidate_call(content, finish, refusal, tools):
    calls = []

    def upstream(request):
        calls.append(request)
        message = {'role': 'assistant', 'content': content, 'refusal': refusal, 'tool_calls': tools}
        return httpx.Response(200, json=_completion({}, finish_reason=finish, message=message))

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        result = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client).run(_request())
    assert len(calls) == 1
    assert result.score == 0 and not result.passed
    assert result.details['candidate_evaluated'] is False
    assert result.details['baseline_error']['kind'] == 'request_or_model_output_invalid'


@pytest.mark.parametrize('candidate', [{'approved': 1}, {'approved': True}])
def test_answer_equality_preserves_json_value_types(candidate):
    count = 0

    def upstream(request):
        nonlocal count
        count += 1
        return httpx.Response(200, json=_completion({'approved': True} if count == 1 else candidate))

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        result = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client).run(_request({'approved': True}))
    assert result.passed is (type(candidate['approved']) is bool)


@pytest.mark.parametrize('options', [
    {'api_base': 'ftp://model.test'}, {'api_base': 'http://key:secret@model.test'},
    {'api_base': 'http://model.test/?key=secret'}, {'model': ''},
    {'timeout_seconds': True}, {'timeout_seconds': float('nan')}, {'timeout_seconds': 10**400},
    {'max_completion_tokens': True}, {'max_completion_tokens': 0}, {'token_limit_field': []},
])
def test_invalid_model_replay_configuration_fails_before_http(options):
    with pytest.raises(ValueError):
        ModelReplayConfig(**{'api_base': 'http://model.test/v1', 'model': 'test', **options})


def test_replay_stdio_rejects_missing_task_without_http():
    request = _request()
    document = {**asdict(request), 'task': {}}
    project = Path(__file__).parents[1]
    process = subprocess.run([
        sys.executable, str(project / 'benchmarks/replay_model_answers.py'),
        '--api-base', 'http://127.0.0.1:1/v1', '--model', 'unused',
    ], input=json.dumps(document), text=True, capture_output=True, cwd=project)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert not result['passed']
    assert result['details']['runner_error'] == 'invalid_json_answer_task'
    assert not process.stderr


@pytest.mark.parametrize('failure', ['http', 'timeout'])
def test_model_request_errors_do_not_expose_provider_details_or_secrets(failure):
    def upstream(request):
        if failure == 'timeout':
            raise httpx.ReadTimeout('fixture-secret', request=request)
        return httpx.Response(401, json={'error': {'message': 'fixture-secret'}})

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        config = ModelReplayConfig('http://model.test/v1', 'test', api_key='fixture-secret')
        result = ModelAnswerRunner(config, client=client).run(_request())
    assert not result.passed
    assert 'fixture-secret' not in json.dumps(result.details)
    assert result.details['candidate_evaluated'] is False


def test_model_response_capture_is_bounded_and_closes_stream():
    class LargeResponse(httpx.SyncByteStream):
        reads = 0
        closed = False

        def __iter__(self):
            for _ in range(100):
                self.reads += 1
                yield b'x' * 65536

        def close(self):
            self.closed = True

    stream = LargeResponse()
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))) as client:
        result = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client).run(_request())
    assert not result.passed
    assert stream.reads < 100
    assert stream.closed
    assert result.details['candidate_evaluated'] is False


def test_invalid_usage_values_are_not_fabricated_as_token_counts():
    def upstream(request):
        body = _completion({'checksum': 'GOLD_ONLY_VALUE'})
        body['usage'] = {'prompt_tokens': True, 'completion_tokens': -1, 'total_tokens': '15'}
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        result = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client).run(_request())
    assert result.passed
    assert result.details['baseline']['usage'] == result.details['candidate']['usage'] == {}


@pytest.mark.parametrize('require_control', [False, True])
def test_replay_cli_runs_paired_http_protocol_with_env_auth(monkeypatch, capsys, require_control):
    import importlib.util
    import io

    script_path = Path(__file__).parents[1] / 'benchmarks/replay_model_answers.py'
    spec = importlib.util.spec_from_file_location('replay_cli_test', script_path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    calls = []

    def upstream(request):
        calls.append(request)
        assert request.headers['authorization'] == 'Bearer env-only-secret'
        payload = json.loads(request.content)
        assert payload['max_tokens'] == 32
        assert 'max_completion_tokens' not in payload
        conversation = json.loads(payload['messages'][1]['content'])['conversation']
        answer = {'checksum': 'GOLD_ONLY_VALUE' if conversation else None}
        return httpx.Response(200, json=_completion(answer))

    request = _request()
    monkeypatch.setenv('REPLAY_TEST_KEY', 'env-only-secret')
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(json.dumps(asdict(request)).encode())))
    monkeypatch.setattr(sys, 'argv', [str(script_path), '--api-base', 'http://model.test/v1', '--model', 'test',
                                      '--api-key-env', 'REPLAY_TEST_KEY', '--token-limit-field', 'max_tokens',
                                      '--max-completion-tokens', '32'])
    if require_control:
        sys.argv.append('--require-evidence-control')
    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        monkeypatch.setattr(script, 'ModelAnswerRunner', lambda config: ModelAnswerRunner(config, client=client))
        script.main()
    result = json.loads(capsys.readouterr().out)
    assert result['passed'] is True
    assert result['details']['baseline_passed'] is True
    assert result['details']['candidate_evaluated'] is True
    assert len(calls) == (3 if require_control else 2)
    assert result['details']['baseline_eligible'] is True
    assert 'env-only-secret' not in json.dumps(result)


@pytest.mark.parametrize('expected', [{}, {'value': float('nan')}, {'value': 'x' * (64 * 1024 + 1)}])
def test_unusable_expected_answers_do_not_make_http_requests(expected):
    def unexpected(request):
        pytest.fail('unusable golden data must fail before model requests')

    request = _request()
    request.task['expected_answer'] = expected
    with httpx.Client(transport=httpx.MockTransport(unexpected)) as client:
        result = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client).run(request)
    assert not result.passed
    assert result.details['runner_error'] in {'invalid_expected_answer', 'invalid_json_answer_task'}


def test_report_separates_baseline_eligibility_candidate_failures_and_errors():
    from dataclasses import replace

    from legroom.analysis.evaluation import (
        CompositeTaskEvaluator,
        EvaluationSuite,
        ExpectedTermsEvaluator,
        Fixture,
        format_markdown,
    )
    from legroom.analysis.task_replay import TaskRunnerEvaluator

    correct = {'checksum': 'GOLD_ONLY_VALUE'}
    responses = [
        httpx.Response(200, json=_completion({'checksum': 'wrong baseline'})),
        httpx.Response(503),
        httpx.Response(200, json=_completion(correct)),
        httpx.Response(200, json=_completion({'checksum': 'wrong candidate'})),
        httpx.Response(200, json=_completion(correct)),
        httpx.Response(502),
        httpx.Response(200, json=_completion(correct)),
        httpx.Response(200, json=_completion(correct)),
    ]
    with httpx.Client(transport=httpx.MockTransport(lambda request: responses.pop(0))) as client:
        runner = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client)

        class OneInvalidTask:
            calls = 0

            def run(self, request):
                self.calls += 1
                return runner.run(replace(request, task={}) if self.calls == 6 else request)

        evaluator = CompositeTaskEvaluator((ExpectedTermsEvaluator(), CompositeTaskEvaluator((TaskRunnerEvaluator(OneInvalidTask()),))))
        request = _request()
        fixture = Fixture('pairs', '', request.original_messages, (), task=request.task)
        report = EvaluationSuite('paired', (fixture,), evaluator=evaluator,
                                 strategies={'identity': lambda messages, model: messages}).run(model='gpt-4o', repeat=6)
    assert not responses
    summary, = report.paired_model_replay
    assert summary.pairs == 6  # Point-level last-trial details are not counted twice.
    assert summary.not_run == summary.baseline_incorrect == summary.baseline_errors == 1
    assert summary.baseline_correct == 3
    assert summary.candidate_correct == summary.candidate_incorrect == summary.candidate_errors == 1
    assert summary.baseline_eligibility_fraction == 0.5
    assert summary.candidate_pass_fraction_given_correct_baseline == pytest.approx(1 / 3)
    assert report.points[0].task_success_score == pytest.approx(1 / 6)
    assert not report.points[0].task_passed
    assert report.to_dict()['paired_model_replay'][0]['pairs'] == 6
    markdown = format_markdown(report)
    assert 'Paired model-answer replay' in markdown
    assert '33%' in markdown
    assert '1/3' in markdown


def test_zero_eligible_baselines_report_null_conditional_rate():
    from legroom.analysis.evaluation import EvaluationSuite, Fixture, format_markdown
    from legroom.analysis.task_replay import TaskRunnerEvaluator

    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=_completion({'wrong': True})))) as client:
        runner = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client)
        request = _request()
        fixture = Fixture('no-baseline', '', request.original_messages, (), task=request.task)
        report = EvaluationSuite('paired', (fixture,), evaluator=TaskRunnerEvaluator(runner),
                                 strategies={'identity': lambda messages, model: messages}).run(model='gpt-4o', repeat=2)
    summary, = report.paired_model_replay
    assert summary.baseline_correct == 0
    assert summary.baseline_incorrect == 2
    assert summary.candidate_pass_fraction_given_correct_baseline is None
    assert 'n/a' in format_markdown(report)
    json.dumps(report.to_dict(), allow_nan=False)


@pytest.mark.parametrize('difference', ['model', 'api_base', 'max_completion_tokens'])
def test_report_does_not_pool_distinct_model_replay_configurations(difference):
    from legroom.analysis.evaluation import EvaluationSuite, Fixture
    from legroom.analysis.task_replay import TaskRunnerEvaluator

    configs = [ModelReplayConfig('http://model.test/v1', 'test'), ModelReplayConfig(**{
        'api_base': 'http://model.test/v1', 'model': 'test',
        difference: {'model': 'other-model', 'api_base': 'http://other.test/v1', 'max_completion_tokens': 64}[difference],
    })]
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=_completion({'checksum': 'GOLD_ONLY_VALUE'})))) as client:
        class AlternatingRunner:
            calls = 0

            def run(self, request):
                config = configs[self.calls]
                self.calls += 1
                return ModelAnswerRunner(config, client=client).run(request)

        request = _request()
        fixture = Fixture('configs', '', request.original_messages, (), task=request.task)
        report = EvaluationSuite('paired', (fixture,), evaluator=TaskRunnerEvaluator(AlternatingRunner()),
                                 strategies={'identity': lambda messages, model: messages}).run(model='gpt-4o', repeat=2)
    summaries = report.paired_model_replay
    assert len(summaries) == 2
    assert all(summary.pairs == summary.baseline_correct == summary.candidate_correct == 1 for summary in summaries)
    assert summaries[0].configuration[difference] != summaries[1].configuration[difference]


def test_unrelated_answer_metadata_does_not_create_paired_replay_summary():
    from legroom.analysis.evaluation import (
        CallableTaskEvaluator,
        EvaluationSuite,
        Fixture,
        TaskEvaluation,
    )
    from legroom.analysis.replay_summary import MODEL_ANSWER_RUNNER_KIND

    evaluator = CallableTaskEvaluator(lambda fixture, messages: TaskEvaluation(
        1.0, True, {'answer': {'runner_kind': MODEL_ANSWER_RUNNER_KIND}},
    ))
    fixture = Fixture('ordinary', '', [{'role': 'assistant', 'content': 'source'}], ())
    report = EvaluationSuite('ordinary', (fixture,), evaluator=evaluator,
                             strategies={'identity': lambda messages, model: messages}).run(model='gpt-4o', repeat=1)
    assert report.paired_model_replay == ()
    assert 'paired_model_replay' not in report.to_dict()


def test_pair_summary_exposes_fixture_with_no_eligible_baseline():
    from legroom.analysis.evaluation import EvaluationSuite, Fixture, format_markdown
    from legroom.analysis.task_replay import TaskRunnerEvaluator

    calls = []

    def upstream(request):
        payload = json.loads(request.content)
        question = json.loads(payload['messages'][1]['content'])['question']
        calls.append(question)
        answer = {'checksum': 'GOLD_ONLY_VALUE'} if question == 'easy' else {'checksum': 'wrong'}
        return httpx.Response(200, json=_completion(answer))

    fixtures = tuple(Fixture(name, '', [{'role': 'assistant', 'content': 'source'}], (), task={
        'kind': 'json_answer', 'question': name, 'expected_answer': {'checksum': 'GOLD_ONLY_VALUE'},
    }) for name in ('easy', 'hard'))
    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        runner = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client)
        report = EvaluationSuite('coverage', fixtures, evaluator=TaskRunnerEvaluator(runner),
                                 strategies={'identity': lambda messages, model: messages}).run(model='gpt-4o', repeat=3)
    summaries = {summary.fixture: summary for summary in report.paired_model_replay}
    assert set(summaries) == {'easy', 'hard'}
    assert summaries['easy'].pairs == summaries['hard'].pairs == 3
    assert summaries['easy'].candidate_pass_fraction_given_correct_baseline == 1
    assert summaries['hard'].baseline_correct == 0
    assert summaries['hard'].candidate_pass_fraction_given_correct_baseline is None
    assert calls.count('easy') == 6 and calls.count('hard') == 3
    assert {item['fixture'] for item in report.to_dict()['paired_model_replay']} == {'easy', 'hard'}
    assert '| identity | easy |' in format_markdown(report)
    assert '| identity | hard |' in format_markdown(report)
    assert format_markdown(report).count('http://model.test/v1') == 1


@pytest.mark.parametrize('control', ['wrong', 'correct', 'error'])
def test_question_only_control_gates_candidate_without_golden_prompt_leak(control):
    calls = []

    def upstream(request):
        payload = json.loads(request.content)
        body = json.loads(payload['messages'][1]['content'])
        calls.append(body)
        if len(calls) == 2:
            assert body['conversation'] == []
            if control == 'error':
                return httpx.Response(503)
            answer = {'checksum': 'GOLD_ONLY_VALUE' if control == 'correct' else None}
        else:
            answer = {'checksum': 'GOLD_ONLY_VALUE'}
        return httpx.Response(200, json=_completion(answer))

    config = ModelReplayConfig('http://model.test/v1', 'test', require_evidence_control=True)
    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        result = ModelAnswerRunner(config, client=client).run(_request())
    assert result.details['baseline_passed'] is True
    assert result.details['baseline_eligible'] is (control == 'wrong')
    assert result.details['candidate_evaluated'] is (control == 'wrong')
    assert result.passed is (control == 'wrong')
    assert len(calls) == (3 if control == 'wrong' else 2)
    assert 'GOLD_ONLY_VALUE' not in json.dumps(calls)
    if control == 'correct':
        assert result.details['pair_ineligible'] == 'answer_without_conversation'


def test_control_request_is_opt_in_configuration_not_fixture_metadata():
    calls = []

    def upstream(request):
        body = json.loads(json.loads(request.content)['messages'][1]['content'])
        calls.append(body['conversation'])
        return httpx.Response(200, json=_completion({'checksum': 'GOLD_ONLY_VALUE'}))

    request = _request()
    request.task['require_evidence_control'] = True
    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        result = ModelAnswerRunner(ModelReplayConfig('http://model.test/v1', 'test'), client=client).run(request)
    assert result.passed
    assert calls == [request.original_messages, request.compressed_messages]


def test_control_outcomes_are_separate_from_candidate_errors_in_summary():
    from legroom.analysis.evaluation import EvaluationSuite, Fixture
    from legroom.analysis.task_replay import TaskRunnerEvaluator

    correct = {'checksum': 'GOLD_ONLY_VALUE'}
    wrong = {'checksum': None}
    bodies = [correct, correct, correct, 503, correct, wrong, wrong, correct, wrong, 502, correct, wrong, correct]

    def upstream(request):
        body = bodies.pop(0)
        return httpx.Response(body) if isinstance(body, int) else httpx.Response(200, json=_completion(body))

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        config = ModelReplayConfig('http://model.test/v1', 'test', require_evidence_control=True)
        runner = ModelAnswerRunner(config, client=client)
        request = _request()
        fixture = Fixture('controlled', '', request.original_messages, (), task=request.task)
        report = EvaluationSuite('control-report', (fixture,), evaluator=TaskRunnerEvaluator(runner),
                                 strategies={'identity': lambda messages, model: messages}).run(model='gpt-4o', repeat=5)
    assert not bodies
    summary, = report.paired_model_replay
    assert summary.pairs == summary.baseline_correct == 5
    assert summary.baseline_eligible == 3
    assert summary.control_rejected == summary.control_errors == 1
    assert summary.candidate_correct == summary.candidate_incorrect == summary.candidate_errors == 1
    assert summary.baseline_eligibility_fraction == pytest.approx(3 / 5)
    assert summary.candidate_pass_fraction_given_eligible_baseline == pytest.approx(1 / 3)
    assert summary.candidate_pass_fraction_given_correct_baseline is None
    assert report.points[0].task_success_score == pytest.approx(1 / 5)
