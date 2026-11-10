"""Standard and budget evaluations retain comparable, credential-safe provenance."""

import json

from legroom.analysis.budget_evaluation import run_budget_sweep
from legroom.analysis.evaluation import EvaluationSuite, Fixture, legroom_strategy
from legroom.analysis.provenance import config_metadata
from legroom.runtime.config import CompressConfig


def _suite(content='Source evidence.'):
    return EvaluationSuite('provenance', (
        Fixture('source', 'Original fixture', [{'role': 'user', 'content': content}], ()),
    ))


def test_standard_and_budget_share_source_corpus_and_dependency_provenance():
    suite = _suite()
    standard = suite.run(model='gpt-4o', repeat=1, strategy_names=['identity'])
    budget, = run_budget_sweep(suite, model='gpt-4o', repeat=1,
                              retained_fractions=(0.5,), strategy_names=['identity'])
    for key in ['source_sha256', 'corpus_sha256', 'dependency_versions', 'python_version', 'legroom_version']:
        assert standard.metadata[key] == budget.metadata[key]
    assert len(standard.metadata['source_sha256']) == 64
    assert standard.metadata['source_file_count'] > 0
    assert standard.metadata['repeat'] == 1
    assert standard.metadata['dependency_versions']['tiktoken']
    assert standard.metadata['dependency_versions']['PyYAML']
    assert _suite('Different evidence.').run(model='gpt-4o', repeat=1,
        strategy_names=['identity']).metadata['corpus_sha256'] != standard.metadata['corpus_sha256']


def test_standard_records_declared_strategy_settings_and_redacts_keys():
    suite = _suite()
    suite.strategies['configured'] = legroom_strategy(
        text_keep_ratio=0.2, text_selection_strategy='mmr', llm_api_key='sensitive-secret',
    )
    report = suite.run(model='gpt-4o', repeat=1, strategy_names=['configured', 'legroom'])
    assert 'sensitive-secret' not in json.dumps(report.to_dict())
    definition = report.metadata['strategy_definitions']['configured']
    assert definition['configuration_recorded'] is True
    assert definition['compression_config']['text_keep_ratio'] == 0.2
    assert definition['compression_config']['text_selection_strategy'] == 'mmr'
    assert definition['compression_config']['llm_api_key'] == '[configured]'
    assert report.metadata['strategy_definitions']['legroom']['compression_config']['protect_recent'] == 2


def test_endpoint_authentication_is_redacted_without_mutating_config():
    endpoint = 'https://name:password-secret@example.test/v1?api-version=2024&api_key=query-secret&token=token-secret'
    config = CompressConfig(llm_api_base=endpoint, llm_api_key='header-secret')
    metadata = config_metadata(config)
    serialized = json.dumps(metadata)
    for secret in ['password-secret', 'query-secret', 'token-secret', 'header-secret']:
        assert secret not in serialized
    assert 'example.test/v1' in metadata['llm_api_base']
    assert 'api-version=2024' in metadata['llm_api_base']
    assert config.llm_api_base == endpoint
    assert config.llm_api_key == 'header-secret'


def test_external_strategy_identity_does_not_claim_hidden_configuration():
    def custom(messages, model):
        return messages

    suite = _suite()
    suite.strategies['custom'] = custom
    report = suite.run(model='gpt-4o', repeat=1, strategy_names=['custom'])
    definition = report.metadata['strategy_definitions']['custom']
    assert definition['kind'] == 'external_callable'
    assert definition['configuration_recorded'] is False
    assert definition['implementation'].endswith('custom')


def test_non_json_task_metadata_makes_hash_unavailable_without_breaking_evaluation():
    fixture = Fixture('source', 'Custom metadata', [{'role': 'user', 'content': 'Hello'}], (),
                      task={'custom_state': object()})
    report = EvaluationSuite('custom', (fixture,)).run(model='gpt-4o', repeat=1, strategy_names=['identity'])
    assert report.metadata['corpus_sha256'] is None
    assert report.metadata['corpus_fingerprint_error'] == 'TypeError'
    assert report.points[0].task_passed


def test_provenance_does_not_deepcopy_opaque_custom_task_state():
    class OpaqueState:
        def __deepcopy__(self, memo):
            raise AssertionError('provenance must not execute custom copying')

    fixture = Fixture('source', 'Opaque state', [{'role': 'user', 'content': 'Hello'}], (),
                      task={'custom_state': OpaqueState()})
    report = EvaluationSuite('custom', (fixture,)).run(model='gpt-4o', repeat=1, strategy_names=['identity'])
    assert report.metadata['corpus_sha256'] is None
    assert report.metadata['corpus_fingerprint_error'] == 'TypeError'
    assert report.points[0].task_passed
