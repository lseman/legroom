"""Versioned JSON matrices restore record values, order, and multiplicity."""

import json

import pytest

from legroom import expand_records
from legroom.compressors.smart_crusher import SmartCrusher


def _rows():
    return [{
        'id': index, 'policy': 'Never rotate do-not-rotate-K73 before approval.',
        'replica': 'ALPHA' if index % 2 else 'alpha',
        'nested': {'literal': {'_legroom_records': 1}, 'values': [True, None, 0, '東京']},
    } for index in range(30)]


def test_record_codec_roundtrip_preserves_types_nested_values_and_order():
    rows = _rows()
    result = SmartCrusher().compress(json.dumps(rows))
    packed = json.loads(result.compressed)
    assert packed[0]['_legroom_records'] == 2
    assert result.tokens_saved > 0
    assert json.loads(expand_records(result.compressed)) == rows


def test_record_codec_restores_mixed_literals_groups_and_exact_counts():
    rows = _rows() + [False, None, 'literal', {'different': 'shape'}] + _rows()[:3] * 10
    result = SmartCrusher().compress(json.dumps(rows))
    assert json.loads(expand_records(result.compressed)) == rows
    identical = [{'policy': 'Identical complete evidence must retain its original multiplicity.'}] * 40
    result = SmartCrusher().compress(json.dumps(identical))
    assert json.loads(result.compressed)[0]['_count'] == 40
    assert json.loads(expand_records(result.compressed)) == identical


def test_record_codec_does_not_guess_untagged_or_legacy_lossy_summaries():
    for source in ['not JSON', '{"application":"data"}', '[{"_compressed_summary":"legacy","_count":20}]']:
        assert expand_records(source) == source


@pytest.mark.parametrize('change', [
    {'_legroom_records': True}, {'_legroom_records': 3},
    {'_compressed_summary': 'invalid'}, {'_keys': ['id', 'id']},
    {'_keys': ['policy']}, {'_values': [[]]}, {'_count': 31},
    {'_field_stats': {}},
])
def test_invalid_record_matrices_rejected(change):
    packed = json.loads(SmartCrusher().compress(json.dumps(_rows())).compressed)
    packed[0].update(change)
    with pytest.raises(ValueError):
        expand_records(json.dumps(packed))


def test_record_and_character_limits_checked_before_repeated_expansion():
    packed = [{'_legroom_records': 1, '_compressed_summary': '1000000 structurally similar items (0 varying fields)',
               '_count': 1000000, 'policy': 'Exact evidence'}]
    with pytest.raises(ValueError, match='record limit'):
        expand_records(json.dumps(packed), max_records=100)
    with pytest.raises(ValueError, match='character limit'):
        expand_records(json.dumps(packed), max_records=1000000, max_output_chars=100)
    for options in [{'max_records': 0}, {'max_output_chars': 0}]:
        with pytest.raises(ValueError):
            expand_records('[]', **options)


def test_record_decoder_rejects_duplicate_keys_and_precision_loss():
    tagged = '{"_legroom_records":1,"_compressed_summary":"1 structurally similar items (0 varying fields)","_count":1}'
    for literal in ['{"id":1,"id":2}', '1.2345678901234567890123456789', 'NaN']:
        with pytest.raises(ValueError):
            expand_records('[' + tagged + ',' + literal + ']')


def test_nonstandard_json_source_is_never_packed_as_lossless_records():
    source = '[' + ','.join('{"id":' + str(index) + ',"value":NaN}' for index in range(20)) + ']'
    assert SmartCrusher().compress(source).compressed == source


def test_public_record_decoder_restores_full_pipeline_output():
    from legroom import CompressConfig, compress

    rows = _rows()
    result = compress([
        {'role': 'assistant', 'content': json.dumps(rows)},
        {'role': 'user', 'content': 'Review the archive.'},
    ], config=CompressConfig(
        protect_recent=0, output_shaping=False, cache_align_enabled=False,
        cross_turn_dedup_enabled=False, read_lifecycle_enabled=False, ccr_enabled=False,
    ))
    assert result.tokens_saved > 0
    assert json.loads(expand_records(result.messages[0]['content'])) == rows


def test_version_one_record_artifacts_remain_decodable():
    legacy = [{
        'policy': 'Exact original evidence.', '_legroom_records': 1,
        '_compressed_summary': '2 structurally similar items (2 varying fields)',
        '_keys': ['id', 'active'], '_values': [[1, True], [2, False]],
    }]
    assert json.loads(expand_records(json.dumps(legacy))) == [
        {'policy': 'Exact original evidence.', 'id': 1, 'active': True},
        {'policy': 'Exact original evidence.', 'id': 2, 'active': False},
    ]


def test_version_two_omits_redundant_prose_and_reconstructs_counts():
    rows = _rows()
    result = SmartCrusher().compress(json.dumps(rows))
    packed = json.loads(result.compressed)
    assert packed[0]['_legroom_records'] == 2
    assert '_compressed_summary' not in packed[0]
    assert packed[0]['_count'] == len(rows)
    assert json.loads(expand_records(result.compressed)) == rows
    repeated = [{'_legroom_records': 2, '_count': 4, 'policy': 'Full value'}]
    assert json.loads(expand_records(json.dumps(repeated))) == [{'policy': 'Full value'}] * 4


def test_mixed_record_encoding_versions_preserve_original_order():
    encoded = [
        {'_legroom_records': 1, '_compressed_summary': '2 structurally similar items (1 varying fields)',
         'policy': 'v1', '_keys': ['id'], '_values': [[1], [2]]},
        {'literal': True},
        {'_legroom_records': 2, '_count': 3, 'policy': 'v2'},
    ]
    assert json.loads(expand_records(json.dumps(encoded))) == [
        {'policy': 'v1', 'id': 1}, {'policy': 'v1', 'id': 2}, {'literal': True},
        {'policy': 'v2'}, {'policy': 'v2'}, {'policy': 'v2'},
    ]


@pytest.mark.parametrize('group', [
    {'_legroom_records': 2},
    {'_legroom_records': 2, '_count': None},
    {'_legroom_records': 2, '_count': True},
    {'_legroom_records': 2, '_count': 1.5},
    {'_legroom_records': 2, '_keys': [], '_values': []},
    {'_legroom_records': 2, '_keys': ['id']},
])
def test_compact_record_schema_rejects_missing_or_invalid_counts(group):
    with pytest.raises(ValueError):
        expand_records(json.dumps([group]))


def test_version_two_declared_count_detects_accidental_missing_rows():
    packed = json.loads(SmartCrusher().compress(json.dumps(_rows())).compressed)
    packed[0]['_values'].pop()
    with pytest.raises(ValueError, match='matrix shape'):
        expand_records(json.dumps(packed))
