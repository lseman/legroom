"""Transforms preserve absent, nullable, empty, and opaque content shapes."""

from copy import deepcopy

import pytest

from legroom import CompressConfig, compress
from legroom.runtime.pipeline import CompressPhase, ThinkingCompactor


@pytest.mark.parametrize('message', [
    {'role': 'assistant', 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}]},
    {'role': 'assistant', 'content': None},
    {'role': 'assistant', 'content': ''},
    {'role': 'assistant', 'content': []},
    {'role': 'assistant', 'content': [{'type': 'image', 'source': {'data': 'opaque'}}]},
    {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'original evidence'},
])
def test_content_shapes_survive_without_risk_restoration(message):
    messages = [deepcopy(message)]
    config = CompressConfig(protect_recent=0, query_aware=False, risk_policy_enabled=False, ccr_enabled=False)
    assert CompressPhase().apply(messages, config) == [message]
    assert ThinkingCompactor().apply(messages) == [message]
    assert compress(messages, config=config).messages == [message]
    assert messages == [message]


@pytest.mark.parametrize('block_type', ['text', 'input_text', 'output_text'])
def test_plain_text_blocks_compress_without_flattening_opaque_siblings(block_type):
    evidence = 'Zephyr requires KEY_73 approval.'
    source = '\n'.join([
        *[f'Checkpoint_{i} verifies certification_{i} hardware_{i} deployment_{i} audit_{i}.' for i in range(60)],
        evidence,
    ])
    image = {'type': 'input_image', 'image_url': 'opaque-reference', 'detail': 'high'}
    tool = {'type': 'tool_result', 'tool_use_id': 'read_1', 'content': [{'type': 'text', 'text': 'exact tool payload'}]}
    messages = [
        {'role': 'assistant', 'content': [{'type': block_type, 'text': source}, image, tool], 'provider_extension': {'value': 7}},
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Find Zephyr.'}]},
    ]
    original = deepcopy(messages)
    result = compress(messages, config=CompressConfig(protect_recent=0, text_keep_ratio=0.01, ccr_enabled=False))
    blocks = result.messages[0]['content']
    assert blocks[0]['type'] == block_type
    assert evidence in blocks[0]['text']
    assert len(blocks[0]['text']) < len(source)
    assert blocks[1:] == [image, tool]
    assert result.messages[0]['provider_extension'] == {'value': 7}
    assert result.messages[-1] == messages[-1]
    assert messages == original
    assert result.tokens_saved > 0


@pytest.mark.parametrize('metadata', [
    {'annotations': [{'start_index': 0, 'end_index': 10}]},
    {'citations': [{'start_char_index': 0, 'end_char_index': 10}]},
    {'future_provider_metadata': {'offset': 20}},
])
def test_annotated_text_blocks_remain_exact(metadata):
    source = 'Original source with important positions.\n' * 100
    message = {'role': 'assistant', 'content': [{'type': 'output_text', 'text': source, **metadata}]}
    result = compress([message], config=CompressConfig(protect_recent=0, ccr_enabled=False))
    assert result.messages == [message]


def test_adjacent_native_blocks_keep_linked_constraints_while_compressing_background():
    background = '\n'.join(
        f'Checkpoint_{i} verifies certification_{i} hardware_{i} deployment_{i} audit_{i}.' for i in range(60)
    )
    constraint = 'Its destination remains the western archive.'
    messages = [
        {'role': 'assistant', 'content': [
            {'type': 'output_text', 'text': 'Zephyr rollout is scheduled.'},
            {'type': 'output_text', 'text': constraint + '\n' + background},
        ]},
        {'role': 'user', 'content': 'Find Zephyr.'},
    ]
    original = deepcopy(messages)
    result = compress(messages, config=CompressConfig(protect_recent=0, text_keep_ratio=0.01, ccr_enabled=False))
    text = result.messages[0]['content'][1]['text']
    assert constraint in text
    assert len(text) < len(messages[0]['content'][1]['text'])
    assert result.tokens_saved > 0
    assert messages == original


@pytest.mark.parametrize('block_type', [[], {}, None, 17, True])
@pytest.mark.parametrize('opaque_first', [False, True])
def test_malformed_assistant_blocks_preserve_opaque_data_and_allow_sibling_compression(block_type, opaque_first):
    evidence = 'Zephyr requires approval KEY_73 before deployment.'
    source = '\n'.join([
        *[f'Archived checkpoint_{i} verifies unrelated certification details.' for i in range(60)],
        evidence,
    ])
    opaque = {'type': block_type, 'text': 'Opaque source spacing  and tabs\t.',
              'provider_data': {'exact': [True, 1, None]}}
    text = {'type': 'output_text', 'text': source}
    blocks = [opaque, text] if opaque_first else [text, opaque]
    messages = [{'role': 'assistant', 'content': blocks}, {'role': 'user', 'content': 'Find Zephyr.'}]
    original = deepcopy(messages)
    result = compress(messages, config=CompressConfig(
        protect_recent=0, text_keep_ratio=0.01, output_shaping=False,
        cross_turn_dedup_enabled=False, ccr_enabled=False,
    ))
    opaque_index, text_index = (0, 1) if opaque_first else (1, 0)
    actual = result.messages[0]['content']
    assert actual[opaque_index] == opaque
    assert actual[text_index]['type'] == 'output_text'
    assert evidence in actual[text_index]['text']
    assert len(actual[text_index]['text']) < len(source)
    assert result.messages[-1] == messages[-1]
    assert result.tokens_saved > 0
    assert all(report['status'] != 'failed' for report in result.metadata['phase_reports'])
    assert messages == original
