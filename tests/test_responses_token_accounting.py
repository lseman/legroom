"""Native Responses items must contribute their complete payload to estimates."""

import json

import pytest

from legroom.analysis.tokenizer import count_tokens, count_tokens_messages


@pytest.mark.parametrize('item', [
    {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'evidence ' * 1000},
    {'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup', 'arguments': json.dumps({'query': 'evidence ' * 1000})},
    {'type': 'reasoning', 'encrypted_content': 'opaque_payload_' * 1000},
    {'type': 'future_provider_item', 'payload': {'large_value': 'evidence ' * 1000}},
])
def test_native_items_count_complete_payload_exactly_once(item):
    expected = 6 + count_tokens(json.dumps(item, sort_keys=True, separators=(',', ':')))
    assert count_tokens_messages([item]) == expected
    assert count_tokens_messages([item], protocol='openai_responses') == expected
    assert expected > 500


def test_native_output_size_changes_estimate():
    short = {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'short'}
    long = {**short, 'output': 'long evidence ' * 1000}
    assert count_tokens_messages([long]) - count_tokens_messages([short]) > 1000


def test_mixed_message_and_native_item_accounting_is_additive():
    message = {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Review evidence.'}]}
    item = {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'result ' * 100}
    # Both single-item estimates include the three-token conversation overhead.
    assert count_tokens_messages([message, item]) == count_tokens_messages([message]) + count_tokens_messages([item]) - 3
