from __future__ import annotations

import pytest

from legroom import CompressConfig, compress
from legroom.runtime.ir import CompressionRisk, Conversation, Provenance
from legroom.runtime.risk_policy import RiskPolicy


def test_ir_assigns_provenance_and_risk():
    conversation = Conversation.from_mappings(
        [
            {"role": "system", "content": "never change"},
            {"role": "tool", "tool_call_id": "call_1", "content": "large result"},
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [{"id": "call_2"}],
            },
        ]
    )
    assert conversation.messages[0].provenance is Provenance.TRUSTED
    assert conversation.messages[0].risk is CompressionRisk.IMMUTABLE
    assert conversation.messages[1].risk is CompressionRisk.REVERSIBLE
    assert conversation.messages[2].risk is CompressionRisk.EXACT


def test_risk_policy_restores_protected_messages():
    original = [
        {"role": "system", "content": "trusted policy"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "current request"},
    ]
    policy = RiskPolicy()
    assessment = policy.assess(Conversation.from_mappings(original))
    candidate = [{**message, "content": "changed"} for message in original]
    restored = policy.restore(original, candidate, assessment)
    assert restored[0] == original[0]
    assert restored[1]["content"] == "changed"
    assert restored[2] == original[2]


def test_pipeline_reports_and_enforces_risk_policy():
    system = "<think>private</think> Keep this policy exact"
    result = compress(
        [
            {"role": "system", "content": system},
            {"role": "assistant", "content": "compressible " * 100},
            {"role": "user", "content": "current request"},
        ],
        config=CompressConfig(protect_recent=0, thinking_compact_enabled=True),
    )
    assert result.messages[0]["content"] == system
    assert result.messages[-1]["content"] == "current request"
    assert result.metadata["risk_assessment"][0] == {
        "index": 0,
        "provenance": "trusted",
        "risk": "immutable",
    }
    assert "message:0" in result.metadata["phase_reports"][0]["protected_spans"]


def test_mapping_assessment_matches_typed_ir_without_parsing_payloads():
    from copy import deepcopy

    messages = [
        {'role': 'system', 'content': 'policy'},
        {'role': 'developer', 'content': 'policy'},
        {'role': 'user', 'content': [{'type': 'image', 'source': {'data': 'opaque'}}]},
        {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call_1'}]},
        {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'evidence'},
        {'role': 'user', 'content': 'latest'},
        {'role': 'assistant', 'content': 'answer'},
        {'type': 'function_call_output', 'call_id': 'call_2', 'output': 'evidence'},
        {'role': 'future_provider_role', 'content': {'opaque': True}},
    ]
    original = deepcopy(messages)
    policy = RiskPolicy()
    assert policy.assess_mappings(iter(messages)) == policy.assess(Conversation.from_mappings(messages))
    assert messages == original
    assert policy.assess_mappings([]) == policy.assess(Conversation(()))

    class NoCopy:
        def __deepcopy__(self, memo):
            raise AssertionError('classification must not copy payloads')

    assert policy.assess_mappings([{'role': 'user', 'content': NoCopy()}]).protected_indices == (0,)


def test_restore_rolls_back_count_changes_in_protected_conversations():
    from copy import deepcopy

    original = [
        {'role': 'system', 'content': [{'type': 'text', 'text': 'trusted policy'}]},
        {'role': 'assistant', 'content': 'historical context'},
        {'role': 'user', 'content': 'current request'},
    ]
    snapshot = deepcopy(original)
    policy = RiskPolicy()
    assessment = policy.assess_mappings(original)
    for candidate in ([], original[1:], [*original, {'role': 'assistant', 'content': 'inserted'}]):
        restored = policy.restore(original, candidate, assessment)
        assert restored == snapshot
        restored[0]['content'][0]['text'] = 'caller mutation'
        assert original == snapshot


def test_empty_protection_does_not_forbid_explicit_shape_changes():
    from legroom.runtime.risk_policy import RiskAssessment

    original = [{'role': 'assistant', 'content': 'historical'}]
    candidate = []
    assert RiskPolicy().restore(original, candidate, RiskAssessment((), ())) == []


@pytest.mark.parametrize('constraint', [
    'The patch must not round values before recording evidence.',
    'Never deploy without KEY_73 approval.',
    'Do not add a pandas dependency.',
    "Don't add a pandas dependency.",
    "Don\u2019t add a pandas dependency.",
    "The patch shouldn't round values before recording evidence.",
    "The patch shouldn\u2019t round values before recording evidence.",
    'The tool should not rotate archive keys.',
    'Proceed only if the authorization checksum is exact.',
    'Use only the Python standard library.',
    'Only use existing dependencies for this patch.',
])
@pytest.mark.parametrize('shape', ['scalar', 'text', 'input_text'])
def test_prior_explicit_user_constraints_are_preserved_before_compression(monkeypatch, constraint, shape):
    from copy import deepcopy

    from legroom.compressors.content_router import ContentRouter

    background = '\n'.join(f'Background checkpoint_{i} contains ordinary archive information.' for i in range(60))
    source = background + '\n' + constraint + '\n' + background
    content = source if shape == 'scalar' else [{'type': shape, 'text': source}]
    messages = [{'role': 'user', 'content': content},
                {'role': 'assistant', 'content': background},
                {'role': 'user', 'content': 'Go ahead.'}]
    original = deepcopy(messages)
    seen = []
    original_compress = ContentRouter.compress

    def observe(self, text, *args, **kwargs):
        seen.append(text)
        return original_compress(self, text, *args, **kwargs)

    monkeypatch.setattr(ContentRouter, 'compress', observe)
    result = compress(messages, config=CompressConfig(protect_recent=0, text_keep_ratio=0.01,
                                                      output_shaping=False, ccr_enabled=False))
    assert result.messages[0] == original[0]
    assert source not in seen
    assert result.tokens_saved > 0
    assert messages == original
    policy = RiskPolicy()
    assert 0 in policy.assess_mappings(messages).protected_indices
    assert policy.assess_mappings(messages) == policy.assess(Conversation.from_mappings(messages))


def test_constraint_words_in_tool_results_or_longer_words_do_not_pin_user_messages():
    messages = [
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'read', 'content': 'must retain this source'}]},
        {'role': 'user', 'content': "The mustard label, use_only flag, only_users table, and shouldn't_cache identifier are archived."},
        {'role': 'user', 'content': 'Latest request.'},
    ]
    assert RiskPolicy().assess_mappings(messages).protected_indices == (2,)


def test_large_user_constraint_detection_matches_complete_regex_search():
    import random

    from legroom.runtime.ir import _EXPLICIT_USER_CONSTRAINT, _has_user_constraint

    randomizer = random.Random(731)
    fragments = [
        'ordinary archive source ', 'mustard nevertheless only_if ',
        'documentation shouldnt_cache ', 'DO NOT rotate keys. ',
        "shouldn't round values. ", 'only\nif approved. ',
        'must retain evidence. ', 'never deploy. ',
        'use only existing dependencies. ', 'ONLY USE the standard library. ',
        'mu\u017ft retain source. ', 'don\u2019t rotate keys. ',
    ]
    cases = [
        'x ' * 4095 + 'must not rotate keys.',
        'x' * 8191 + 'must not rotate keys.',
        'x ' * 4095 + 'do' + ' ' * 20000 + 'not rotate keys.',
        'x ' * 4093 + 'use' + ' ' * 20000 + 'only the standard library.',
        'x ' * 4095 + 'only' + ' ' * 20000 + 'use existing dependencies.',
    ]
    for _ in range(150):
        prefix = 'ordinary archive source ' * randomizer.randrange(300, 600)
        cases.append(prefix + randomizer.choice(fragments) + randomizer.choice(fragments))
    for content in cases:
        expected = _EXPLICIT_USER_CONSTRAINT.search(content) is not None
        assert _has_user_constraint({'content': content}) == expected
        assert _has_user_constraint({'content': [{'type': 'input_text', 'text': content}]}) == expected
