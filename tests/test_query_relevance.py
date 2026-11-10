"""Unicode lexical evidence retention without rewriting source values."""

import pytest

from legroom.analysis.query_relevance import (
    distinguishing_query_terms,
    extract_query_terms,
    query_relevance,
)
from legroom.compressors.text_compressor import TextCompressor, _tokenize


@pytest.mark.parametrize(("query", "evidence"), [
    ("ÓRION", "órion"),
    ("café", "cafe\u0301"),
    ("STRASSE", "Straße"),
    ("МОСКВА", "Москва"),  # noqa: RUF001 — intentional Cyrillic case matching
    ("生产", "生产"),
    ("A7", "a7"),
])
def test_unicode_queries_retain_original_evidence(query, evidence):
    statement = f"{evidence}: never deploy; approval code is K73!"
    content = "\n".join([
        *[f"Routine background observation {i} completed without changes." for i in range(30)],
        statement,
    ])
    result = TextCompressor(min_sentences=1, max_sentences=1).compress(
        content, query_terms=extract_query_terms(query),
    )
    assert statement in result.compressed
    assert result.tokens_saved > 0


def test_unicode_names_do_not_match_ascii_fragments():
    assert extract_query_terms("café") == {"café"}
    assert query_relevance("caf is an unrelated record", {"café"}) == 0
    assert query_relevance("café", {"CAFÉ"}) > 0


def test_distinguishing_terms_use_same_unicode_normalization():
    assert distinguishing_query_terms(
        ["status café", "status tea", "status water"], {"STATUS", "CAFE\u0301"},
    ) == {"café"}


def test_text_ranking_tokenizer_preserves_unicode_words():
    assert _tokenize("Órion Straße 生产") == ["órion", "strasse", "生产"]


def test_empty_or_punctuation_query_has_no_relevance():
    assert query_relevance("some evidence", {"!!!"}) == 0
    assert extract_query_terms("a an the !!!") == set()


def test_unicode_json_query_keeps_relevant_record_literal():
    import json

    from legroom.compressors.smart_crusher import SmartCrusher

    rows = [
        {"name": f"routine_{index}", "policy": "Never rotate without approval.", "code": index}
        for index in range(30)
    ]
    target = {"name": "órion", "policy": "Never rotate without approval.", "code": 73}
    rows.insert(15, target)
    # Default JSON escaping must not hide non-ASCII evidence from matching.
    result = SmartCrusher().compress(json.dumps(rows), query_terms={"ÓRION"})
    assert target in json.loads(result.compressed)
    assert result.tokens_saved > 0


@pytest.mark.parametrize('query,content', [
    ('生产', '生产环境禁止变更。'),
    ('東京', '東京都内の制約を保持する。'),
    ('人々', '人々の記録を保持する。'),
    ('A7', '顧客A7は禁止です。'),
    ('KEY_K73', '鍵KEY_K73は変更禁止です。'),
])
def test_unspaced_native_spans_and_script_boundary_identifiers_match(query, content):
    assert query_relevance(content, extract_query_terms(query)) > 0


@pytest.mark.parametrize('query,content', [
    ('A7', '顧客A73は禁止です。'),
    ('A7', '顧客prefix_A7_suffixは禁止です。'),
    ('東京', '南京の制約を保持する。'),
    ('café', 'cafeteria records'),
])
def test_unspaced_matching_does_not_enable_identifier_prefixes(query, content):
    assert query_relevance(content, extract_query_terms(query)) == 0


def test_distinguishing_terms_use_unspaced_matching_consistently():
    contents = ['生产环境顧客A7禁止变更。', '生产环境顧客A8禁止变更。', '生产环境顧客A9禁止变更。']
    assert distinguishing_query_terms(contents, extract_query_terms('生产 A7')) == {'a7'}


def test_unspaced_text_query_retains_exact_identifier_relationship():
    evidence = '顧客A7の支払先はPAY_73、金額は17003円です。'
    source = ''.join([
        *[f'通常の記録{index}は変更されていません。' for index in range(30)], evidence,
    ])
    compressor = TextCompressor(keep_ratio=0.01, min_sentences=1, max_sentences=1)
    assert evidence not in compressor.compress(source).compressed
    result = compressor.compress(source, query_terms=extract_query_terms('A7'))
    assert evidence in result.compressed
    assert result.tokens_saved > 0


def test_unspaced_json_query_retains_matching_row_as_literal():
    import json

    from legroom.compressors.smart_crusher import SmartCrusher

    rows = [{'customer': f'顧客B{index}は禁止です', 'policy': 'Never rotate before a complete review of the original evidence.'} for index in range(30)]
    target = {'customer': '顧客A7は禁止です', 'policy': 'Never rotate before a complete review of the original evidence.'}
    rows.insert(15, target)
    result = SmartCrusher().compress(json.dumps(rows), query_terms=extract_query_terms('A7'))
    assert target in json.loads(result.compressed)
    assert result.tokens_saved > 0


def test_unspaced_query_matching_reaches_full_pipeline():
    from legroom import CompressConfig, compress

    evidence = '顧客A7の支払先はPAY_73、金額は17003円です。'
    source = ''.join([*[f'通常の記録{index}は変更されていません。' for index in range(30)], evidence])
    messages = [{'role': 'assistant', 'content': source}, {'role': 'user', 'content': 'A7'}]
    result = compress(messages, config=CompressConfig(
        text_keep_ratio=0.01, protect_recent=0, output_shaping=False,
        cross_turn_dedup_enabled=False, read_lifecycle_enabled=False, ccr_enabled=False,
    ))
    assert evidence in result.messages[0]['content']
    assert result.messages[-1] == messages[-1]
    assert result.tokens_saved > 0


def test_short_technical_terms_and_uppercase_codes_survive_filtering():
    assert {'ai', 'eu', 'ci', 'js'} <= extract_query_terms('Which AI policy applies to EU CI jobs in JS?')
    assert 'us' in extract_query_terms('Which US policy applies?')
    assert 'in' in extract_query_terms('Which IN region applies?')
    assert 'us' not in extract_query_terms('Help us compare policies.')
    assert 'in' not in extract_query_terms('Which policy applies in production?')
    assert extract_query_terms('a an the is in us') == set()


@pytest.mark.parametrize('query,term', [
    ('Find customer "7".', '7'),
    ("Find field 'x'.", 'x'),
    ('Explain variable `x`.', 'x'),
    ('Find customer “7”.', '7'),
    ('Find field ‘us’.', 'us'),  # noqa: RUF001 — intentional curly quotation marks
])
def test_quoted_short_identifiers_are_explicit_query_signals(query, term):
    assert term in extract_query_terms(query)


def test_short_query_identifiers_retain_evidence_without_substring_matches():
    evidence = 'US account 7 requires approval code KEY_73 before deployment.'
    background = [f'Background archive checkpoint {index} completed without changes.' for index in range(30)]
    source = '\n'.join([*background, evidence])
    result = TextCompressor(keep_ratio=0.01, min_sentences=1, max_sentences=1).compress(
        source, query_terms=extract_query_terms('Which US policy applies to account "7"?'),
    )
    assert evidence in result.compressed
    assert result.tokens_saved > 0
    assert query_relevance('A73 and prefix_A7_suffix', extract_query_terms('A7')) == 0
    assert query_relevance('prefix_x_suffix', extract_query_terms('`x`')) == 0


def test_short_country_code_keeps_specific_record_literal():
    import json

    from legroom import expand_records
    from legroom.compressors.smart_crusher import SmartCrusher

    rows = [{'country': 'EU', 'policy': 'Never rotate without a complete review of all original evidence.', 'id': index} for index in range(30)]
    target = {'country': 'US', 'policy': 'Never rotate without a complete review of all original evidence.', 'id': 73}
    rows.insert(15, target)
    result = SmartCrusher().compress(json.dumps(rows), query_terms=extract_query_terms('Which US country policy applies?'))
    assert target in json.loads(result.compressed)
    assert json.loads(expand_records(result.compressed)) == rows
    assert result.tokens_saved > 0


@pytest.mark.parametrize('language', ['C++', 'C#', 'F#'])
def test_punctuation_bearing_language_queries_retain_exact_evidence(language):
    terms = extract_query_terms(language)
    assert terms == {language.casefold()}
    assert query_relevance(f'({language.lower()}) requires approval.', terms) > 0
    assert query_relevance('C and F use different policies.', terms) == 0
    evidence = f'{language} requires approval KEY_73 before deployment.'
    source = '\n'.join([
        'Cryptographic authentication certificates mandate independently audited hardware security modules and immutable forensic records.',
        *[f'Background archive checkpoint {i} completed without changes.' for i in range(30)],
        evidence,
    ])
    compressor = TextCompressor(keep_ratio=0.01, min_sentences=1, max_sentences=1)
    assert evidence not in compressor.compress(source).compressed
    result = compressor.compress(source, query_terms=terms)
    assert evidence in result.compressed
    assert result.tokens_saved > 0


@pytest.mark.parametrize('content', ['C++17', 'prefix_C++', 'C+++', 'C#sharp', 'F##'])
def test_language_names_do_not_match_larger_identifiers(content):
    assert query_relevance(content, extract_query_terms('C++ C# F#')) == 0


def test_language_query_distinguishes_records_with_same_base_letter():
    contents = ['C requires review.', 'C++ requires review.', 'C# requires review.']
    terms = extract_query_terms('Which C++ review applies?')
    assert distinguishing_query_terms(contents, terms) == {'c++'}


def test_punctuation_language_query_reaches_pipeline():
    from legroom import CompressConfig, compress

    evidence = 'C++ requires approval KEY_73 before deployment.'
    source = '\n'.join([
        'Cryptographic authentication certificates mandate independently audited hardware security modules and immutable forensic records.',
        *[f'Background archive checkpoint {i} completed without changes.' for i in range(60)],
        evidence,
    ])
    result = compress([
        {'role': 'assistant', 'content': source},
        {'role': 'user', 'content': 'C++'},
    ], config=CompressConfig(
        text_keep_ratio=0.01, protect_recent=0, output_shaping=False,
        cross_turn_dedup_enabled=False, read_lifecycle_enabled=False, ccr_enabled=False,
    ))
    assert evidence in result.messages[0]['content']
    assert result.tokens_saved > 0


@pytest.mark.parametrize('terms', [set(), {'!!!'}, {'status'}, {'status', 'A7'}, {'CAFÉ'}, {'生产', 'A7'}, {'C++', 'review'}, {'`x`'}, {'absent'}])
def test_single_pass_evidence_matches_relevance_contract(terms):
    from legroom.analysis.query_relevance import query_evidence_indices

    contents = [
        'status A7 approval required', 'status A73 approval required',
        'status 顧客A7は禁止です。', 'status café review', 'status cafe\u0301 review',
        'status 生产环境禁止变更。', 'C++ review', 'C# review', '', 'field x',
    ]
    for records in ([], contents[:1], contents, contents + contents):
        distinguishing = distinguishing_query_terms(records, terms)
        expected = {i for i, text in enumerate(records) if query_relevance(text, distinguishing) > 0}
        assert query_evidence_indices(records, terms) == expected
        assert query_evidence_indices(records, terms, distinguish=False) == {
            i for i, text in enumerate(records) if query_relevance(text, terms) > 0
        }


def test_latest_query_reads_native_input_text_and_ignores_opaque_fields():
    from legroom.analysis.query_relevance import latest_query_terms

    messages = [{'role': 'user', 'content': [
        {'type': 'input_text', 'text': 'Find Zephyr'},
        {'type': 'text', 'text': 'approval'},
        {'type': 'input_image', 'text': 'UnrelatedMetadata'},
        {'type': 'input_text', 'text': None},
    ]}]
    assert latest_query_terms(messages) == extract_query_terms('Find Zephyr approval')


@pytest.mark.parametrize('content', [None, 42, {'opaque': 'payload'}, [{'type': 'input_image', 'image_url': 'opaque'}]])
def test_latest_opaque_user_request_does_not_reuse_older_query(content):
    from legroom.analysis.query_relevance import latest_query_terms

    assert latest_query_terms([
        {'role': 'user', 'content': 'Old Zephyr question'},
        {'role': 'user', 'content': content},
    ]) == set()


def test_native_responses_query_preserves_evidence_in_pipeline():
    from legroom import CompressConfig, compress

    evidence = 'Zephyr: KEY_73.'
    source = '\n'.join([
        *[f'Checkpoint_{i} verifies certification_{i} hardware_{i} deployment_{i} audit_{i}.' for i in range(60)],
        evidence,
    ])
    query = {'type': 'message', 'role': 'user', 'content': [
        {'type': 'input_text', 'text': 'Find Zephyr.'},
        {'type': 'input_image', 'image_url': 'opaque-image-reference'},
    ]}
    config = CompressConfig(protect_recent=0, text_keep_ratio=0.01, ccr_enabled=False)
    result = compress([{'role': 'assistant', 'content': source}, query], config=config)
    assert evidence in result.messages[0]['content']
    assert result.messages[-1] == query
    assert result.tokens_saved > 0
    unconditioned = compress([{'role': 'assistant', 'content': source}, query], config=CompressConfig(
        protect_recent=0, text_keep_ratio=0.01, ccr_enabled=False, query_aware=False,
    ))
    assert evidence not in unconditioned.messages[0]['content']


@pytest.mark.parametrize('digit', ['7', '\u0667', '\uff17'])
def test_unquoted_single_decimal_identifiers_survive_without_prefix_matches(digit):
    terms = extract_query_terms(f'Find order {digit}.')
    assert digit in terms
    assert query_relevance(f'Order {digit}: approval required.', {digit}) > 0
    assert query_relevance(f'Order {digit}3: unrelated.', {digit}) == 0
    assert query_relevance(f'prefix_{digit}_suffix', {digit}) == 0


def test_unquoted_numeric_query_distinguishes_record_and_avoids_pinning_all_orders():
    rows = [f'Order {i} requires complete approval evidence before processing.' for i in range(100)]
    terms = extract_query_terms('Find order 7.')
    assert distinguishing_query_terms(rows, terms) == {'7'}
    result = TextCompressor(keep_ratio=0.01, min_sentences=1, max_sentences=1).compress(
        '\n'.join(rows), query_terms=terms,
    )
    assert rows[7] in result.compressed
    assert rows[73] not in result.compressed
    assert result.tokens_saved > 0


@pytest.mark.parametrize('identifier', ['x', 'y', 'R', 'C', '\u03b1', 'λ', 'Θ', 'é'])
def test_unquoted_single_letter_identifiers_survive_without_substring_matches(identifier):
    term = identifier.casefold()
    terms = extract_query_terms(f'What is {identifier}?')
    assert term in terms
    assert query_relevance(f'{identifier} is bounded by exact evidence.', {term}) > 0
    for unrelated in (f'prefix_{identifier}_suffix', identifier * 2, identifier + '2'):
        assert query_relevance(unrelated, {term}) == 0
    assert query_relevance('C++ source uses C# interop.', {'c'}) == 0
    assert query_relevance('a is a different Latin identifier.', {'\u03b1'}) == 0


@pytest.mark.parametrize('identifier', ['x', '\u03b1', 'λ'])
def test_single_letter_variable_query_retains_exact_evidence_in_pipeline(identifier):
    from legroom import CompressConfig, compress

    background = [f'Observation batch_{i} contains routine archived measurements.' for i in range(80)]
    evidence = f'{identifier} is 17.003 and must not be rounded before the final comparison.'
    messages = [
        {'role': 'assistant', 'content': '\n'.join([*background[:40], evidence, *background[40:]])},
        {'role': 'user', 'content': f'What is {identifier}?'},
    ]
    result = compress(messages, config=CompressConfig(
        text_keep_ratio=0.01, protect_recent=0, output_shaping=False,
        cross_turn_dedup_enabled=False, ccr_enabled=False,
    ))
    assert evidence in result.messages[0]['content']
    assert result.messages[-1] == messages[-1]
    assert result.tokens_saved > 0
    assert extract_query_terms('I am a user.') == {'am', 'user'}


def test_boolean_evidence_matches_scored_relevance_on_diverse_random_documents():
    import random

    from legroom.analysis.query_relevance import has_query_evidence

    randomizer = random.Random(719)
    tokens = ['checksum', 'x', 'x2', 'prefix_x_suffix', 'C++', 'C#', 'F#', 'Straße',
              'cafe\u0301', '\u03b1', '7', '\u0667', '顧客A7は禁止です', '支払先', '通常の記録', '']
    for _ in range(400):
        content = randomizer.choice([' ', '\n', '. ']).join(randomizer.choices(tokens, k=randomizer.randrange(30)))
        terms = set(randomizer.choices([*tokens, '!!!', 'absent'], k=randomizer.randrange(5)))
        assert has_query_evidence(content, terms) == (query_relevance(content, terms) > 0)


@pytest.mark.parametrize('content,terms', [
    ('background ' * 7000 + 'C++ code', {'c++'}),
    ('background ' * 7000 + 'x2', {'x'}),
    ('a' * 70000 + 'x' + 'a' * 70000, {'x'}),
    ('通常の記録' * 20000 + '顧客A7は禁止です', {'a7'}),
    ('x' * 65535 + ' C++', {'c'}),
    ('x' * 65535 + ' C++', {'c++'}),
])
def test_boolean_evidence_preserves_tokens_across_batch_and_minified_boundaries(content, terms):
    from legroom.analysis.query_relevance import has_query_evidence

    assert has_query_evidence(content, terms) == (query_relevance(content, terms) > 0)


def test_unnarrowed_evidence_batch_matches_independent_relevance_scores():
    import random

    from legroom.analysis.query_relevance import query_evidence_indices

    randomizer = random.Random(842)
    tokens = ['x', 'x2', 'C++', 'C#', 'checksum', 'Straße', 'cafe\u0301', '顧客A7は禁止です', '通常の記録']
    for _ in range(100):
        records = [' '.join(randomizer.choices(tokens, k=randomizer.randrange(30))) for _ in range(20)]
        terms = set(randomizer.choices([*tokens, 'absent'], k=3))
        expected = {index for index, text in enumerate(records) if query_relevance(text, terms) > 0}
        assert query_evidence_indices(records, terms, distinguish=False) == expected


@pytest.mark.parametrize('block_type', [[], {}, None, 17, True])
def test_malformed_query_blocks_do_not_hide_valid_native_text(block_type):
    from copy import deepcopy

    from legroom import CompressConfig, compress
    from legroom.analysis.query_relevance import latest_query_terms

    evidence = 'batch_073 checksum is digest_7192; do not rotate it before approval.'
    source = '\n'.join([
        *[f'Background archive entry_{i} contains an unrelated observation.' for i in range(60)],
        evidence,
    ])
    opaque = {'type': block_type, 'text': 'Unsupported stale_query_token'}
    query = {'role': 'user', 'content': [opaque, {'type': 'input_text', 'text': 'What checksum was recorded for batch_073?'}]}
    messages = [{'role': 'assistant', 'content': source}, query]
    original = deepcopy(messages)
    assert 'batch_073' in latest_query_terms(messages)
    assert 'stale_query_token' not in latest_query_terms(messages)
    result = compress(messages, config=CompressConfig(
        text_keep_ratio=0.01, protect_recent=0, output_shaping=False,
        cross_turn_dedup_enabled=False, ccr_enabled=False,
    ))
    assert evidence in result.messages[0]['content']
    assert result.messages[-1] == query
    assert result.tokens_saved > 0
    assert messages == original
    assert all(report['status'] != 'failed' for report in result.metadata['phase_reports'])
    assert latest_query_terms([
        {'role': 'user', 'content': 'older_question_token'},
        {'role': 'user', 'content': [opaque]},
    ]) == set()


def test_frequent_literal_identifiers_are_not_discarded_for_rare_query_words():
    from legroom.analysis.query_relevance import query_evidence_indices

    for identifier in ('batch079', 'target_replica7', '\uff17'):
        records = [
            f'{identifier} primary is read-only.',
            f'{identifier} secondary remains disabled.',
            f'{identifier} key rotation requires approval.',
            'Unrelated errors were observed elsewhere.',
        ]
        terms = extract_query_terms(f'Summarize {identifier} errors')
        distinctive = distinguishing_query_terms(records, terms)
        assert identifier in distinctive
        assert query_evidence_indices(records, terms) == {0, 1, 2, 3}


@pytest.mark.parametrize('query,identifier,source,distractor', [
    ('批次079的校验和是什么\uff1f', '079', '批次079的校验和为ZQK_8841。', '批次0790的校验和为OTHER。'),
    ('batch_079のチェックサムは\uff1f', 'batch_079', 'Archived batch_079 checksum is ZQK_8841.', 'Archived batch_0790 checksum is OTHER.'),
    ('请查询REV_7331对应的审批记录', 'rev_7331', 'Approval REV_7331 is required.', 'Approval REV_73310 is unrelated.'),
])
def test_unspaced_native_queries_expose_exact_script_boundary_identifiers(query, identifier, source, distractor):
    from legroom.analysis.query_relevance import has_query_evidence

    terms = extract_query_terms(query)
    assert identifier in terms
    assert query_relevance(source, terms) > 0
    assert has_query_evidence(source, terms)
    assert query_relevance(distractor, terms) == 0
    assert not has_query_evidence(distractor, terms)


def test_native_numeric_query_preserves_archived_evidence_in_text_and_pipeline():
    from legroom import CompressConfig, compress
    from legroom.compressors.text_compressor import TextCompressor

    evidence = '批次079的校验和为ZQK_8841。'
    question = '批次079的校验和是什么\uff1f'
    background = [f'历史背景记录{i}包含常规测量信息\uff0c没有特殊变化。' for i in range(80)]
    source = '\n'.join([*background[:60], evidence, *background[60:]])
    compressor = TextCompressor(keep_ratio=0.1, min_sentences=1, max_sentences=3)
    assert evidence not in compressor.compress(source).compressed
    assert evidence in compressor.compress(source, query_terms=extract_query_terms(question)).compressed
    messages = [{'role': 'tool', 'tool_call_id': 'archive', 'content': source},
                {'role': 'user', 'content': question}]
    result = compress(messages, config=CompressConfig(
        protect_recent=0, ccr_enabled=False, adaptive_sizing=False,
        text_keep_ratio=0.1, cross_turn_dedup_enabled=False,
    ))
    assert evidence in result.messages[0]['content']
    assert result.messages[-1] == messages[-1]
    assert result.tokens_saved > 0
