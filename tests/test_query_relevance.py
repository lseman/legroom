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
