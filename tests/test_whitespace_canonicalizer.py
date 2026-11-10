"""Implicit cache formatting must not rewrite source evidence."""

import json

import pytest

from legroom import CompressConfig, compress
from legroom.compressors.whitespace_canonicalizer import WhitespaceCanonicalizer


@pytest.mark.parametrize('source', [
    ' /srv/two  spaces/file.txt\t\n', 'Cafe\u0301\u00a0label',
    'def example():\r\n\treturn "two  spaces"  \r\n',
])
def test_whitespace_formatter_is_byte_preserving_without_explicit_lossy_opt_in(source):
    result = WhitespaceCanonicalizer().normalize(source, backend='llama_cpp')
    assert result.text.encode() == source.encode()
    assert result.changes == result.tokens_saved == 0


def test_explicit_lossy_display_formatting_remains_available():
    result = WhitespaceCanonicalizer().normalize('a\t\t b  \n', backend='llama_cpp', allow_lossy=True)
    assert result.text == 'a b\n'
    assert result.changes > 0


def _llama_config():
    return CompressConfig(backend='llama_cpp', compress_enabled=False, ccr_enabled=False,
                          cache_align_enabled=False, cross_turn_dedup_enabled=False,
                          thinking_compact_enabled=False, protect_recent=0)


def test_llama_pipeline_preserves_literal_json_values_after_canonicalization():
    values = {'path': '/srv/two  spaces/file.txt', 'label': 'Cafe\u0301', 'separator': 'A\u00a0B', 'empty': '  '}
    source = json.dumps(values, ensure_ascii=False)
    result = compress([{'role': 'assistant', 'content': source}, {'role': 'user', 'content': 'Continue.'}],
                      config=_llama_config())
    actual = json.loads(result.messages[0]['content'])
    assert actual == values
    assert actual['label'].encode() == values['label'].encode()
    assert 'whitespace_canonicalization' not in result.transforms_applied


@pytest.mark.parametrize('source', [
    'def example():\r\n\treturn "two  spaces"  \r\n',
    'The literal path is /srv/two  spaces/file.txt and remains unchanged.\n',
])
def test_llama_pipeline_preserves_code_indentation_and_plain_literal_whitespace(source):
    result = compress([{'role': 'assistant', 'content': source}, {'role': 'user', 'content': 'Continue.'}],
                      config=_llama_config())
    assert result.messages[0]['content'].encode() == source.encode()


def test_llama_pipeline_preserves_line_numbers_indices_and_steps():
    source = 'Location src/main.py:42 uses items[7] during step 3.'
    result = compress([{'role': 'assistant', 'content': source}, {'role': 'user', 'content': 'Continue.'}],
                      config=_llama_config())
    assert result.messages[0]['content'] == source
    assert 'sequential_normalization' not in result.transforms_applied


@pytest.mark.parametrize('enabled', [False, True])
def test_llama_pipeline_preserves_json_looking_program_string_values(enabled):
    import ast
    from dataclasses import replace

    source = 'PAYLOAD = \'  {"zebra_field":1,"apple_field":2,"other_field":3}  \'\n'
    config = replace(_llama_config(), compress_enabled=enabled)
    result = compress([{'role': 'assistant', 'content': source}, {'role': 'user', 'content': 'Continue.'}], config=config)
    assert ast.dump(ast.parse(result.messages[0]['content'])) == ast.dump(ast.parse(source))
