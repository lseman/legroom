"""Reversible artifacts can be expanded without losing patch wire bytes."""

import csv
import io
import json
import subprocess
import sys
from io import StringIO

import pytest

from legroom.compressors.csv_compressor import CSVCompressor
from legroom.compressors.git_diff_compressor import GitDiffCompressor
from legroom.integration.cli import expand_stdin, main


def _packed_diff():
    source = ''.join(
        f'diff --git a/service_{index}.py b/service_{index}.py\r\n'
        f'--- a/service_{index}.py\r\n+++ b/service_{index}.py\r\n'
        '@@ -1 +1 @@\r\n'
        '-previous deployment policy requires a complete review of all recorded evidence\r\n'
        '+東京 deployment policy requires do-not-rotate-K73 before any approval\r\n'
        '\\ No newline at end of file\r\n'
        for index in range(30)
    )
    result = GitDiffCompressor().compress(source)
    assert result.tokens_saved > 0
    return source, result.compressed


def test_expand_cli_real_process_preserves_crlf_unicode_and_no_final_newline():
    source, packed = _packed_diff()
    process = subprocess.run(
        [sys.executable, '-m', 'legroom.integration.cli', 'expand'],
        input=packed.encode(), capture_output=True, check=True,
    )
    assert process.stdout == source.encode()
    assert not process.stderr
    # Plain text passes through without appending a newline or translating CRLF.
    plain = b'original\r\nwithout final newline'
    process = subprocess.run(
        [sys.executable, '-m', 'legroom.integration.cli', 'expand'],
        input=plain, capture_output=True, check=True,
    )
    assert process.stdout == plain


@pytest.mark.parametrize('wrapper', ['result', 'messages'])
def test_expand_cli_selects_message_content_and_writes_exact_patch(tmp_path, monkeypatch, wrapper):
    source, packed = _packed_diff()
    messages = [{'role': 'system', 'content': 'Policy'}, {'role': 'tool', 'content': packed}]
    document = {'messages': messages, 'tokens_saved': 300} if wrapper == 'result' else messages
    input_path, output_path = tmp_path / 'compressed.json', tmp_path / 'restored.patch'
    input_path.write_text(json.dumps(document))
    monkeypatch.setattr(sys, 'argv', [
        'legroom', 'expand', str(input_path), '--message-index', '1', '-o', str(output_path),
    ])
    main()
    assert output_path.read_bytes() == source.encode()


def test_expand_cli_table_restores_all_cells(tmp_path):
    rows = [['record_id', 'policy', 'note']] + [
        [str(index), 'Never rotate do-not-rotate-K73 before approval.', 'line one\n東京 line two']
        for index in range(40)
    ]
    buffer = io.StringIO(newline='')
    csv.writer(buffer).writerows(rows)
    packed = CSVCompressor().compress(buffer.getvalue())
    assert packed.tokens_saved > 0
    input_path, output_path = tmp_path / 'packed.json', tmp_path / 'restored.csv'
    input_path.write_text(packed.compressed)
    expand_stdin(str(input_path), str(output_path), format='table')
    with output_path.open(newline='') as output:
        assert list(csv.reader(output)) == rows


@pytest.mark.parametrize('options,content', [
    ({'message_index': -1}, '[]'),
    ({'message_index': 3}, '[{"content":"value"}]'),
    ({'message_index': 0}, '[{"content":[]}]'),
    ({'message_index': 0}, '{"messages":null}'),
    ({'message_index': 0}, 'not JSON'),
    ({'format': 'diff'}, '{"_legroom_table":1}'),
    ({'format': 'table'}, '{"_legroom_diff":1}'),
    ({}, '{"_legroom_diff":1,"_legroom_table":1}'),
    ({}, '{"_legroom_diff":1,"dictionary":[],"segments":[0]}'),
    ({'max_output_chars': 2}, '{"_legroom_diff":1,"dictionary":["large"],"segments":[0]}'),
    ({'max_output_chars': 0}, 'plain'),
    ({'max_rows': 0}, 'plain'),
    ({'max_segments': 0}, 'plain'),
])
def test_expand_cli_errors_leave_existing_output_untouched(tmp_path, monkeypatch, capsys, options, content):
    output = tmp_path / 'existing.patch'
    output.write_bytes(b'existing evidence\r\n')
    monkeypatch.setattr(sys, 'stdin', StringIO(content))
    with pytest.raises(SystemExit, match='1'):
        expand_stdin(output_file=str(output), **options)
    assert output.read_bytes() == b'existing evidence\r\n'
    captured = capsys.readouterr()
    assert not captured.out
    assert 'Error:' in captured.err
    assert 'Traceback' not in captured.err


def test_expand_cli_rejects_non_utf8_without_creating_output(tmp_path, capsys):
    source, output = tmp_path / 'invalid.bin', tmp_path / 'result.patch'
    source.write_bytes(b'\xff\xfe')
    with pytest.raises(SystemExit, match='1'):
        expand_stdin(str(source), str(output))
    assert not output.exists()
    assert 'Error:' in capsys.readouterr().err


def test_expand_cli_does_not_recursively_interpret_restored_source(monkeypatch, capsys):
    original = '{"_legroom_table":1,"not_a_table":"source evidence"}'
    packed = {'_legroom_diff': 1, 'dictionary': [original], 'segments': [0]}
    monkeypatch.setattr(sys, 'stdin', StringIO(json.dumps(packed)))
    expand_stdin()
    assert capsys.readouterr().out == original


def test_expand_cli_records_auto_detection_and_limits(tmp_path, monkeypatch, capsys):
    from legroom.compressors.smart_crusher import SmartCrusher

    rows = [{'id': index, 'policy': 'Never rotate do-not-rotate-K73 before approval.'} for index in range(40)]
    packed = SmartCrusher().compress(json.dumps(rows)).compressed
    source, target = tmp_path / 'packed.json', tmp_path / 'restored.json'
    source.write_text(packed)
    expand_stdin(str(source), str(target))
    assert json.loads(target.read_text()) == rows
    monkeypatch.setattr(sys, 'argv', [
        'legroom', 'expand', str(source), '--format', 'records', '--max-records', '2', '-o', str(target),
    ])
    with pytest.raises(SystemExit, match='1'):
        main()
    assert json.loads(target.read_text()) == rows
    assert 'record limit' in capsys.readouterr().err
