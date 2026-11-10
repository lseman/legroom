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
    ({'max_output_chars': 2}, 'plain passthrough'),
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


@pytest.mark.parametrize('block_type', ['text', 'input_text', 'output_text'])
def test_expand_native_text_block_restores_exact_patch_in_real_process(block_type):
    source, packed = _packed_diff()
    document = {'messages': [{'role': 'assistant', 'content': [
        {'type': 'input_image', 'image_url': 'opaque'}, {'type': block_type, 'text': packed},
    ]}]}
    process = subprocess.run(
        [sys.executable, '-m', 'legroom.integration.cli', 'expand', '--message-index', '0', '--block-index', '1'],
        input=json.dumps(document).encode(), capture_output=True, check=True,
    )
    assert process.stdout == source.encode()
    assert not process.stderr


@pytest.mark.parametrize('options,document', [
    ({'block_index': 0}, []),
    ({'message_index': 0, 'block_index': -1}, [{'content': []}]),
    ({'message_index': 0, 'block_index': 2}, [{'content': []}]),
    ({'message_index': 0, 'block_index': 0}, [{'content': 'scalar'}]),
    ({'message_index': 0, 'block_index': 0}, [{'content': [{'type': 'input_image', 'text': 'opaque'}]}]),
])
def test_invalid_native_block_selection_preserves_output(tmp_path, options, document):
    source, output = tmp_path / 'input.json', tmp_path / 'output.patch'
    source.write_text(json.dumps(document))
    output.write_bytes(b'keep existing output')
    with pytest.raises(SystemExit) as exc:
        expand_stdin(str(source), str(output), **options)
    assert exc.value.code == 1
    assert output.read_bytes() == b'keep existing output'


def test_expand_output_cap_counts_unicode_characters_in_real_process():
    command = [sys.executable, '-m', 'legroom.integration.cli', 'expand', '--max-output-chars', '3']
    accepted = subprocess.run(command, input='🦉🦉🦉'.encode(), capture_output=True)
    assert accepted.returncode == 0
    assert accepted.stdout == '🦉🦉🦉'.encode()
    rejected = subprocess.run(command, input='🦉🦉🦉🦉'.encode(), capture_output=True)
    assert rejected.returncode == 1
    assert not rejected.stdout
    assert b'max_output_chars' in rejected.stderr


def test_native_block_passthrough_cannot_bypass_output_cap(tmp_path):
    source, output = tmp_path / 'result.json', tmp_path / 'existing.txt'
    source.write_text(json.dumps({'messages': [{'role': 'assistant', 'content': [
        {'type': 'output_text', 'text': 'oversized plain source evidence'},
    ]}]}))
    output.write_bytes(b'existing evidence')
    with pytest.raises(SystemExit, match='1'):
        expand_stdin(str(source), str(output), message_index=0, block_index=0, max_output_chars=4)
    assert output.read_bytes() == b'existing evidence'


def test_expand_native_function_output_selects_payload_in_real_process():
    source, packed = _packed_diff()
    document = {'messages': [{'type': 'function_call_output', 'call_id': 'lookup_1', 'output': packed}]}
    process = subprocess.run(
        [sys.executable, '-m', 'legroom.integration.cli', 'expand', '--message-index', '0'],
        input=json.dumps(document).encode(), capture_output=True, check=True,
    )
    assert process.stdout == source.encode()


@pytest.mark.parametrize('failure', ['fsync', 'replace'])
def test_output_write_failure_preserves_existing_artifact_and_cleans_temporary_file(tmp_path, monkeypatch, failure):
    import legroom.integration.cli as module

    source = tmp_path / 'source.txt'
    source.write_text('New complete artifact.')
    destination = tmp_path / 'output.txt'
    destination.write_bytes(b'Existing exact artifact.\r\n')

    def fail(*args, **kwargs):
        raise OSError('Simulated output failure')

    monkeypatch.setattr(module.os, failure, fail)
    with pytest.raises(SystemExit) as error:
        expand_stdin(str(source), str(destination))
    assert error.value.code == 1
    assert destination.read_bytes() == b'Existing exact artifact.\r\n'
    assert list(tmp_path.glob('.legroom-*.tmp')) == []


def test_in_place_expansion_preserves_existing_mode_and_exact_patch_bytes(tmp_path):
    import stat

    original, packed = _packed_diff()
    path = tmp_path / 'artifact.json'
    path.write_text(packed)
    path.chmod(0o640)
    expand_stdin(str(path), str(path))
    assert path.read_bytes() == original.encode('utf-8')
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert list(tmp_path.glob('.legroom-*.tmp')) == []


def test_atomic_expansion_follows_existing_output_symlink(tmp_path):
    source = tmp_path / 'source.txt'
    source.write_text('New complete artifact.')
    target = tmp_path / 'target.txt'
    target.write_text('Existing artifact.')
    output = tmp_path / 'output.txt'
    output.symlink_to(target.name)
    expand_stdin(str(source), str(output))
    assert output.is_symlink()
    assert target.read_bytes() == b'New complete artifact.'
    assert list(tmp_path.glob('.legroom-*.tmp')) == []


@pytest.mark.skipif(sys.platform == 'win32', reason='requires the POSIX stdout device')
def test_expansion_can_stream_to_explicit_stdout_device(tmp_path):
    source = tmp_path / 'source.txt'
    source.write_bytes(b'Exact output\r\nwithout final newline')
    result = subprocess.run([
        sys.executable, '-m', 'legroom.integration.cli', 'expand', str(source), '--output', '/dev/stdout',
    ], capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == source.read_bytes()


@pytest.mark.parametrize('name', ['max_output_chars', 'max_rows', 'max_segments', 'max_records'])
@pytest.mark.parametrize('value', [True, False, 1.5, float('nan'), float('inf'), '10', None, [], {}])
def test_invalid_expansion_limits_fail_before_input_io(monkeypatch, capsys, name, value):
    from pathlib import Path

    def unexpected(*args, **kwargs):
        pytest.fail('invalid options must fail before reading input')

    monkeypatch.setattr(Path, 'read_bytes', unexpected)
    with pytest.raises(SystemExit) as error:
        expand_stdin('unread-input.json', **{name: value})
    assert error.value.code == 1
    assert name in capsys.readouterr().err


@pytest.mark.parametrize('name', ['message_index', 'block_index'])
@pytest.mark.parametrize('value', [True, False, 1.5, float('nan'), '0', [], {}, -1])
def test_invalid_expansion_selectors_fail_before_input_io(monkeypatch, capsys, name, value):
    from pathlib import Path

    def unexpected(*args, **kwargs):
        pytest.fail('invalid selectors must fail before reading input')

    monkeypatch.setattr(Path, 'read_bytes', unexpected)
    options = {'message_index': 0, name: value}
    with pytest.raises(SystemExit) as error:
        expand_stdin('unread-input.json', **options)
    assert error.value.code == 1
    assert name in capsys.readouterr().err


@pytest.mark.parametrize('block_type', [[], {}])
def test_unhashable_selected_block_types_produce_normal_expansion_error(tmp_path, block_type):
    source = tmp_path / 'source.json'
    source.write_text(json.dumps([{'content': [{'type': block_type, 'text': 'opaque'}]}]))
    destination = tmp_path / 'output.txt'
    destination.write_text('Keep this artifact.')
    with pytest.raises(SystemExit) as error:
        expand_stdin(str(source), str(destination), message_index=0, block_index=0)
    assert error.value.code == 1
    assert destination.read_text() == 'Keep this artifact.'


def test_package_module_entrypoint_expands_exact_patch_bytes():
    source, packed = _packed_diff()
    process = subprocess.run(
        [sys.executable, '-m', 'legroom', 'expand'],
        input=packed.encode('utf-8'), capture_output=True,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout == source.encode('utf-8')
    assert process.stderr == b''


def test_package_module_entrypoint_exposes_cli_help_without_starting_proxy():
    process = subprocess.run([sys.executable, '-m', 'legroom', '--help'], capture_output=True)
    assert process.returncode == 0, process.stderr
    for command in (b'compress', b'expand', b'proxy'):
        assert command in process.stdout
    assert process.stderr == b''


@pytest.mark.parametrize('raw', [
    '{"messages":[],"messages":[{"content":"different"}]}',
    '[{"content":"first","content":"second"}]',
    '[{"content":"source","metadata":1e999}]',
])
def test_ambiguous_selected_conversation_json_preserves_output(tmp_path, raw):
    source = tmp_path / 'source.json'
    source.write_text(raw)
    output = tmp_path / 'output.txt'
    output.write_text('Existing artifact.')
    with pytest.raises(SystemExit) as error:
        expand_stdin(str(source), str(output), message_index=0)
    assert error.value.code == 1
    assert output.read_text() == 'Existing artifact.'
