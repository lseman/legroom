"""External baselines must execute explicitly and return measurable candidates."""

import sys

import pytest

from legroom.analysis.external_compressor import ExternalCompressorError, SubprocessCompressor


def test_external_compressor_receives_only_context_model_and_budget(tmp_path):
    script = '''import json, sys
request = json.load(sys.stdin)
assert set(request) == {'schema_version', 'messages', 'model', 'token_budget'}
assert request['schema_version'] == 1 and request['model'] == 'test-model'
assert request['token_budget'] == 37
json.dump({'messages': request['messages']}, sys.stdout)
'''
    compressor = SubprocessCompressor((sys.executable, '-c', script), cwd=tmp_path)
    messages = [{'role': 'user', 'content': 'source evidence'}]
    assert compressor(messages, 'test-model', 37) == messages
    assert compressor.benchmark_configuration['cwd'] == str(tmp_path)
    assert 'environment' in compressor.benchmark_configuration


@pytest.mark.parametrize('output', [
    'not json', '{"messages":[],"messages":[]}', '{"messages":[42]}',
    '{"messages":[{"content":NaN}]}', '{"messages":[{"content":1e999}]}',
    '{"messages":[{"content":"\\ud800"}]}', '[]',
])
def test_invalid_external_output_is_an_experiment_error(output):
    script = f'import sys; sys.stdout.write({output!r})'
    compressor = SubprocessCompressor((sys.executable, '-c', script))
    with pytest.raises(ExternalCompressorError, match='invalid JSON messages'):
        compressor([], 'test')


def test_nonzero_exit_cannot_supply_a_candidate():
    compressor = SubprocessCompressor((sys.executable, '-c', 'print(\'{"messages":[]}\'); raise SystemExit(3)'))
    with pytest.raises(ExternalCompressorError, match='status 3'):
        compressor([], 'test')


def test_timeout_and_capture_limits_are_enforced():
    compressor = SubprocessCompressor((sys.executable, '-c', 'import time; time.sleep(10)'), timeout_seconds=0.05)
    with pytest.raises(ExternalCompressorError, match='timed out'):
        compressor([], 'test')
    compressor = SubprocessCompressor((sys.executable, '-c', 'import os; os.write(1, b"x" * 1100000)'))
    with pytest.raises(ExternalCompressorError, match='exceeded 1 MB'):
        compressor([], 'test')


@pytest.mark.parametrize('command', ['', 'python', [], ['']])
def test_invalid_commands_are_rejected(command):
    with pytest.raises(ValueError, match='command'):
        SubprocessCompressor(command)


def test_external_compressor_preserves_empty_argument_and_environment_value():
    script = "import json,os,sys; assert sys.argv[1] == ''; assert os.environ['CHECK'] == ''; r=json.load(sys.stdin); json.dump({'messages':r['messages']},sys.stdout)"
    compressor = SubprocessCompressor((sys.executable, '-c', script, ''), environment={'CHECK': ''})
    messages = [{'role': 'user', 'content': 'Exact evidence.'}]
    assert compressor(messages, 'test') == messages
