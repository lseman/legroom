"""Shared runner configuration must preserve argv and fail before execution."""

import sys

import pytest

from legroom.analysis.external_compressor import SubprocessCompressor
from legroom.analysis.task_replay import SubprocessTaskRunner


@pytest.mark.parametrize('factory', [SubprocessCompressor, SubprocessTaskRunner])
@pytest.mark.parametrize('command', ['python', b'python', [''], [sys.executable, 'bad\0arg'], [sys.executable, 'bad\ud800arg']])
def test_command_is_an_argv_sequence_with_valid_os_strings(factory, command):
    with pytest.raises(ValueError, match='command'):
        factory(command)


@pytest.mark.parametrize('factory', [SubprocessCompressor, SubprocessTaskRunner])
def test_generator_command_cannot_be_consumed_during_validation(factory):
    with pytest.raises(ValueError, match='argument sequence'):
        factory(iter([sys.executable, '-c', 'pass']))


@pytest.mark.parametrize('factory', [SubprocessCompressor, SubprocessTaskRunner])
def test_unrepresentable_timeout_reports_value_error(factory):
    with pytest.raises(ValueError, match='timeout must be finite'):
        factory([sys.executable], timeout_seconds=10**400)


@pytest.mark.parametrize('factory', [SubprocessCompressor, SubprocessTaskRunner])
@pytest.mark.parametrize('environment', [{'KEY': None}, {'BAD=KEY': 'value'}, {'KEY': 'secret\0value'}, {'KEY': 'secret\ud800value'}])
def test_invalid_environment_is_rejected_without_echoing_values(factory, environment):
    with pytest.raises(ValueError, match='environment') as error:
        factory([sys.executable], environment=environment)
    assert 'secret' not in str(error.value)
    assert 'value' not in str(error.value).replace('values', '')


@pytest.mark.parametrize('factory', [SubprocessCompressor, SubprocessTaskRunner])
def test_argv_and_environment_are_copied_and_empty_values_are_preserved(factory):
    command = [sys.executable, '-c', 'pass', '']
    environment = {'CHECK': ''}
    runner = factory(command, environment=environment)
    command[-1] = 'changed'
    environment['CHECK'] = 'changed'
    assert runner.command[-1] == ''
    assert runner.environment == {'CHECK': ''}
