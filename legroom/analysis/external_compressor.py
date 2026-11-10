"""Explicit external compressor commands for matched evaluation."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .subprocess_io import process_environment, run_bounded_process, validate_process_options


class ExternalCompressorError(RuntimeError):
    """A selected compressor failed or violated the result protocol."""


class SubprocessCompressor:
    """Exchange one JSON request/result with an explicitly chosen compressor.

    The command receives schema_version, messages, model, and token_budget
    (null outside budget sweeps), then returns an object containing messages.
    Failed processes abort the experiment instead of inventing a compression
    result. No command is selected from fixture metadata.
    """

    def __init__(self, command: Sequence[str], *, timeout_seconds: float = 300.0,
                 cwd: Path | None = None, environment: Mapping[str, str] | None = None) -> None:
        self.command = validate_process_options(command, timeout_seconds, label='external compressor')
        self.timeout_seconds = timeout_seconds
        self.cwd = (cwd if cwd is not None else Path.cwd()).resolve()
        self.environment = process_environment(environment, label='external compressor')

    @property
    def benchmark_configuration(self) -> dict[str, Any]:
        return {'protocol': 'compressor_json_stdio_v1', 'command': list(self.command),
                'timeout_seconds': self.timeout_seconds, 'cwd': str(self.cwd),
                'environment': 'inherited' if self.environment is None else 'explicit_not_recorded'}

    def __call__(self, messages: list[dict[str, Any]], model: str, token_budget: int | None = None) -> list[dict[str, Any]]:
        payload = json.dumps({'schema_version': 1, 'messages': messages, 'model': model,
                              'token_budget': token_budget}, ensure_ascii=False, allow_nan=False)
        try:
            completed = run_bounded_process(
                self.command, payload, timeout_seconds=self.timeout_seconds, cwd=self.cwd,
                environment=self.environment, error_type=ExternalCompressorError, label='external compressor',
            )
        except subprocess.TimeoutExpired as exc:
            raise ExternalCompressorError('external compressor timed out') from exc
        except OSError as exc:
            raise ExternalCompressorError(f'external compressor could not start ({type(exc).__name__})') from exc
        if completed.returncode != 0:
            raise ExternalCompressorError(f'external compressor exited with status {completed.returncode}')

        def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError('duplicate object field')
                result[key] = value
            return result

        def finite_float(value: str) -> float:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError('non-finite number')
            return number

        def invalid_constant(value: str) -> Any:
            raise ValueError('non-JSON numeric constant')

        try:
            document = json.loads(completed.stdout, object_pairs_hook=unique_fields,
                                  parse_float=finite_float, parse_constant=invalid_constant)
            output = document.get('messages') if isinstance(document, dict) else None
            if not isinstance(output, list) or not all(isinstance(message, dict) for message in output):
                raise ValueError('messages must be an array of objects')
            json.dumps(output, ensure_ascii=False, allow_nan=False).encode('utf-8')
        except (ValueError, RecursionError) as exc:
            raise ExternalCompressorError('external compressor emitted an invalid JSON messages result') from exc
        return output
