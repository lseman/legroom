"""Available local provenance for offline evaluation reports."""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, fields, is_dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .._version import __version__
from ..runtime.config import CompressConfig


def _redact_endpoint(endpoint: str) -> str:
    try:
        parsed = urlsplit(endpoint)
        query = []
        for key, value in parse_qsl(parsed.query, keep_blank_values=True):
            normalized = key.casefold().replace('-', '').replace('_', '')
            if normalized in {'key', 'auth', 'sig'} or any(
                marker in normalized for marker in ('token', 'secret', 'signature', 'credential', 'password', 'apikey', 'authorization')
            ):
                value = '[configured]'
            query.append((key, value))
        return urlunsplit((parsed.scheme, parsed.netloc.rsplit('@', 1)[-1], parsed.path, urlencode(query), ''))
    except ValueError:
        return '[configured]'


def config_metadata(config: CompressConfig) -> dict[str, Any]:
    """Record declared compression settings without API credentials."""
    values = asdict(config)
    values['llm_api_key'] = '[configured]' if config.llm_api_key else None
    if config.llm_api_base:
        values['llm_api_base'] = _redact_endpoint(config.llm_api_base)
    return values


def callable_metadata(callback: Any) -> dict[str, Any]:
    module = getattr(callback, '__module__', type(callback).__module__)
    name = getattr(callback, '__qualname__', type(callback).__qualname__)
    provider = getattr(callback, '_legroom_config_provider', None)
    metadata: dict[str, Any] = {
        'implementation': f'{module}.{name}',
        'kind': 'package_callable' if module.startswith('legroom.') else 'external_callable',
        'configuration_recorded': callable(provider),
    }
    if callable(provider):
        metadata['compression_config'] = config_metadata(provider())
    external = getattr(callback, 'benchmark_configuration', None)
    if isinstance(external, dict):
        metadata['configuration_recorded'] = True
        metadata['external_compressor_config'] = external
    return metadata


def evaluation_provenance(fixtures: Sequence[Any], *, repeat: int) -> dict[str, Any]:
    """Fingerprint fixture truth and package source outside measured windows.

    Non-JSON task metadata is allowed for custom evaluators. Its fingerprint is
    explicitly unavailable rather than based on unstable object repr strings.
    """
    metadata: dict[str, Any] = {
        'repeat': repeat,
        'legroom_version': __version__,
        'python_version': platform.python_version(),
        'python_implementation': platform.python_implementation(),
    }
    def dataclass_fields(value: Any) -> dict[str, Any]:
        if not isinstance(value, type) and is_dataclass(value):
            return {field.name: getattr(value, field.name) for field in fields(value)}
        raise TypeError("fixture metadata is not JSON serializable")

    try:
        corpus = json.dumps(list(fixtures), default=dataclass_fields, sort_keys=True, ensure_ascii=False, allow_nan=False)
        metadata['corpus_sha256'] = hashlib.sha256(corpus.encode()).hexdigest()
    except (TypeError, ValueError, RecursionError) as exc:
        metadata['corpus_sha256'] = None
        metadata['corpus_fingerprint_error'] = type(exc).__name__
    code_hash = hashlib.sha256()
    source_root = Path(__file__).resolve().parents[1]
    source_count = 0
    try:
        for path in sorted(source_root.rglob('*.py')):
            code_hash.update(str(path.relative_to(source_root)).encode())
            code_hash.update(b'\0')
            code_hash.update(path.read_bytes())
            code_hash.update(b'\0')
            source_count += 1
        metadata['source_sha256'] = code_hash.hexdigest() if source_count else None
    except OSError as exc:
        metadata['source_sha256'] = None
        metadata['source_fingerprint_error'] = type(exc).__name__
    metadata['source_file_count'] = source_count
    dependencies: dict[str, str | None] = {}
    for package in ('tiktoken', 'PyYAML', 'numpy', 'onnxruntime', 'tokenizers'):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    metadata['dependency_versions'] = dependencies
    return metadata
