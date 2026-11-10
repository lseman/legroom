"""Compare standard and optional local ONNX compression on the same trace suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from threading import Lock
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from legroom.analysis.evaluation import (  # noqa: E402
    EvaluationSuite,
    format_markdown,
    legroom_strategy,
)
from legroom.compressors.ml_compressor import MLTextCompressor  # noqa: E402


def _fingerprint(path: Path) -> dict[str, str | int]:
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest, 'bytes': path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=PROJECT_ROOT / 'benchmarks' / 'suite-v1.json')
    parser.add_argument('--model', default='gpt-4o', help='Token-estimator model name')
    parser.add_argument('--model-path', type=Path, default=PROJECT_ROOT / 'models/kompress-v2-base/onnx/kompress-fp32.onnx')
    parser.add_argument('--tokenizer-path', type=Path, default=PROJECT_ROOT / 'models/kompress-v2-base/tokenizer.json')
    parser.add_argument('--retention-threshold', type=float, default=0.5)
    parser.add_argument('--min-compression-ratio', type=float, default=0.15)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--json', action='store_true', dest='as_json')
    args = parser.parse_args()
    if args.repeat <= 0:
        parser.error('--repeat must be positive')
    if not 0 <= args.retention_threshold <= 1:
        parser.error('--retention-threshold must be finite and in [0, 1]')
    if not 0 <= args.min_compression_ratio < 1:
        parser.error('--min-compression-ratio must be finite and in [0, 1)')
    try:
        artifacts = {'model': _fingerprint(args.model_path), 'tokenizer': _fingerprint(args.tokenizer_path)}
        probe = MLTextCompressor(
            model_path=str(args.model_path), tokenizer_path=str(args.tokenizer_path),
            retention_threshold=args.retention_threshold, min_compression_ratio=args.min_compression_ratio,
        )
        # A missing/unloadable resource normally falls back. This explicit ML
        # experiment must execute inference before it can claim to measure ML.
        offsets, scores, windows = probe._score('Local inference validation preserves source evidence.')
        if not offsets or len(offsets) != len(scores) or windows < 1:
            raise ValueError('local inference validation produced no aligned scores')
    except (OSError, ImportError, ValueError, AssertionError, RuntimeError) as exc:
        parser.error(f'local ML inference is unavailable ({type(exc).__name__})')
    suite = EvaluationSuite.load(args.suite)
    suite.strategies = {
        'legroom': legroom_strategy(),
        'legroom_ml': legroom_strategy(
            ml_compress_enabled=True, ml_model_path=str(args.model_path), ml_tokenizer_path=str(args.tokenizer_path),
            retention_threshold=args.retention_threshold, min_compression_ratio=args.min_compression_ratio,
        ),
    }
    outcomes: Counter[str] = Counter()
    noop_reasons: Counter[str] = Counter()
    scored_windows = 0
    observation_lock = Lock()
    original_compress = MLTextCompressor.compress

    def observed_compress(compressor: MLTextCompressor, *values: Any, **options: Any) -> Any:
        nonlocal scored_windows
        result = original_compress(compressor, *values, **options)
        with observation_lock:
            outcomes[result.strategy] += 1
            if result.strategy == 'ml_compressor_noop':
                noop_reasons[result.metadata.get('reason', 'unspecified')] += 1
            scored_windows += result.metadata.get('windows', 0)
        return result

    with patch.object(MLTextCompressor, 'compress', observed_compress):
        report = suite.run(model=args.model, repeat=args.repeat)
    if artifacts != {'model': _fingerprint(args.model_path), 'tokenizer': _fingerprint(args.tokenizer_path)}:
        parser.error('ML artifacts changed during evaluation; results discarded')
    report.metadata['local_ml_experiment'] = {
        'artifacts': artifacts, 'inference_probe_windows': windows,
        'ml_pass_calls': sum(outcomes.values()), 'ml_pass_outcomes': dict(outcomes),
        'ml_scored_windows': scored_windows, 'ml_noop_reasons': dict(noop_reasons),
        'resource_warmup': 'inference probe before measured trials',
        'quality_scope': 'offline retention and structure checks, not model answers',
        'benchmark_script': _fingerprint(Path(__file__).resolve()),
    }
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True) if args.as_json else format_markdown(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
