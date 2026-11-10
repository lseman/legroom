"""Compare standard and optional semantic dedup with verified local inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from legroom.analysis.evaluation import EvaluationSuite, legroom_strategy  # noqa: E402
from legroom.compressors import semantic_dedup as semantic  # noqa: E402


def fingerprint(path: Path) -> dict[str, Any]:
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return {'path': str(path.resolve()), 'sha256': digest, 'bytes': path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=PROJECT_ROOT / 'benchmarks/suite-v1.json')
    parser.add_argument('--model', default='gpt-4o', help='Token estimator, not a downstream inference model')
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--tokenizer-path', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.85)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if args.repeat <= 0 or not 0 <= args.threshold <= 1:
        parser.error('repeat must be positive and threshold must be finite in [0, 1]')
    try:
        artifacts = {'model': fingerprint(args.model_path), 'tokenizer': fingerprint(args.tokenizer_path)}
        probe = semantic.SemanticDedup(model_path=str(args.model_path), vocab_path=str(args.tokenizer_path))
        if not probe._ensure_loaded():
            raise ValueError('model/tokenizer unavailable')
        vector = semantic._embed_text('This is an example sentence', probe._session, probe._tokenizer, OrderedDict())
        if vector is None:
            raise ValueError('local inference produced no embedding')
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        parser.error(f'local semantic inference unavailable ({type(exc).__name__})')
    suite = EvaluationSuite.load(args.suite)
    suite.strategies = {
        'legroom': legroom_strategy(),
        'legroom_semantic': legroom_strategy(
            semantic_dedup_enabled=True, semantic_dedup_threshold=args.threshold,
            semantic_dedup_model_path=str(args.model_path), semantic_dedup_vocab_path=str(args.tokenizer_path),
        ),
    }
    counts: Counter[str] = Counter()
    original_load, original_batch, original_dedup = semantic._load_onnx_session, semantic._embed_batch, semantic.SemanticDedup.dedup

    class ObservedSession:
        def __init__(self, session: Any) -> None:
            self.session = session

        def get_inputs(self) -> Any:
            return self.session.get_inputs()

        def run(self, names: Any, inputs: Any) -> Any:
            counts['inference_calls'] += 1
            try:
                result = self.session.run(names, inputs)
            except Exception:
                counts['inference_errors'] += 1
                raise
            counts['inference_rows'] += len(inputs['input_ids'])
            return result

    def observed_load(path: str) -> Any:
        counts['model_load_calls'] += 1
        session = original_load(path)
        if session is None:
            counts['model_load_failures'] += 1
            return None
        return ObservedSession(session)

    def observed_batch(texts: Any, *values: Any) -> Any:
        result = original_batch(texts, *values)
        counts['embedding_inputs'] += len(texts)
        counts['usable_embeddings'] += sum(vector is not None for vector in result)
        counts['unusable_embeddings'] += sum(vector is None for vector in result)
        return result

    def observed_dedup(compressor: Any, *values: Any, **options: Any) -> Any:
        result = original_dedup(compressor, *values, **options)
        counts['semantic_pass_calls'] += 1
        counts['semantic_passes_with_savings'] += result.tokens_saved > 0
        counts['replacements'] += result.dedup_count
        counts['stage_tokens_saved'] += result.tokens_saved
        return result

    with (patch.object(semantic, '_load_onnx_session', observed_load),
          patch.object(semantic, '_embed_batch', observed_batch),
          patch.object(semantic.SemanticDedup, 'dedup', observed_dedup)):
        report = suite.run(model=args.model, repeat=args.repeat)
    if counts['model_load_failures'] or counts['inference_errors']:
        parser.error('semantic experiment did not complete successful local inference; results discarded')
    if artifacts != {'model': fingerprint(args.model_path), 'tokenizer': fingerprint(args.tokenizer_path)}:
        parser.error('semantic resources changed during evaluation; results discarded')
    report.metadata['local_semantic_experiment'] = {
        'artifacts': artifacts, 'observations': dict(counts), 'probe_embedding_dimensions': len(vector),
        'benchmark_script': fingerprint(Path(__file__)),
        'resource_warmup': 'standalone inference probe before trials; per-pipeline loading remains measured',
        'quality_scope': 'offline retention and structural checks, not downstream model answers',
    }
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
