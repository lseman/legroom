"""Check local MiniLM pooling against a direct NumPy reference, without an API."""

import argparse
import hashlib
import json
import platform
import sys
from collections import OrderedDict
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legroom.compressors.semantic_dedup import (
    SemanticDedup,
    _cosine_similarity,
    _embed_batch,
    _embed_text,
)


def fingerprint(path):
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--tokenizer-path', type=Path, required=True)
    parser.add_argument('--model-revision', required=True)
    args = parser.parse_args()
    import numpy as np

    dedup = SemanticDedup(model_path=str(args.model_path), vocab_path=str(args.tokenizer_path), min_bytes=0)
    if not dedup._ensure_loaded():
        parser.error(dedup._load_error)
    session, tokenizer = dedup._session, dedup._tokenizer
    texts = ["This is an example sentence", "Each sentence is converted",
             "The archive records a completed delivery with its timestamp and source identifier."]
    cache = OrderedDict()
    batched = _embed_batch(texts, session, tokenizer, cache)
    errors = []
    batch_errors = []
    cls_differences = []
    for text, batch_vector in zip(texts, batched, strict=True):
        assert batch_vector is not None
        encoded = tokenizer.encode(text)
        assert not encoded.get('truncated') and not encoded.get('unknown_tokens')
        ids = np.array([encoded['input_ids']], dtype=np.int64)
        mask = np.array([encoded['attention_mask']], dtype=np.int64)
        feed = {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': np.zeros_like(ids)}
        raw = session.run(None, {item.name: feed[item.name] for item in session.get_inputs()})[0]
        # Independent model-card mean pooling plus normalization.
        expanded_mask = mask[:, :, None]
        expected = (raw * expanded_mask).sum(axis=1) / expanded_mask.sum(axis=1)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        individual = _embed_text(text, session, tokenizer, OrderedDict())
        assert individual is not None
        actual = np.asarray(individual) / np.linalg.norm(individual)
        batch_normalized = np.asarray(batch_vector) / np.linalg.norm(batch_vector)
        errors.append(float(np.max(np.abs(actual - expected[0]))))
        batch_errors.append(float(np.max(np.abs(actual - batch_normalized))))
        cls = raw[0, 0] / np.linalg.norm(raw[0, 0])
        cls_differences.append(float(np.max(np.abs(actual - cls))))
    assert max(errors) < 1e-6
    assert max(batch_errors) < 1e-5
    assert max(cls_differences) > 1e-3  # This test distinguishes the former CLS path.
    long = 'The historical archive records each delivery with its timestamp and exact source identifier. ' * 5
    messages = [{'role': 'assistant', 'content': long}, {'role': 'assistant', 'content': long},
                {'role': 'user', 'content': 'Keep the historical evidence available.'}]
    result = dedup.dedup(messages)
    assert result.dedup_count == 1 and result.tokens_saved > 0
    assert result.messages[0] == messages[0] and result.messages[-1] == messages[-1]
    assert _cosine_similarity(batched[0], batched[0]) > 0.999999
    background = 'The historical archive records each deployment with its timestamp and source identifier. ' * 3
    contrasts = []
    for name, left, right in (
        ('negation', 'The deployment is allowed.', 'The deployment is not allowed.'),
        ('identifier', 'The ticket is REV_7331.', 'The ticket is REV_7332.'),
    ):
        pair = [background + left, background + right]
        vectors = _embed_batch(pair, session, tokenizer, OrderedDict())
        assert all(vector is not None for vector in vectors)
        similarity = _cosine_similarity(*vectors)
        assert similarity > dedup._threshold
        context = [{'role': 'assistant', 'content': text} for text in pair]
        guarded = dedup.dedup(context)
        assert guarded.messages == context and guarded.dedup_count == 0
        contrasts.append({'case': name, 'cosine_similarity': similarity,
                          'dedup_count': guarded.dedup_count, 'source_preserved': True})
    module = Path(__file__).resolve().parents[1] / 'legroom/compressors/semantic_dedup.py'
    print(json.dumps({
        'evidence': 'actual local ONNX inference and independent pooling reference; no downstream answer-quality claim',
        'model_repository': 'Xenova/all-MiniLM-L6-v2', 'model_revision': args.model_revision,
        'model': fingerprint(args.model_path), 'tokenizer': fingerprint(args.tokenizer_path),
        'source': fingerprint(module), 'script': fingerprint(Path(__file__)),
        'python': platform.python_version(),
        'dependency_versions': {name: version(name) for name in ('numpy', 'onnxruntime', 'tokenizers')},
        'providers': session.get_providers(),
        'reference_text_sha256': hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
        'input_names': [item.name for item in session.get_inputs()],
        'embedding_dimensions': len(batched[0]), 'reference_cases': len(texts),
        'maximum_reference_error': max(errors), 'maximum_single_batch_error': max(batch_errors),
        'maximum_cls_difference': max(cls_differences),
        'dedup_count': result.dedup_count, 'tokens_saved': result.tokens_saved,
        'contrastive_cases': contrasts,
    }, indent=2))


if __name__ == '__main__':
    main()
