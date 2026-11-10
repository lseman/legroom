"""Measure fallback serialization lifetime during local JSON record packing."""

import hashlib
import json
import statistics
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legroom.analysis.tokenizer import count_tokens
from legroom.compressors.smart_crusher import (
    SmartCrusher,
    _exact_json_float,
    _exact_json_object,
    _reject_json_constant,
    expand_records,
)


def preceding(crusher, content, model='gpt-4o'):
    """Prior allocation order on these valid, already compact JSON cases."""
    data = json.loads(content, object_pairs_hook=_exact_json_object,
                      parse_float=_exact_json_float, parse_constant=_reject_json_constant)
    before = count_tokens(content, model)
    baseline = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    baseline.encode('utf-8')
    baseline_tokens = count_tokens(baseline, model)
    crushed = crusher._crush_array(data, {}, set(), model)
    compressed = json.dumps(crushed, ensure_ascii=False, separators=(',', ':'))
    after = count_tokens(compressed, model)
    if after >= baseline_tokens:
        compressed, after = baseline, baseline_tokens
    if after > before:
        compressed = content
    return compressed


def current(crusher, content):
    return crusher.compress(content).compressed


def main():
    count, repeat = 1000, 3
    text = 'historical observation evidence ' * 150
    cases = {
        'constant_values': [{'id': i, 'content': text} for i in range(count)],
        'varying_values': [{'id': i, 'content': text + str(i)} for i in range(count)],
    }
    results = []
    for name, records in cases.items():
        source = json.dumps(records, separators=(',', ':'))
        crusher = SmartCrusher()
        expected = preceding(crusher, source)
        assert current(crusher, source) == expected
        assert json.loads(expand_records(expected)) == records
        peaks = {'preceding': [], 'deferred': []}
        for label, function in (('preceding', preceding), ('deferred', current)):
            for _ in range(repeat):
                tracemalloc.start()
                actual = function(crusher, source)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                assert actual == expected
                peaks[label].append(peak)
        results.append({'case': name, 'records': count, 'source_characters': len(source),
                        'output_sha256': hashlib.sha256(expected.encode()).hexdigest(),
                        'output_tokens': count_tokens(expected), 'temporary_peak_bytes': peaks,
                        'median_peak_bytes': {label: statistics.median(values) for label, values in peaks.items()}})
    module = Path(__file__).resolve().parents[1] / 'legroom/compressors/smart_crusher.py'
    print(json.dumps({'evidence': 'local warm-token-cache packing allocation; input creation excluded; no throughput or model inference claim',
                      'repeat': repeat, 'source_sha256': hashlib.sha256(module.read_bytes()).hexdigest(),
                      'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      'cases': results}, indent=2))


if __name__ == '__main__':
    main()
