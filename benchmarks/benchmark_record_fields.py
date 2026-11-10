"""Compare JSON record varying-field detection locally, without inference."""

import hashlib
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legroom.compressors.smart_crusher import SmartCrusher


def serialized(rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    varying = []
    for key in keys:
        values = set()
        for row in rows:
            if key in row:
                values.add(json.dumps(row[key], sort_keys=True, separators=(',', ':')))
                if len(values) > 1:
                    varying.append(key)
                    break
    return varying


def main():
    count, repeat = 2000, 3
    # Decode each occurrence separately to model independent parsed strings.
    text = ('source observation evidence ' * 100).encode()
    cases = {
        'nested_constants': [{'id': i, 'constant': {f'key{j}': text.decode() for j in range(10)}}
                             for i in range(count)],
        'scalar_constants': [{'id': i, 'constant': text.decode(), 'enabled': True} for i in range(count)],
        'varying_fields': [{'id': i, 'value': i * 0.5, 'label': f'record_{i}'} for i in range(count)],
    }
    results = []
    for name, rows in cases.items():
        times = {'serialized': [], 'typed': []}
        peaks = {}
        expected = serialized(rows)
        for label, function in (('serialized', serialized), ('typed', SmartCrusher()._find_varying_fields)):
            for _ in range(repeat):
                start = time.perf_counter()
                actual = function(rows)
                times[label].append(time.perf_counter() - start)
                assert actual == expected
            tracemalloc.start()
            assert function(rows) == expected
            _, peaks[label] = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        results.append({'case': name, 'records': count, 'varying_fields': expected,
                        'seconds': times, 'median_seconds': {key: statistics.median(value) for key, value in times.items()},
                        'temporary_peak_bytes': peaks})
    module = Path(__file__).resolve().parents[1] / 'legroom/compressors/smart_crusher.py'
    print(json.dumps({'evidence': 'local field-detection microbenchmark; input creation excluded; no model inference or whole-pipeline throughput claim',
                      'repeat': repeat, 'source_sha256': hashlib.sha256(module.read_bytes()).hexdigest(),
                      'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      'cases': results}, indent=2))


if __name__ == '__main__':
    main()
