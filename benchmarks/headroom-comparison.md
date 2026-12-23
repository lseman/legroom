# Legroom and Headroom on the Legroom trace suite

Each compressor ran nine times per fixture in the same process. The runner measured output with the same tokenizer and checked expected facts and structural invariants. Both strategies used `protect_recent=2`. Legroom used its suite configuration with CCR disabled. Headroom used its offline Python API with other settings at their defaults.

These are heuristic checks on Legroom’s own fixtures. The run did not assess downstream model answers. Latency includes Python memory tracing and depends on the machine and cache state. Mean reduction weights each fixture equally.

Run with Python 3.13.18, Legroom 0.5.10, headroom-ai 0.46.0, tiktoken 0.14.0, and model `gpt-4o`.

| Strategy | Mean reduction | Checks passed | Mean invariants | Median fixture p50 |
|---|---:|---:|---:|---:|
| Legroom before | 33.1% | 19/19 | 100.0% | 5.04 ms |
| Legroom after | 33.1% | 19/19 | 100.0% | 2.59 ms |
| Headroom | 5.0% | 15/19 | 100.0% | 1.37 ms |

## What changed

The original pipeline started 170 thread pools and counted complete conversations
2,280 times in ten passes over the 19 fixtures. The optimized pipeline ran these
small batches inline and counted conversations 350 times. It carries the accepted
token count forward and skips work when no input can match a transform.
All 171 Legroom output hashes matched the previous run. Both runs used the same
interpreter and packages. Headroom measured 1.43 ms in the earlier run and
1.37 ms in the later run.

A separate timing check excluded memory tracing and grading. It ran one warm-up
pass followed by 30 passes, timing each strategy call with `perf_counter_ns`
after copying the input. The table shows the median of the 19 fixture medians
and the median sum of call times per pass. These timings are local measurements.

| Strategy | Median fixture p50 | All 19 traces |
|---|---:|---:|
| Legroom before | 1.225 ms | 26.07 ms |
| Legroom after | 0.579 ms | 11.22 ms |
| Headroom | 0.351 ms | 8.23 ms |

## Per-fixture results with memory tracing

| Trace | Strategy | Input tokens | Output tokens | Checks | p50 ms | p95 ms |
|---|---|---:|---:|---|---:|---:|
| coding_agent_reads | legroom | 814 | 814 | pass | 2.55 | 3.67 |
| coding_agent_reads | headroom | 814 | 814 | pass | 1.60 | 181.50 |
| grep_results | legroom | 491 | 491 | pass | 0.73 | 1.13 |
| grep_results | headroom | 491 | 410 | pass | 1.14 | 1.50 |
| json_tool_results | legroom | 993 | 865 | pass | 2.59 | 3.85 |
| json_tool_results | headroom | 993 | 993 | pass | 1.36 | 49.67 |
| log_dump | legroom | 1159 | 655 | pass | 2.47 | 4.18 |
| log_dump | headroom | 1159 | 1159 | pass | 0.72 | 1.08 |
| delayed_constraint | legroom | 273 | 258 | pass | 1.27 | 2.00 |
| delayed_constraint | headroom | 273 | 273 | pass | 1.12 | 1.15 |
| negative_finding | legroom | 227 | 227 | pass | 0.81 | 1.09 |
| negative_finding | headroom | 227 | 227 | pass | 0.94 | 0.98 |
| plain_text_query | legroom | 2201 | 1161 | pass | 6.40 | 9.95 |
| plain_text_query | headroom | 2201 | 2201 | pass | 4.07 | 46.85 |
| log_query_association | legroom | 1508 | 264 | pass | 3.07 | 3.89 |
| log_query_association | headroom | 1508 | 1508 | pass | 1.30 | 14.25 |
| search_evidence | legroom | 872 | 591 | pass | 1.78 | 3.64 |
| search_evidence | headroom | 872 | 584 | fail | 1.37 | 9.05 |
| nested_json_evidence | legroom | 2549 | 1139 | pass | 3.90 | 6.61 |
| nested_json_evidence | headroom | 2549 | 2258 | fail | 1.60 | 56.06 |
| python_source_evidence | legroom | 276 | 261 | pass | 2.60 | 3.70 |
| python_source_evidence | headroom | 276 | 276 | pass | 0.82 | 0.93 |
| markdown_constraints | legroom | 810 | 265 | pass | 1.30 | 3.19 |
| markdown_constraints | headroom | 810 | 810 | pass | 2.64 | 8.33 |
| csv_cell_evidence | legroom | 1983 | 720 | pass | 2.06 | 3.96 |
| csv_cell_evidence | headroom | 1983 | 1983 | pass | 3.35 | 13.93 |
| bulk_policy_patch | legroom | 4102 | 2260 | pass | 1.79 | 5.44 |
| bulk_policy_patch | headroom | 4102 | 3617 | fail | 1.97 | 19.45 |
| native_text_blocks | legroom | 1698 | 1006 | pass | 5.12 | 5.71 |
| native_text_blocks | headroom | 1698 | 1698 | pass | 1.10 | 2.18 |
| read_lifecycle_evidence | legroom | 2936 | 2743 | pass | 3.62 | 5.44 |
| read_lifecycle_evidence | headroom | 2936 | 2936 | pass | 0.81 | 0.82 |
| cache_literal_evidence | legroom | 680 | 440 | pass | 2.64 | 4.00 |
| cache_literal_evidence | headroom | 680 | 680 | pass | 2.78 | 8.06 |
| unicode_record_evidence | legroom | 1240 | 740 | pass | 3.82 | 5.21 |
| unicode_record_evidence | headroom | 1240 | 954 | fail | 1.40 | 7.60 |
| native_query_evidence | legroom | 1314 | 709 | pass | 3.50 | 4.70 |
| native_query_evidence | headroom | 1314 | 1314 | pass | 4.02 | 9.61 |

## Reproduce

```bash
uv run --python 3.13 --no-project --with . --with headroom-ai==0.46.0 python benchmarks/run_benchmark.py --headroom --repeat 9 --json
```

Corpus SHA-256 `f740b1b12ebfc6b168970b719c86498db37d5e0db6c9ccadfa04bdf8a337f2a0`

Previous source SHA-256 `8cc452f22ac30909e0e819c3e4de826bc8642077e83a753a21313852a66b48f3`

Optimized source SHA-256 `7ad9f5f9ae1963ba7cf4fbfe5e740b50b53a5560730bbf6b75710573d32c5cd3`
