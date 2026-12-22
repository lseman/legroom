# Cleanup and breaking changes

The runtime now uses the lossless JSON record path exclusively. Existing
lossless compression, exact-value safeguards, query retention, provider content
protection, and retrieval-store limits remain in place.

Removed interfaces are rejected rather than silently accepted:

| Removed interface | Current usage |
| --- | --- |
| `CliCompressResult`, `TransformResult` | `CompressResult` |
| `create_default_pipeline()` | `TransformPipeline()` or `compress()` |
| `CompressConfig.adaptive_sizing`, `size_bias` | Remove these settings; record matrices retain complete values |
| `ContentRouter(max_items=...)` and sizing arguments | `ContentRouter()` with the remaining explicit controls |
| SmartCrusher lossy, sampling, entropy, nested compression, and key-shortening controls | `SmartCrusherConfig(protect_recent=..., min_group_size=..., query_relevance_threshold=...)` |
| `compute_optimal_k`, `count_unique_simhash`, `adaptive_sizer` | Removed with the lossy JSON engine |
| CSV approximate matching, sampling, and value-length arguments | `CSVCompressor(min_rows_for_dedup=...)` |
| Git diff context-removal and hunk-merging arguments | `GitDiffCompressor()` |
| HTML deduplication arguments | `HTMLCompressor()` |
| YAML sorting, truncation, and deduplication arguments | `YAMLCompressor()` |
| `protected_indices` on standalone whitespace/number normalizers | Remove the ignored argument; keep message protection at the pipeline level |
| Implicit CLI compression and mode guessing | Use `legroom compress`, `legroom expand`, or `legroom proxy` |

`expand_records()` accepts version-2 record matrices. Version-1 tagged matrices
raise `ValueError`; regenerate them from their original source. Untagged source
content still passes through unchanged. CSV and Git diff version-1 codecs are
their current formats and remain supported.

Calibration persistence accepts schema version 2. Older or unversioned state is
discarded and calibration starts with no observations. Current state still
round-trips observed quality and distinguishes unmeasured quality from zero.

Internal phases now expose one transform, with central shape, budget, protected
message, and tool-result validation. The unused analyze/propose/validate/apply
extension lifecycle was removed. Custom phases should provide a `CallablePhase`
transform returning messages or `PhaseProposal`; transforms receive an isolated
copy and rejected or failed results roll back to the original messages.
