# Optional ML models

Legroom supports the [Kompress-v2-base](https://huggingface.co/chopratejas/kompress-v2-base) model for ML-based token-level retention. Download the model files:

```bash
mkdir -p models/kompress-v2-base/{onnx,adapter}
wget -O models/kompress-v2-base/onnx/kompress-fp32.onnx \
    "https://huggingface.co/chopratejas/kompress-v2-base/resolve/main/onnx/kompress-fp32.onnx"
wget -O models/kompress-v2-base/tokenizer.json \
    "https://huggingface.co/chopratejas/kompress-v2-base/resolve/main/tokenizer.json"
```

Then use in code (paths default to the above if omitted):

```python
from legroom import MLTextCompressor

compressor = MLTextCompressor(
    model_path="models/kompress-v2-base/onnx/kompress-fp32.onnx",
    tokenizer_path="models/kompress-v2-base/tokenizer.json",
)
```

| Model file | Size | Description |
|------------|------|-------------|
| `onnx/kompress-fp32.onnx` | 572 MB | Kompress-v2-base ONNX model (FP32) |
| `tokenizer.json` | 3.5 MB | HuggingFace tokenizer vocab |

### Enabling it in the pipeline (opt-in)

`compress()` never uses the ML compressor unless you ask for it — it's lossy
(drops low-score tokens from plain text) and needs the optional deps and
model files above, so it stays off by default:

```python
from legroom import compress, CompressConfig

config = CompressConfig(
    ml_compress_enabled=True,
    # optional overrides — otherwise uses the paths under models/kompress-v2-base/
    ml_model_path="models/kompress-v2-base/onnx/kompress-fp32.onnx",
    ml_tokenizer_path="models/kompress-v2-base/tokenizer.json",
    retention_threshold=0.5,       # higher = drop more tokens
    min_compression_ratio=0.1,     # floor on how much must be dropped to accept
)
result = compress(messages, model="gpt-4o", config=config)
```

ML scoring validates integer, in-bounds source offsets with nondecreasing starts
and ends; overlapping/repeated Unicode subword offsets remain valid. Malformed
offsets preserve the original text through fallback. The pass protects numeric
values, identifiers, paths, and negation words (including English negative
contractions with straight or curly apostrophes), and removes only whole-word spans
that save tokens after marker overhead. Deleted spans are marked at their source
positions with `[100 chars omitted]` (using the actual character count), without
claiming what kind of content was removed. `min_compression_ratio` gates the measured
final savings. Long inputs use overlapping windows (8,192 model tokens by default)
with maximum retention confidence across overlaps; special tokens are identified
by the tokenizer mask. A bounded process cache reuses one loaded model/tokenizer
pair across requests and invalidates it when either artifact changes. Direct
`MLTextCompressor` construction validates settings before loading: thresholds must
be finite numbers, run and window sizes must be integers, and booleans are rejected.
Invalid settings raise `ValueError`; unavailable model resources use the fallback.
These safeguards do not guarantee semantic equivalence.

If `legroom[ml]` isn't installed or the model files aren't present, this
degrades gracefully: a warning is logged once at startup (or compression
silently falls back per-message) and sentence-ranking text compression is
used instead — it never raises or blocks the rest of the pipeline.

Compare the optional ONNX pass against standard Legroom on the trace suite:

```bash
python benchmarks/run_ml_benchmark.py --json --repeat 3 --suite benchmarks/ml-evidence-suite-v1.json
```

This explicit experiment requires working local model/tokenizer files and ML
extras; it fails instead of emitting a fallback-only comparison when inference
is unavailable. Use `--model-path` and `--tokenizer-path` for other artifacts.
`--retention-threshold` controls deletion aggressiveness (default 0.5), and
`--min-compression-ratio` controls the final savings gate (default 0.15, matching
`CompressConfig`). Both values are validated before artifact loading and recorded
in strategy provenance. The [threshold comparison](../benchmarks/local-ml-thresholds.json)
found a small gain at 0.9 on this corpus; it does not establish answer-quality
preservation or recommend changing the default.
It records artifact hashes, verifies them again after the run, and reports ML
pass outcomes, no-op reasons, and scored windows. Direct ML result metadata also
counts scored tokens, below-threshold tokens, protected below-threshold tokens,
and removal spans. `ContentRouter` results retain these diagnostics under
`metadata["ml_pass"]`, including attempted strategy, token counts, and whether the
ML candidate was selected, even when the sentence-compressed result wins or ML
falls back. Cache hits retain the recorded attempt without rerunning inference.
No-op reasons distinguish a lack of token-saving spans,
marker overhead, and failure to meet the minimum-savings gate. A probe warms model resources before timing.
The main suite now contains 17 traces, including backend literal-value checks;
`ml-evidence-suite-v1.json` preserves the earlier 16-trace ML comparison scope.
The frozen 16-trace run scored 99 windows but produced no additional token
savings; see [the recorded comparison](../benchmarks/local-ml-results.json).
These are offline retention checks, not downstream model-answer measurements.

To verify local model inference as well as the lightweight unit contracts:

```bash
LEGROOM_TEST_ML_MODEL=1 python -m pytest tests/test_ml_compressor.py -q
```

This opt-in check uses the downloaded ONNX/tokenizer files above, forces multiple
small windows, checks tail evidence, and performs no model download.

## Semantic deduplication

Optional semantic deduplication keeps a bounded embedding cache per model
instance. Tokenizer-truncated messages remain unchanged: an embedding of a
prefix cannot justify deleting the whole message. This applies to the simple
tokenizer's 256-token limit and tokenizer JSON configurations that report
truncation overflow. Fully covered messages can still be compared. Semantic
similarity is a lossy heuristic and does not establish factual equivalence.
Both tokenizer paths preserve messages containing unknown words instead of
comparing embeddings that erase those differences. Tokenizer JSON models use
their configured unknown token or Unigram unknown ID. Missing,
empty, or malformed vocabulary files disable semantic deduplication with a
warning; partially loaded vocabularies are not used.
Within a request, identical semantic-dedup inputs share one embedding and
inference batches contain at most 32 distinct texts. Results retain their input
order even when the request exceeds the 512-entry embedding cache. Models that
reject batched inference retain the individual-inference fallback.
Concurrent first use of semantic deduplication shares one initialization.
Requests wait for a complete model/tokenizer pair or a recorded loading failure;
availability remains false while initialization is in progress.
The exported `SemanticDedup` class applies the shared message risk policy even
outside the main pipeline. System/developer messages, prior user constraints,
the latest user message, assistant tool-call envelopes, and opaque provider
items remain unchanged and are excluded from embedding inference.

Standalone semantic deduplication validates controls before loading resources:
`threshold` must be finite and within `[0, 1]`; `min_bytes` and `protect_recent`
must be non-negative integers. Booleans and fractional counts are rejected.
Semantic inference validates the full batch/token/hidden-state shape before
caching embeddings. Non-finite unmasked token vectors preserve their source messages while
valid rows in the same batch remain usable. Similarity comparisons require
matching dimensions and finite vectors.
Semantic pointers are emitted only when they save estimated tokens over their
source content. A final whole-context check returns the original messages if
the combined replacements do not reduce tokens. Omission counts report Unicode
characters rather than UTF-8 bytes.
Semantic comparisons use an exact word-posting index for the existing Jaccard
filter, preserving candidate order and tie breaking. This avoids scanning
unrelated earlier messages; it does not alter the similarity threshold or make
semantic deletion lossless. A reproducible local filtering benchmark is available
at `python benchmarks/benchmark_semantic_candidates.py`.
ONNX semantic inference matches the loaded model's declared input names. It
supplies zero token-type IDs for single-sequence models that request them and
omits undeclared tensors. Unknown required inputs leave source messages intact
rather than inventing model-specific values.
Semantic embeddings use attention-mask mean pooling as specified by the
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
with cosine normalization during comparison. Padding is excluded from the mean;
a valid first token cannot hide a non-finite active token elsewhere. The
[local inference validation](../benchmarks/local-semantic-validation.json) records
actual ONNX inference, independent reference agreement, and resource hashes.
Reproduce with pinned Xenova model/tokenizer files using
`python benchmarks/validate_semantic_model.py --model-path MODEL.onnx --tokenizer-path tokenizer.json --model-revision 751bff37182d3f1213fa05d7196b954e230abad9`.
This checks embedding implementation, not downstream answer quality.
Semantic similarity cannot override changed digit-bearing evidence or negation
signals. Their ordered occurrences must match before a pair can be replaced;
this includes identifiers, signed/decimal spellings, and negation contractions.
The pinned local-model validation preserves an allowed/not-allowed pair with
cosine 0.976 and a differing-ticket pair with cosine 0.990, both of which the
former similarity-only rule deleted. These conservative vetoes cover specific
failure modes; other factual or relational differences can still be lost by
this optional semantic heuristic.
Semantic model resources are loaded only when at least two unprotected,
non-recent messages meet the size threshold. The full 17-trace local ONNX
comparison in `benchmarks/local-semantic-results.json` records no additional
savings over normal Legroom, with all declared checks and invariants retained.
Moving eligibility before resource loading reduced observed model loads from
51 to 6 across three repetitions, with identical output token and quality
outcomes (`benchmarks/semantic-eligibility-comparison.json`). This does not
support enabling the optional pass by default. Reproduce with
`python benchmarks/run_semantic_benchmark.py --suite benchmarks/semantic-evidence-suite-v1.json --model-path MODEL.onnx --tokenizer-path tokenizer.json --repeat 3`.
The harness fingerprints resources, verifies inference before trials, observes
actual inference calls, and refuses missing artifacts instead of reporting a
fallback-only experiment as semantic-model evidence.
