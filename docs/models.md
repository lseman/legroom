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
