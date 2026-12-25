# Semantic selection on repetitive prose

The three [development fixtures](prose-answer-suite-v1.json) use distinct
paraphrases of a routine review interleaved with release, backup or handoff
details. They share a template. Each has a targeted question and separate
checks for other evidence that a later question might need.

| Fixture | Original tokens | Default | Semantic | Correct answers per strategy |
| --- | ---: | ---: | ---: | ---: |
| Release | 207 | 133 | 122 | 3/3 |
| Backup | 210 | 124 | 125 | 3/3 |
| Handoff | 223 | 129 | 122 | 3/3 |

Across the three fixtures, mean estimated savings rose from 39.6% to 42.3%.
The [recorded replay](prose-replay-summary.json) includes three trials per
strategy and fixture. All 18 original answers were correct and all question-only
controls failed to supply the exact answer. Both strategies passed all declared
checks. The sample is too narrow to establish general answer accuracy. High
embedding similarity can miss changes in meaning.

On the release fixture, warm median compression latency was 0.25 ms for
TF-IDF and 17.93 ms for semantic selection on one local CPU run. This measured
seven groups of four Python `compress` calls after warm-up with tokenizers
0.23.1, without allocation tracing. It excludes model startup and downstream
generation. For short interactive requests the extra cost may outweigh savings.

## Reproduce

Install the ML extra and place the files from
[Xenova/all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9)
in the paths below. The [validation record](local-semantic-validation.json)
contains both SHA-256 digests.

| Source | Destination |
| --- | --- |
| `onnx/model.onnx` | `models/minilm-l6-v2/model.onnx` |
| `tokenizer.json` | `models/minilm-l6-v2/tokenizer.json` |

Use the [same local Qwen server and controls](adaptive-replay.md#reproduction)
as the numbered-record experiment. From the repository root run

```bash
python benchmarks/run_benchmark.py --repeat 3 --json \
  --strategies legroom,legroom_semantic_prose \
  --suite benchmarks/prose-answer-suite-v1.json \
  --task-runner-command "python benchmarks/replay_model_answers.py --api-base http://127.0.0.1:18947/v1 --model qwen36-local --api-key-env LEGROOM_LOCAL_NONE --token-limit-field max_tokens --timeout 100 --require-evidence-control" \
  > prose-replay.json
```

Check that the semantic release output is 122 estimated tokens. Without
the model or optional dependencies this selector can leave all 207 tokens in
place and still pass the answer check. Counts use the GPT-4o estimator.
