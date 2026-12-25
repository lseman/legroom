# Adaptive sentence selection

This comparison covers targeted lookups in repetitive histories. The eight
answer tasks are public development fixtures and overlap with the larger trace
suite. Repeating them measures run variability on the same questions.

## Offline traces

On the 19 traces in `suite-v1.json`, mean estimated savings rose from 33.1%
with default Legroom to 39.4% with adaptive selection. Both passed all declared
checks and invariants in three trials per trace. The gains came from
`plain_text_query`, `native_text_blocks` and `native_query_evidence`.

## Local answer replay

The runner asks for exact JSON answers using the original conversation and
then a question-only control. A correct baseline and a usable incorrect control
qualify the compressed conversation for grading. The grader compares the answer
with the fixture's expected fields. The model receives no golden answers.

The [recorded results](adaptive-replay-summary.json) cover three trials on each
of eight fixtures for each strategy. All 48 original answers were correct and
all 48 question-only controls failed to recover the exact answer.

| Strategy | Mean savings | Estimated tokens across eight inputs | Correct compressed answers |
| --- | ---: | ---: | ---: |
| Default | 39.4% | 4,925 | 24/24 |
| Adaptive | 55.0% | 3,005 | 24/24 |

Only three inputs changed token counts. The archive lookup fell from 1,161
to 216, the cross-block constraint from 576 to 126 and the Chinese lookup
from 709 to 184. The remaining five inputs had identical token counts.
One model and eight known questions cannot establish accuracy on unseen
tasks, especially follow-up questions about records omitted on an earlier turn.

Token savings use the default GPT-4o estimator and average the per-fixture
fractions. Native Qwen token counts, serving speed and billing were not measured.

## Reproduction

I used llama.cpp build 13657 (`fb681a34c`) with the local Unsloth
`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` model from the
`Qwen3.6-35B-A3B-MTP-GGUF` repository at revision
`5bc3e238d916f48a861bac2f8a1990a0e9b7e98d`. Start the server in a separate
terminal. Set `MODEL` to the path to the GGUF file.

```bash
llama-server -m "$MODEL" -a qwen36-local --host 127.0.0.1 --port 18947 \
  -c 16384 -np 1 -ncmoe 22 -t 8 --reasoning off
```

From the repository root, with the project environment active, run the
following commands. The server uses its default sampling settings.

```bash
python benchmarks/run_benchmark.py --repeat 3 --strategies legroom,legroom_adaptive
python benchmarks/run_benchmark.py --repeat 3 --strategies legroom,legroom_adaptive \
  --suite benchmarks/model-answer-suite-v1.json --json \
  --task-runner-command "python benchmarks/replay_model_answers.py --api-base http://127.0.0.1:18947/v1 --model qwen36-local --api-key-env LEGROOM_LOCAL_NONE --token-limit-field max_tokens --timeout 100 --require-evidence-control" \
  > replay.json
```
