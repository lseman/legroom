# Cost-aware context planning and agent evaluation

These features are opt-in. Existing `compress()` behavior is unchanged.

## Plan the next request

```python
from legroom import compress_planned
from legroom.integration.provider_cache import CachePricing

result = compress_planned(
    messages,
    pricing=CachePricing(uncached_input=2.0, cache_read=0.2),
    target_budget=16_000,
)
print(result.metadata["planner"])
```

Prices above are illustrative, per million tokens in your selected currency.
Supply current deployment prices. The planner compares the original with one
normal Legroom candidate. It does not silently increase lossiness or enable ML.
Among candidates fitting the explicit budget, it selects the lowest estimated
next-request input cost. Ties retain the original. If neither fits, it selects
the smaller candidate and reports an unmet budget.

To account for a warm provider cache, pass `warm_prefix` (an exact leading list
of messages) and `cached_prefix_tokens` (the number expected to remain cached).
Only a candidate preserving the entire supplied prefix receives that credit.
Use the previously **sent** prefix, not its pre-compression version. Model, tool
schemas, provider request settings, cache scope, and cache residency must still
match. Observing a hit on a previous request does not guarantee another hit.
Partial prefix reuse after a change is conservatively estimated as zero.

Counts use Legroom's local estimator, not provider billing. Tool definitions
outside messages and multimodal provider accounting are not modeled. Fresh
cache-write charges, output cost, future retrieval, retries, task quality, and
latency are not predicted. This first policy handles cached reads versus
uncached input; it is not a complete provider pricing simulator.

`compression_cost` records caller-supplied candidate-generation charges. They
are incurred for both decisions because the candidate is generated before
selection. Supply a `CompressionStore` when using retrieval-backed compression:
candidate writes are staged, and only the selected references are published.
Storage admission failure rolls back to the original with a warning.

## Execute paired agent tasks

```bash
python benchmarks/run_agent_benchmark.py \
  --suite path/to/agent-suite.json \
  --runner-command 'python path/to/agent_runner.py' \
  --input-price 2.0 --cached-input-price 0.2 \
  --repeat 3 > agent-results.json
```

The suite uses the existing version-1/2 evaluation manifest and fixture formats.
Every fixture must have nonempty `task` metadata. The harness runs both original
and planned contexts, alternating their order across pairs. It does not execute
commands declared by a fixture: only the explicitly selected runner is started.
The CLI assumes a cold cache; Python callers can supply observed warmth through
their `prepare` callback to `evaluate_agent_tasks()`.

The standalone runner reads one existing `TaskReplayRequest` JSON object from
stdin. It must:

1. Provision an independent workspace/session for this invocation.
2. Give its agent `compressed_messages` as the starting context, then run the
   full model/tool loop through completion or failure.
3. Validate the outcome with task-specific executable checks.
4. Return one JSON result on stdout. Keep diagnostics on stderr.

Both `original_messages` and `compressed_messages` contain **only this side's
context**. The original evidence is not supplied to candidate runs. The `task`
object includes `agent_evaluation.strategy` and `agent_evaluation.iteration` for
isolation and accounting. Golden answers and validation metadata must stay in
the runner's evaluator and must not enter the agent prompt.

An example response is:

```json
{
  "score": 1.0,
  "passed": true,
  "details": {
    "total_cost": 0.013,
    "input_tokens": 12000,
    "cached_tokens": 8000,
    "output_tokens": 900,
    "tool_calls": 6,
    "retrieval_calls": 1,
    "retries": 0
  }
}
```

`total_cost` must include all trajectory charges: model input/output, cache
writes/reads, tools, retrieval, and retries, in one consistent currency. All
metrics are optional; missing values remain unknown. `--preparation-cost` adds
caller-supplied preparation charges to the candidate; do not double count them
in runner cost. Measured candidate wall time includes local preparation.

For failures, report `passed: false` and optionally `failure_category` in details:
`lost_evidence`, `stale_evidence`, `broken_association`,
`unavailable_retrieval`, or `task_failure`. The harness additionally records
`runner_error` and `preparation_error`. Attribution is the runner's observation,
not an automatic causal diagnosis. Protocol failures, timeouts, and preparation
errors remain in trial denominators; baseline failure does not skip candidates.

Reports contain per-trial outcomes and metrics, paired regressions/recoveries,
success fractions with Wilson intervals, and total cost per successful task.
The latter includes the cost of failed attempts and is unknown if any trial's
cost is missing. Paired cost differences report their coverage separately.
Repeated fixtures are correlated: the intervals do not establish generalization
to unseen tasks. Use held-out tasks, enough repetitions, matched model settings,
and independently controlled cache conditions for comparative claims.

Do not use `replay_model_answers.py` as this runner: it implements a paired
answer experiment, rather than executing a single agent trajectory. The CLI
disables CCR and read lifecycle replacements because an external process cannot
access its in-memory store. Python integrations may supply shared retrieval.

The tests execute a small coding task in fresh temporary workspaces and cover
the runner protocol. They do not establish live-model task quality or SOTA.
