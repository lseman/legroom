# Benchmarks and evaluation

## Evaluation

Legroom ships a versioned evaluation suite built from realistic agent traces:
tool-call JSON, log dumps, repeated file reads, and search output. It compares
Legroom with identity, recent-window, and head/tail truncation baselines and
reports:

- token reduction and the aggregate quality–token Pareto frontier;
- expected-fact task success and structural preservation invariants;
- p50/p95 latency and peak traced memory;
- per-fixture, per-strategy results in Markdown or machine-readable JSON.

Quality scores carry explicit evidence provenance: `heuristic`, `model_graded`,
or `task_verified`. The bundled suite uses deterministic retention and exact-value
checks, so it is deliberately labelled `heuristic`; callers can supply an executable
`TaskEvaluator` to record downstream task-verified evidence. Unknown live quality is
never reported as a perfect score.

Run it yourself with `python benchmarks/run_benchmark.py`, or produce a stable
artifact with `python benchmarks/run_benchmark.py --json`. The suite manifest
is [`benchmarks/suite-v1.json`](../benchmarks/suite-v1.json); results are measured
on the current checkout rather than copied from a separate installation.

## Benchmarks

```bash
python benchmarks/run_benchmark.py           # table output
python benchmarks/run_benchmark.py --json     # machine-readable
python benchmarks/run_benchmark.py --model claude-3-5-sonnet
```

Fixtures live in [`benchmarks/fixtures/`](../benchmarks/fixtures/) as plain `{"description", "messages"}` JSON — drop in your own traces to benchmark against your actual workload. Each run reports tokens before/after, compression ratio, latency, memory, invariants, and task-success scores per trace. The Python harness also accepts a typed callable evaluator, so repository tests, model graders, or complete agent tasks can produce executable pass/fail and score evidence instead of relying only on retained terms.

Standard reports and matched-budget reports share source/corpus SHA-256
fingerprints, Python/package/dependency versions, source-file counts, and repeat
counts. Standard reports identify selected strategy implementations and record
declared `CompressConfig` settings for Legroom strategies. API-key fields,
endpoint userinfo, and authentication query values are redacted. These settings
are collected outside the timed compression window.

`--repeat` repeats both compression and task grading, so external graders run
once per trial. Grading is outside the compression timing and memory window.
Reports retain per-trial scores, evidence, output SHA-256 hashes, and the number
of distinct outputs. Aggregate task scores are means; a task passes only when
all trials pass. Token counts use the largest output, invariants use the lowest
score, and evidence uses the weakest trial. Budget adherence therefore requires
every observed output to fit. The legacy `task_details` field describes the last
trial; `trials` contains every trial's details.
The strategy frontier compares token savings, mean task score, mean invariants,
and the fraction of fixtures passing every trial, plus budget adherence when
available. A strategy dominates another only when it is at least as good on
all these dimensions and strictly better on one. A frontier position alone does
not certify task quality; inspect the pass and evidence columns.

Evaluator and external callable identities are recorded, but their private state,
remote model revisions, and model weights are not fingerprinted. A custom task
with non-JSON metadata still runs; the report marks its corpus fingerprint
unavailable with an error type instead of hashing an unstable object representation.
These records identify available local inputs and code rather than guaranteeing
complete environment or downstream-model reproducibility.

Fixture IDs must be unique nonempty strings. A manifest entry defaults to its
source filename stem; use `{"path":"before/trace.json","name":"before_trace"}`
and a distinct name for another `trace.json` to keep their results separate.
Direct `EvaluationSuite` construction enforces the same identity rule. Explicit
empty strategy mappings remain empty, and supplied evaluator objects are used
regardless of their truth value.

Task-success markers and suite membership live in the versioned suite manifest,
separate from trace payloads. This makes corpus changes reviewable and prevents
silent benchmark drift. Schema-v2 manifests can also declare exact JSON-path checks
and named Legroom ablations. Checks support `"match": "contains"` with a
non-empty string to require a complete evidence span within one specified message
payload; the default `"exact"` mode compares the entire value. This prevents
isolated keywords elsewhere in the conversation from satisfying a relationship
check. `"match": "python_ast"` compares a Python payload with its declared source
using parsed ASTs, so retained keywords cannot hide broken indentation or changed
statements. This check parses code without executing it and remains labelled
`heuristic`. Structural invariants require fields to coexist on the same message, and
strategy runs receive independent copies of the original trace.

Reversible artifacts also support full source checks: `json_records` expands
versioned matrices and compares every JSON value with type and decimal-precision
awareness; `table_cells` expands tables and compares complete parsed cells;
`diff_bytes` expands packed patches and requires exact source text. These remain
preservation evidence labelled `heuristic`, without a downstream model claim.
A check can reference original fixture content instead of duplicating it:

```json
{"name":"all records","path":[2,"content"],"match":"json_records","expected_from":[2,"content"]}
```

Specify exactly one of `expected` or `expected_from`. Source paths resolve when
the fixture loads, before a strategy runs. The JSON and CSV evidence traces now
include full round-trip checks, so surviving keywords cannot hide missing rows,
changed types, lost precision, or broken record associations.

The default suite includes delayed-constraint and
negative-finding traces for facts whose importance only becomes apparent later.

Run every declared strategy, or select a comparison explicitly:

```bash
python benchmarks/run_benchmark.py --strategies \
  identity,legroom,legroom_no_read_lifecycle
```

### Matched token-budget comparisons

Evaluation repeat counts must be positive integers. Explicit strategy selections
must be nonempty sequences of unique names; an empty selection does not mean
“run everything.” Budget fractions must be numeric values in `(0, 1]`, excluding
booleans. Invalid options are rejected before suite execution.

```bash
python benchmarks/run_benchmark.py --budget-fractions 0.25,0.5,0.75
python benchmarks/run_benchmark.py --budget-fractions 0.5 --json
```

Each fraction is a maximum token target relative to the original full
conversation estimate. The sweep compares identity, `legroom_budget`,
`recent_budget`, and `head_tail_budget`. Truncation baselines preserve the same
trusted instructions, active user request, structured tool calls, fresh file
reads, and recent-message window. Framing and markers count toward the target.
If protected evidence prevents fitting, the output is reported over budget;
quality scores never imply budget adherence. JSON summaries include
`budget_met_fraction`, and Pareto comparisons account for adherence as well as
quality and token savings.

Artifacts record the corpus and Python-source SHA-256 hashes, dependency versions,
Python/Legroom versions, effective configuration (with API keys redacted), and
repeat count. These are offline retention checks unless an explicit downstream
runner is supplied. The sweep reuses `--task-runner-command` and its evidence
provenance without making provider calls on its own.

External compressors can join the same target comparison through
`run_budget_sweep(..., additional_strategies={"external": callback})` from
`legroom.analysis.budget_evaluation`. The callback receives
`(messages, model, target_budget)` and returns messages. Its actual output size
is measured without forced truncation; record the external implementation and
model revision alongside the report.

### Downstream task replay

For executable agent, patch, or repository-test evidence, explicitly supply a
JSON-over-stdio runner. Suite manifests never execute commands on their own:

```bash
python benchmarks/run_benchmark.py \
  --strategies identity,legroom \
  --task-runner-command "python /path/to/my_task_runner.py" \
  --task-runner-timeout 600
```

The runner receives a single JSON object on stdin:

```json
{
  "schema_version": 1,
  "fixture": "coding_agent_reads",
  "description": "...",
  "original_messages": [],
  "compressed_messages": [],
  "task": {}
}
```

The timeout must be finite and positive. Runner JSON rejects duplicate fields,
nonstandard `NaN`/`Infinity` constants, and floating-point overflow, including
inside diagnostic details. Ambiguous output cannot count as passing evidence.
In-process `TaskEvaluation`, `TaskRunResult`, and `QualityEvidence` objects also
validate runtime field types. Scores cannot be booleans, pass outcomes must be
actual booleans when present, details must be objects, and evidence kinds must be
recognized. Callback type annotations alone do not establish valid evidence.
Expected-term retention excludes the current user query's text: echoing the
question cannot establish that supporting evidence survived. Earlier user
constraints and tool-result blocks sharing the current user message still count.
Keyword matching uses NFC normalization and Unicode case folding. Word-like
terms require full lexical boundaries, so `ord_7` cannot be credited by `ord_73`.
Punctuated literals and phrases remain literal substring checks. This remains a
keyword heuristic, with exact declared checks providing stronger association
coverage.
Composite aggregate scores use the weakest component evidence kind. A verified
task component does not promote a heuristic score to task verification; each
component keeps its original kind, score, and outcome in the diagnostic details.
Nested composites and repeated trials follow the same weakest-evidence rule.
Exact declared checks and structural invariants compare JSON value types
recursively: booleans, integers, and floating-point values are not interchangeable
merely because Python considers their numeric values equal.
Runtime phase protection also compares nested value types before accepting
changes to protected messages or tool results, including across insertions.
Exact grading and runtime protection also distinguish `0.0` from `-0.0` in
nested metadata rather than accepting Python's numeric equality.
Protected-message matching permits inserted preambles while finding the original
exact messages in order. It does not reuse one occurrence for multiple source
messages. A lazily built fingerprint index speeds later exact matches, and actual
JSON values are still compared before accepting a match. A structural-field index
is built after the first missing structural match, avoiding repeated full-output
scans for large failed baselines; grading stays outside compression timing.

Structural invariants use the runtime risk policy, including earlier explicit
user restrictions, the latest user message, and opaque provider content. They
preserve source message order, match protected content at
its corresponding occurrence, and require the current turn to remain last.
Additional messages may appear between ordered source messages.
Composite evaluators provide independent message copies to each component, so
one grader cannot rewrite the source or candidate context seen by another. Opaque
task metadata and custom grader state remain the runner's responsibility.

It must write one result object to stdout:

```json
{
  "score": 1.0,
  "passed": true,
  "details": {"tests_passed": 12, "tests_total": 12}
}
```

The optional fixture-level `task` object is inert metadata for the runner, such
as a repository fixture, expected tool action, or test command. The adapter does
not invoke a shell, rejects malformed results, and enforces a 1 MB stdout limit
while reading. Stderr is drained with a bounded retained tail and reports at most
4,000 diagnostic characters. Invalid UTF-8 stdout is a protocol error. On POSIX,
cleanup terminates the task process group, including on timeout or output overflow.
Timeouts or ordinary non-zero task exits become failed `task_verified` evidence.

Summarizer endpoint construction preserves base path prefixes and query parameters;
`https://example.invalid/v1` and `https://example.invalid/v1/` both target
`/v1/chat/completions`. This applies to sync/async summaries and value extraction.

Optional LLM summarization reports fallback use explicitly in synchronous and
asynchronous results. A precomputed fallback string is accepted alongside a
fallback compressor; empty or larger fallbacks retain the original source. This
failure handling is not a downstream answer-quality check.
Sources above the summarizer's 16,000-token local input limit use fallback rather
than omitting their middle before a request. Results record
`fallback_reason: input_token_limit`; no summary request is sent for that source.
The limit uses the configured summarizer model's local token estimate.
Malformed completion envelopes, empty text, refusals, tool-call responses, and
explicit non-`stop` finish reasons select fallback in both sync and async paths.
Value extraction additionally requires a JSON object. These protocol checks do
not verify the factual quality of a completed summary.
Summary mode also requires fewer estimated tokens than the source; equal-size or
larger generations use fallback and record `fallback_reason: no_token_savings`.
Value-extraction mode permits JSON representation overhead and remains a separate
structured transformation.

Native Responses string-valued `function_call_output.output` payloads now use
content compression while retaining call IDs and provider envelopes. Structured
non-string outputs remain opaque. The adapter includes immutable call metadata,
including for a tool-output cache tail, so fresh file reads bypass inference.
Responses proxy requests classify reads but do not emit lifecycle retrieval
markers; the proxy retrieval loop remains specific to Chat Completions.
`legroom expand --message-index N` also selects native string output payloads.

Query-aware lifecycle tracking preserves completed read results that lexically
match the current query before considering stale/superseded replacement. This
keeps historical values available even after a later edit or reread, and protects
the matching result through subsequent compression phases. `query_aware=False`
retains the unconditioned lifecycle behavior. Matching is lexical, not semantic
understanding of historical questions. `ReadLifecycleConfig(replace_reads=False)`
reports classifications and protected read IDs without replacing content or
writing retrieval storage. Matched-budget baselines use this mode so stale,
fresh, and query-matching evidence follow the same protection rules as Legroom.

Read-lifecycle classification also recognizes native Responses `function_call`
and `function_call_output` items. Superseded outputs retain their native envelope
and can be retrieved exactly; fresh outputs participate in snapshot restoration
and protected-result checks. Retrieval marker scanning includes native output text.

Explicit `is_error: true` tool results do not count as successful reads or edits
for lifecycle invalidation. A failed reread cannot supersede the last usable
source, and a failed edit cannot mark it stale. This uses result flags rather
than guessing from words in the output. Calls with no matching tool result are
also excluded: a pending reread or edit does not invalidate completed evidence.

Partial-read containment requires explicit limits for both ranges. An omitted
partial limit is unknown coverage, not an assumed 2,000-line range, so it cannot
by itself justify replacing earlier evidence. The existing no-offset/no-limit
full-file convention remains unchanged.

Read-lifecycle indexing builds call-ID positions once per conversation rather
than searching the full history for each operation. First-occurrence positions
remain consistent across Chat, Responses, and Anthropic call formats. Lifecycle
tracking excludes reused call IDs because their result-to-file association is
ambiguous, including duplicates across provider formats. A completed operation
also requires exactly one matching result after its call; duplicate or
out-of-order results do not establish read coverage or a successful edit. Later
operations must start after the earlier read result arrives; overlapping calls
do not prove that an earlier read is stale or superseded. Recent-read protection
uses result arrival, so a slow call that started outside the protected tail
still retains its newly returned evidence.

Serialized tool arguments with duplicate JSON keys or nonstandard `NaN` and
`Infinity` constants cannot establish lifecycle invalidation. Conflicting
nonempty `file_path` and `path` aliases are also ambiguous and excluded; matching
aliases remain supported.

Read-lifecycle metadata parsing ignores unsupported tool-call shapes, argument
objects, file paths, and ranges rather than aborting classification of other
valid reads. Invalid ranges are not treated as full-file coverage. Valid fresh
read payloads remain exact even when another call's metadata is malformed.

### Opt-in paired model-answer replay

A bundled runner can test whether a configured model answers correctly from
original and compressed text evidence. The ordinary benchmark remains offline;
selecting this runner makes HTTP requests to the explicit endpoint. Authentication
comes from an environment variable (`OPENAI_API_KEY` by default), never from
fixture metadata or a command-line key argument.

```bash
python benchmarks/run_benchmark.py \
  --suite benchmarks/model-answer-suite-v1.json \
  --model YOUR_MODEL --strategies identity,legroom --repeat 3 --json \
  --task-runner-command "python benchmarks/replay_model_answers.py --api-base http://127.0.0.1:8080/v1 --model YOUR_MODEL" \
  > model-answer-results.json
```

The replay suite currently includes eight source-checked tasks:

| Fixture | Answer task |
| --- | --- |
| `plain_text_query` | Exact checksum for a named archive batch |
| `log_query_association` | Payment reference, integer amount, and timestamp from the same order row |
| `negative_finding` | Timeline overlap, elapsed seconds, and whether causation is established |
| `delayed_constraint` | Prior user requirements versus the assistant's proposed module |
| `nested_json_evidence` | Nested replica policy and key-rotation prohibition for a selected record |
| `contrastive_reference` | Required access mode and approval ticket linked across adjacent native text blocks |
| `search_evidence` | Source location read from a factored row, unreadable path, and match cap |
| `native_query_evidence` | Exact archive checksum selected by an unspaced Chinese question |

Golden answers are checked against source fields and timestamp arithmetic in
[the suite tests](../tests/test_model_answer_suite.py). Metadata stays inert without
an explicitly selected runner; an offline pass is still heuristic evidence.

The endpoint must support Chat Completions JSON mode. The runner explicitly asks
for JSON and validates the complete answer rather than relying on JSON mode for
correctness, following [official API guidance](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat).
It defaults to `max_completion_tokens=1024`, which also bounds reasoning tokens
on models using them ([API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)); `--token-limit-field max_tokens`
supports compatible endpoints requiring that older parameter. `--timeout` controls
each HTTP operation, and the benchmark's `--task-runner-timeout` bounds the runner
process. Endpoint/model selection is explicit and is not changed by fixtures.

Each trial first requests an answer using the original conversation. A wrong,
refused, interrupted, malformed, or failed baseline stops that pair and records
`baseline_passed=false`, `candidate_evaluated=false`; it does not establish a
compression failure. After a correct baseline, a second request tests compressed
context against the same exact JSON answer. With eight fixtures, two strategies, and three repetitions, the command above
makes at most 96 requests (up to two per pair). Baselines are not
cached across trials. Inspect baseline eligibility
when interpreting scores; failed/invalid pairs have score zero rather than being
silently discarded.

To add a question-only control, append `--require-evidence-control` inside
`--task-runner-command`. After a correct original-context answer, the runner asks
the same question with an empty conversation. An exact golden answer rejects the
pair as `answer_without_conversation`; an unusable control records a separate
control error. Both skip the candidate request. A usable incorrect control makes
the baseline eligible. This option is disabled by default and raises the example's
maximum to 144 requests. One incorrect control answer does not prove dependence on
evidence; this diagnostic flags obvious guessing or uninformative tasks.

JSON reports include `paired_model_replay` when paired observations are present;
Markdown reports show corresponding configuration and outcome tables. Counts
cover every recorded trial and each runner component, with separate counts for
wrong baselines, baseline errors, tasks not run, wrong candidate answers, and
candidate errors. Results are grouped by strategy, fixture, and complete requested runner
configuration, keeping different endpoints, models, or token limits separate.
Fixture-level rows expose tasks whose baselines never qualify; Markdown reuses
one configuration reference across matching rows. The conditional pass fraction
is `candidate_correct / baseline_eligible`, including candidate request/output
errors in that denominator. It is exposed as
`candidate_pass_fraction_given_eligible_baseline`; with no eligible baseline it is
`null` in JSON and `n/a` in Markdown. Correct original-context answers and eligible
baselines are counted separately, as are control rejections and errors. The older
`candidate_pass_fraction_given_correct_baseline` field is `null` when a control
excludes a correct baseline, because its candidate was not evaluated. Ordinary
scores keep ineligible pairs at zero; frontier calculations are unchanged.

Tasks declare `kind: "json_answer"`, a `question` naming its answer fields, and a
nonempty `expected_answer` object.

Diagnostics retain requested/returned model IDs, response IDs when supplied,
validated provider token usage, answer objects, and per-side pass outcomes;
credentials and provider error bodies are omitted. Answers are capped at 64 KiB,
HTTP responses at 1 MB, and stdin requests at 64 MiB. Exact comparisons distinguish
JSON types and signed zero. A `task_verified` component records executed answer
checks; mixed-grader aggregate labels still follow the weakest-evidence rule.

This runner renders the conversation as JSON text evidence. It does not reproduce
provider-native tool execution, retrieval loops, or image understanding. The
eight bundled text tasks provide limited coverage.
Implementation tests use mocked HTTP; no live-model results or SOTA claim follow
from adding the runner.

## Comparisons

### Headroom comparison

Run the [19-trace comparison](../benchmarks/headroom-comparison.md) from the checkout
in a separate environment to keep Headroom out of the runtime dependencies.

```bash
uv run --no-project --with . --with headroom-ai==0.46.0 \
  python benchmarks/run_benchmark.py --headroom --repeat 9 --json
```

Both strategies run in process with `protect_recent=2`, the same tokenizer
for scoring, and the same evidence and structural checks. The flag sets
`HEADROOM_OFFLINE=1` and records the installed version. The first run may
need network access to install packages and populate tokenizer caches.
Use this flag outside budget sweeps.

### External compressor comparisons

Benchmark an explicitly selected compressor under the same fixtures, graders,
repetitions, and original-context token budgets:

```bash
python benchmarks/run_benchmark.py --json --repeat 3 \
  --budget-fractions 0.25,0.5,0.75 \
  --external-compressor-command "other=python /path/to/compressor_wrapper.py" \
  --strategies legroom_budget,other
```

Repeat `--external-compressor-command NAME=COMMAND` for additional baselines.
The flag also works without a budget sweep; select `legroom,other` in that case.
Commands are split without a shell and never selected from fixture metadata.
Python runner APIs require an argument sequence with a nonempty executable;
empty arguments after it are preserved. Task runners and compressors share
finite-positive timeout checks and validate explicit environments before launch.
Environment errors do not include credential values.
The wrapper receives one JSON object on stdin:

```json
{"schema_version":1,"messages":[{"role":"user","content":"question"}],"model":"gpt-4o","token_budget":1000}
```

`token_budget` is null outside a sweep. Return one JSON object containing
`messages`, an array of native message objects. The compressor receives no task
metadata or golden answers. Outputs are graded as returned: over-budget results
stay visible, and protected-content violations reduce invariant scores instead
of being silently repaired. Protocol failures and nonzero exits abort the
experiment rather than inventing a candidate.

`--external-compressor-timeout` defaults to 300 seconds; stdout is bounded at
1 MB, stderr capture is bounded, and process groups are terminated on POSIX.
Use `--external-compressor-cwd` to set a working directory. Reports record the
command, protocol, timeout, and working directory. Environment values are not
recorded; supply credentials through the environment and record external model,
package, and dataset versions alongside your experiment. Timings include process
startup and any model loading performed by the wrapper. This interface enables
comparisons; no external model's quality or SOTA performance is established by it.
