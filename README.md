# Legroom

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lseman/legroom/main/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/lseman/legroom/main/assets/logo-light.svg">
    <img src="https://raw.githubusercontent.com/lseman/legroom/main/assets/logo-light.svg" alt="Legroom" width="320">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/legroom/"><img src="https://img.shields.io/pypi/v/legroom.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/legroom/"><img src="https://img.shields.io/pypi/pyversions/legroom.svg" alt="Python versions"></a>
  <a href="https://pypi.org/project/legroom/"><img src="https://img.shields.io/pypi/dm/legroom.svg" alt="PyPI downloads"></a>
  <a href="https://github.com/lseman/legroom/blob/main/LICENSE"><img src="https://img.shields.io/github/license/lseman/legroom.svg" alt="License"></a>
</p>

**Context compression for LLM agents.** Reduce token usage on every turn without losing the information the model actually needs — a Python-native alternative to [headroom](https://github.com/headroomlabs-ai/headroom), built as a library first and a proxy second.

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
is [`benchmarks/suite-v1.json`](benchmarks/suite-v1.json); results are measured
on the current checkout rather than copied from a separate installation.

## How it compresses

- **SmartCrusher** — Defaults to lossless matrices for contiguous JSON record groups: constant fields appear once and varying fields retain complete per-row values. Record order, duplicate counts, nested values, and long strings survive. Metadata-key collisions bypass factoring; duplicate object keys and numbers that cannot round-trip at their original precision retain the original text. Legacy lossy summarization remains available with `SmartCrusherConfig(key_shortening=False)`.
- **CacheAligner** — Opt-in normalization of UUIDs, timestamps, and JWTs that bust KV cache; disabled by default because volatile values may be task evidence
- **JsonCanonicalizer** — Auto-enabled for `llama_cpp` backend; canonicalizes embedded JSON (key ordering, numeric formatting, whitespace) and tool call arguments so the tokenized output is identical turn-over-turn
- **ToolSchemaCanonicalizer** — Auto-enabled for `llama_cpp` backend; canonicalizes the `tools` field in request bodies (sorted keys, compact formatting, float→int normalization). Tool definitions are often 10-50KB sent in full every request — two requests with the same schema but different key ordering tokenize differently and bust the KV cache
- **SequentialNumberNormalizer** — Auto-enabled for `llama_cpp` backend; replaces line numbers (`file.py:42` → `file.py:LN`), array indices (`[0]` → `[IDX]`), step numbers (`step 1` → `step IDX`) with fixed placeholders so grep/search results from different turns tokenize identically
- **ThinkingCompactor** — Removes leading `<think>...</think>` blocks from assistant messages while retaining tool evidence and inline examples
- **Query-aware log compression** — Keeps matching log rows intact so timestamps, entity IDs, and field associations survive while unrelated patterns are summarized.
- **Search compression** — Factors contiguous file groups without sorting hits or discarding diagnostics, context lines, duplicates, or truncation warnings. Query-relevant hits retain their full path, line number, and source text.
- **Python code compaction** — Compacts token layout only when the parsed AST remains identical. Keeps literals, docstrings, comments, type directives, and repeated statements; incomplete and unsupported code passes through. Fenced blocks remain exact inside Markdown compression.
- **Markdown compaction** — Defaults to exact, case-sensitive local repetitions with explicit counts. Keeps distinct requirements, mixed table rows, ordered steps, comments, hard line breaks, and protected source. `MarkdownCompressor(near_dup_threshold=0.85)` explicitly enables approximate, lossy matching.
- **Git diff compression** — Losslessly factors repeated patch lines into a tagged dictionary when smaller. `expand_diff()` restores exact patch text, including headers, binary data, and no-newline markers.
- **CSV/TSV compression** — Retains complete cell strings, row order, and multiplicity. Factors constant columns and exact repeated runs only when smaller; `expand_table()` restores delimited records. Irregular tables pass through.
- **ContentRouter** — Dispatches to the best compressor (JSON, logs, search, code)
- **Query-aware text compression** — Retains sentences matching distinguishing terms in the current question, including exact values and punctuation, before filling the remaining sentence budget with TF-IDF ranking. Each omitted span is marked at its source position so separated passages do not appear adjacent. Marker overhead is included in token counts, and output that would grow passes through unchanged. Query evidence may exceed the budget; the LLM text pass is bypassed when query terms are present, and the optional ML pass protects matching sentences. Disable with `CompressConfig(query_aware=False)`. Matching uses Unicode words, canonical accent normalization, and case folding while keeping source evidence unchanged. Two-character non-stopwords, uppercase two-letter code/acronym cues, and quoted short ASCII identifiers are retained as query signals. This is lexical matching, without translation or language-specific word segmentation.
- **Cross-Turn Dedup** — Replaces identical spans across messages with in-context pointers
- **Read Lifecycle** — Compresses stale or superseded file reads once a later edit or re-read supersedes them
- **Recursive JSON** — Finds and compresses nested JSON in payloads
- **Lossless Compaction** — ANSI stripping, run collapse, search heading compression
- **Adaptive Sizer** — Kneedle-on-bigram-coverage + SimHash clustering controls legacy lossy JSON summarization; lossless matrix factoring needs no entropy or retention guess.
- **ML Compressor** — Kompress-v2-base ONNX model for token-level retention scoring
- **CCR (Compression Cache Retrieval)** — Reversible compression with a retrieval tool, so compressed content can be pulled back on demand instead of being lost

## Installation

```bash
pip install legroom
pip install legroom[ml]  # ML features (onnxruntime, tokenizers)
pip install legroom[dev]  # Testing
```

## Usage

```python
from legroom import compress, CompressConfig

messages = [
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."},
]

result = compress(messages, model="gpt-4o")
print(f"Tokens: {result.tokens_before} -> {result.tokens_after} (saved {result.tokens_saved})")
```

### Calibration with observed quality

Execution success and downstream quality are separate observations.
`CompressionCalibration.record()` and `record_from_result()` default to
`quality_score=None`; `avg_quality` and the aggressiveness recommendation stay
unknown until callers supply grades. Quality confidence uses the number of
observed grades, so ungraded requests cannot inflate it. Persisted state uses
schema version 2; legacy scores without provenance load as unknown.

The proxy and SDK phase controller ignores skipped phases, including phases
already disabled by calibration. Skips cannot rehabilitate a failed phase, and
request-level quality is attributed only to applied phases. The SDK applies the
controller's disabled phases to future requests and partitions its result cache
by that policy. Proxy result-cache entries likewise require the full original
conversation and policy to match, including across stable-prefix hits.

An explicit SDK reset clears the selected phase's evidence and cached candidates
before retrying it:

```json
{"id":"reset-compression","method":"calibration_reset","phase":"Compression"}
```

Omit `phase` to reset all calibration evidence. A configured proxy grader failure
rolls back the candidate but leaves quality unmeasured; a failed grader is not a
zero-quality observation. The dashboard reports observed quality, grade counts,
and phase quarantine state separately.

### Reversible compression and retention limits

The SDK's ordinary `compress` method uses the worker's `_default` retrieval
store when CCR is enabled. Responses include `stats.metadata.store_id` and
`ccr_hashes`; use these with `store_retrieve` to recover the exact original text.
`compress_with_store` uses the same cache and shadow-mode behavior with a named
store. A cache entry is recomputed if its retrieval references were evicted.

In Python, pass a store explicitly when original read results must be recoverable:

```python
from legroom import CompressionStore, compress

store = CompressionStore(max_entries=1_000, max_bytes=64 * 1024 * 1024)
result = compress(messages, compression_store=store)
for key in result.metadata.get("ccr_hashes", []):
    original = store.retrieve(key)
```

The default store limits original-plus-compressed UTF-8 payloads to 64 MiB and
1,000 entries, with least-recently-used eviction. `max_bytes=None` disables the
byte limit; metadata and Python object overhead are additional. References can
expire after later requests consume capacity. Retrieval-backed read replacements are verified
against the store before returning markers; unverifiable replacements are rolled
back. Without a store, lifecycle markers direct callers to re-read rather than
promise retrieval of an unavailable original.

CCR instructions occupy a separate system message and preserve the caller's
policy text. The Chat Completions proxy permits that single instruction prefix
only for retrieval-backed candidates; ordinary message-count changes remain
rejected. Shadow SDK evaluation uses an isolated temporary store, returns original
messages, labels candidate statistics with `stats.metadata.shadow_mode`, and leaves live
retrieval entries and the result cache untouched.

### Reversible CSV and TSV cells

```python
from legroom import CSVCompressor, expand_table

packed = CSVCompressor().compress(csv_text)
restored = expand_table(packed.compressed)
```

The version-1 table representation keeps headers in their original order, fixed
columns by zero-based index, and all remaining cell strings in row order. Repeated
runs carry an explicit count. Case, whitespace inside cells, quoted newlines,
Unicode, duplicate headers, empty strings, and precision-sensitive numeric text
remain unchanged. Restored quoting and record line endings are canonicalized;
this is a cell-value round trip rather than an identical wire-text round trip.
The compressor may return canonical CSV or the original text when a matrix would
not save tokens. Legacy truncation/sampling constructor options remain accepted
but never permit dropping or altering cells.

`expand_table()` limits expansion to 100,000 rows and 16 Mi characters by default;
trusted larger exports can supply `max_rows` and `max_output_chars`. Invalid
matrix shapes are rejected. Bordered Markdown tables use Markdown preservation
rules rather than CSV quoting rules. The content router recognizes quoted
multiline records by logical row shape, and structured cells bypass terminal
escape stripping so literal escape sequences survive.

### Reversible JSON records

```python
from legroom import SmartCrusher, expand_records

packed = SmartCrusher().compress(json_text)
restored_json = expand_records(packed.compressed)
```

New lossless JSON groups carry `_legroom_records: 2`. Constant fields appear
once; `_keys` names varying columns, `_values` carries complete rows, and `_count`
records the total multiplicity. The explicit count must match the matrix height.
`expand_records()` restores constant fields, varying values, record order, and
duplicate counts. It also reads version-1 artifacts with their earlier prose
summaries. Version 2 removes that prose overhead while retaining count validation.
Literal array members and nested objects remain literal; the decoder does not
recursively reinterpret application data. Output is canonical JSON, preserving
parsed values rather than original whitespace or key order. The codec's metadata
names are reserved, and source records with those names bypass factoring.

Decoding validates matrix widths, unique column names, declared counts, versions,
and precision-sensitive values. It limits expansion to 100,000 records and 16 Mi
characters by default; use `max_records` and `max_output_chars` to adjust these.
Untagged content, including older lossy summaries, passes through unchanged.
The version tag is emitted only for the lossless matrix path, and its token cost
is included in the savings gate.
Query-aware JSON selection uses terms that distinguish records before applying
the relevance threshold. Shared field names and absent question words therefore
do not obscure a specific identifier or state. Matching records stay literal at
their original positions, while other contiguous runs can use the lossless matrix.
This can cost more tokens than factoring every record; all original values and
relationships still survive either representation.

### Reversible Git diffs

```python
from legroom import expand_diff
from legroom.compressors import GitDiffCompressor

packed = GitDiffCompressor().compress(patch_text)
original_patch = expand_diff(packed.compressed)
```

Diff compression retains the complete patch: paths, file boundaries, modes,
renames, hunk counts/context, every changed line, no-newline markers, binary
payloads, and line endings. Repeated exact lines can be factored into a version-1
`_legroom_diff` JSON dictionary. String segments are literal; integer segments
index the zero-based dictionary, and concatenation restores the original text
exactly. The packed representation includes that decoding instruction.

**Expand packed output before passing it to `git apply` or other patch tools.**
Unprofitable patches pass through unchanged. Legacy context-removal and
hunk-merging options remain accepted but no longer drop or rewrite evidence.
The compressor only packs inputs up to 16 Mi characters and 100,000 encoded
segments/dictionary entries. `expand_diff()` enforces those defaults when decoding;
callers can supply `max_output_chars` and `max_segments` for other trusted inputs.
Invalid references and decoded-size overflow raise `ValueError`.

### With protection for recent messages

```python
config = CompressConfig(protect_recent=2)
result = compress(messages, model="gpt-4o", config=config)
```

Model profiles are explicit presets so they never silently overwrite caller
configuration. Set `CompressConfig(use_model_profile=True)` when you want the
selected model's preset values for `protect_recent`, compression threshold, and
adaptive-size bias.

### Compression with a token budget

```python
from legroom.analysis.budget import compress_with_budget

result = compress_with_budget(
    messages,
    target_budget=8_000,
    min_budget=1_000,
    max_iterations=3,
    config=CompressConfig(protect_recent=2),
)
print(result.budget_met, result.tokens_after)
```

The budget loop first measures the caller's normal compression settings and
stops if they fit. Only an over-budget result triggers escalation.
Budget retries adjust the default text compressor through
`CompressConfig.text_keep_ratio` as well as JSON adaptive sizing. The text keep
ratio applies to the whole document, with no implicit 50-sentence ceiling. Direct
`TextCompressor` users can opt into a cap with `max_sentences=50`; query evidence
can exceed that cap. `TextCompressor(keep_ratio=1.0)` without a cap returns the
original input exactly. Long documents may therefore retain more tokens than
older versions that silently capped selection at 50 sentences. A keep ratio is
a sentence-selection target, not a guarantee about the final token fraction. Candidates
start from the original messages, preserve caller configuration and model paths,
and retain the best result. Protected instructions and query evidence can prevent
a target from being reached; `budget_met=False` and a warning make that explicit.
After an over-budget result, retries use measured output size to adjust sentence
retention. Two decreasing measurements also provide a local estimate of fixed
framing and protected-content costs. This estimate guides selection only; the
actual output token count decides feasibility. Very tight budgets can request
less than 1% of sentences, while query evidence and message protection still
apply. Each candidate starts from the original conversation.
`metadata["budget_attempts"]` records each candidate's size, text keep ratio, and aggressiveness,
and the selected candidate retains its phase reports.

The content router's LRU cache preserves complete compressor results, including
content type and validation metadata. Entries are isolated by content, model,
and source hint; query-aware requests continue to bypass it. Direct router users
can set `ContentRouter(cache_size=512, cache_max_bytes=16 * 1024 * 1024)`.
Either capacity set to zero disables storage. The byte limit counts UTF-8
key/value payloads; Python container overhead is additional. Oversized results
are returned normally without being cached. `get_stats()` exposes payload usage
and both limits.

The shared sentence-splitting cache also has limits: 512 entries and 8 MiB of
retained key strings, sentence strings, and tuple storage, measured with
`sys.getsizeof`. Cache container overhead is additional. It stores immutable
sentence tuples, returns independent lists, and bypasses oversized documents
without changing the compression result. Concurrent cache updates are locked.

To measure local retrieval-store fill, admission, and snapshot overhead, run
`python benchmarks/run_store_benchmark.py --capacities 1000,10000 --repeat 5`.
The JSON output includes the source hash, Python version, and timing medians;
it does not measure model quality or end-to-end inference performance.

HTML compression only compacts syntax whitespace in opening tags. It preserves
text-node whitespace, comments, boolean/duplicate attributes, complete quoted
values, attribute order, element order, and repeated elements. Raw-text and
RCDATA bodies (including script/style/textarea content) remain untouched.
Candidates must preserve parser events and strictly save tokens; otherwise the
original passes through. Validation uses Python's HTML parser, not browser
execution or a full HTML5 DOM model. Legacy HTML near-deduplication options
remain accepted but no longer delete elements or rewrite attribute values.

Text sentence splitting recognizes Unicode capitals (including accented Latin
and Cyrillic), closing quotation marks, and `。！？` boundaries without requiring
spaces. Known abbreviations and decimal points remain within sentences. This
is a punctuation/case heuristic, not language-specific grammatical segmentation
or translation. Query matching also recognizes literal Han/kana spans of at least
two characters inside unspaced text, plus complete identifiers at script
boundaries (for example, `A7` in `顧客A7は禁止です`). It does not enable Latin
substring matching: `A7` does not match `A73` or `prefix_A7_suffix`. Query relevance
and distinguishing-term selection use the same matching rules. This remains
literal lexical matching rather than morphological question segmentation.

Short query terms retain useful identifiers: `AI`, `EU`, `CI`, and `JS` survive
the length filter, while uppercase `US`/`IN` can override their lowercase stopword
forms as explicit code cues. Straight quotes, backticks, and curly quotes preserve
one/two-character ASCII identifiers such as `"7"` and `` `x` ``. Ordinary lowercase
stopwords (`us`, `in`, `is`) remain filtered. Matching remains caseless and uses
complete Latin identifiers rather than arbitrary substrings.

For experimental redundancy-aware text selection:

```python
config = CompressConfig(text_selection_strategy="mmr")
result = compress(messages, config=config)
```

This lexical variant follows the relevance/novelty tradeoff in
[Carbonell and Goldstein's MMR paper](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf).
It combines normalized TF-IDF salience (weight 0.7) with a maximum lexical
Jaccard-similarity penalty (weight 0.3). Query-protected sentences remain mandatory.
Work is limited to 256 ranked candidates, 64 query anchors, and 64 greedy choices;
remaining sentence slots use TF-IDF order. Output stays in source order with
omission markers. This is ranking, not a claim that similar sentences are equivalent.

Compare with `python benchmarks/run_benchmark.py --strategies legroom,legroom_mmr`.
Both strategies currently pass all 14 declared trace checks with identical token
counts. A separate two-sentence regression retains a distinct approval constraint
that TF-IDF misses among repetitive background rows, but this does not establish
a downstream model-quality gain. A local warm 10,000-sentence measurement observed
48.5 ms for TF-IDF and 54.3 ms for MMR. TF-IDF remains the default.

## CLI

```bash
echo '[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi!"}]' | legroom
```

For an explicit conversation-token target:

```bash
legroom compress messages.json --budget 8000 --max-iterations 3 -o compressed.json
```

`--budget` is an alias for `--target-budget`. Budgeted output adds `budget`,
`budget_met`, and retry `metadata` to the ordinary JSON result. The CLI's
`--min-budget` defaults to 1, so a requested small budget is not silently raised
to the Python API's default 1,000-token floor. Protected content can make the
target infeasible: output then includes `budget_met: false` and a warning, and
the command still returns the best candidate successfully. Check that field
before submitting the result to a context-limited model. The target is a
conversation token estimate, excluding provider-specific tool/schema overhead.

### Expand reversible artifacts

```bash
# Restore a packed diff/table payload, or pass plain content through unchanged.
legroom expand packed.json -o restored.patch

# Select a zero-based message from saved `legroom compress` output.
legroom expand compressed.json --message-index 2 -o restored.patch
```

`expand` detects `_legroom_diff`, `_legroom_table`, and versioned record arrays.
Use `--format diff`, `--format table`, or `--format records` to require a particular
codec when the input is packed. Diffs restore exact
UTF-8 bytes, including CRLF and missing final newlines; tables restore exact cell
strings with canonical CSV quoting and record endings. The command writes raw
expanded content, without an extra newline or JSON wrapper.

Expansion defaults to 16 Mi characters, 100,000 table rows, 100,000 JSON records,
and 100,000 diff segments/dictionary entries. Adjust `--max-output-chars`,
`--max-rows`, `--max-records`, and `--max-segments` for trusted larger artifacts. Invalid payloads or exceeded limits
exit with an error before writing the output file. Message selection accepts a
message array or a compression-result object and requires string content.

### SDK worker

Applications in other language runtimes can keep Legroom loaded as a persistent
JSON-lines worker without routing provider traffic through the HTTP proxy:

```bash
legroom-sdk
# Equivalent: python -m legroom.sdk_worker
```

Each stdin line is a request and each stdout line is its correlated response:

```json
{"id":"1","method":"compress","model":"gpt-4o","messages":[{"role":"user","content":"Hello"}],"config":{"protect_recent":2}}
```

The response contains `id`, `ok`, compressed `messages`, and token/transform
`stats`. Errors use the same `id` with `ok: false`; the worker remains alive for
subsequent requests.

Automatic proxy CCR retrieval handles a single assistant completion containing
only CCR tool calls with unique, nonempty call IDs. Invalid retrieval arguments
produce a tool error result that the model can correct. Mixed external/CCR tool
turns, multiple completions, and malformed tool turns pass through unchanged;
the proxy does not choose a completion or submit a partial set of tool results.

### Proxy Server

Legroom includes a FastAPI reverse proxy that compresses context on the fly and serves a live dashboard:

```bash
# Start proxy (binds safely to 127.0.0.1:8888)
# Compressed requests are forwarded to 127.0.0.1:8080 (your OpenAI-compatible server)
export OPENAI_API_KEY=sk-your-key
legroom proxy
```

Then open **http://localhost:8888/** to see the dashboard with:

- Real-time compression stats (tokens before/after, ratio)
- Request history with per-transform breakdowns
- Token savings chart (last 30 requests)
- Read lifecycle and CCR statistics
- Live WebSocket/SSE updates

The proxy closes upstream responses on read errors and client cancellation.
Streaming responses also clean up if sending headers fails before body iteration,
and request accounting finishes once when a stream is exhausted or closed.
Callers using the proxy response object directly can `await response.aclose()`
to release an unconsumed stream.

Compression concurrency is bounded until each worker actually finishes, even
if its caller times out or disconnects. Queue time counts toward the same
compression deadline; a request that times out in the queue starts no worker.
Timeouts forward original messages, subject to the configured budget policy.
Python cannot forcibly stop a running compression thread: timed-out work may
finish later, but retains its slot until then.
Each compression attempt writes to an isolated retrieval-store snapshot. Only
references used by an accepted candidate are published to the live store, in one
atomic operation. Timeout, shadow, and quality-rollback candidates do not publish
their speculative entries. If all selected references cannot fit or collide with
existing original evidence, publication leaves the live store unchanged and the
proxy forwards original messages with a retrieval-store rollback warning.
Shadow candidates also do not inject retrieval tools into outbound requests.
Accepted retrieval references are leased while a proxy request is active, so
concurrent publication cannot evict evidence still needed by that request.
Leases end on response completion, stream closure/failure, or request cancellation.
They never bypass store capacity: if active leases leave insufficient room,
publication fails atomically and the new request uses its original messages.
Cached candidates must also acquire their references before forwarding; expired
references trigger a rollback instead of a dangling retrieval promise.
`/api/stats` includes `retrieval_store.leased_entries` and `leased_references`.
A completed request does not pin evidence indefinitely for future conversation
turns; normal bounded LRU retention resumes after its lease ends. `/api/stats` exposes
`compression_workers` for outstanding work. Use `--compression-concurrency`
(default 8) and `--compression-timeout` (default 60 seconds) to tune these limits.

#### Proxy configuration

```bash
export OPENAI_API_KEY=sk-your-key  # or use --api-key flag
legroom proxy --port 8888 --target http://127.0.0.1:8080 --mode token
```

To use measured budget retries for recognized Chat Completions and Responses
requests:

```bash
legroom proxy --budget 8000 --max-iterations 3
```

The proxy subtracts frozen history and request-level overhead before assigning a
budget to the compressible view. Its final local estimate includes the complete
initial outbound conversation/input, opaque Responses items, tool schemas,
instructions, and other request-level fields. It excludes `model` and `stream`.
Provider serialization and multimodal accounting can differ, so this is a soft
input target rather than a context-window guarantee or a billing measurement.
Protected content, schemas, or retrieval instructions can make it infeasible;
the proxy forwards the result and reports:

- `x-legroom-token-budget`: configured target.
- `x-legroom-estimated-input-tokens`: most recent evaluated upstream request estimate.
- `x-legroom-budget-met`: `true` or `false` against that estimate.

These headers reflect cached results and quality rollbacks. In shadow mode or
with compression disabled they describe the unchanged outbound input. CCR
retrieval follow-ups are re-estimated after the original evidence is restored;
the headers report the final evaluated follow-up when one occurs.

To reject infeasible input before sending it upstream, use
`legroom proxy --budget 8000 --budget-policy reject`. This returns HTTP 413 with
`context_budget_exceeded`, the target, and the estimated token count. It checks
both initial requests and CCR follow-ups, including cached and streaming initial
requests. A rejected follow-up does not undo the initial provider call or its
cost. The policy requires a budget and cannot be combined with shadow mode.
The default `--budget-policy forward` continues forwarding infeasible requests.
Both policies act on local estimates, not guaranteed provider token counts.

Budget retries bypass compressed-prefix reuse so each retention setting is
measured from original evidence. Provider prompt-cache controls still apply.

#### Using the proxy as a drop-in replacement

Point your OpenAI client at the proxy:

```python
from openai import OpenAI

# Point to the proxy (which forwards compressed requests to your server)
client = OpenAI(base_url="http://127.0.0.1:8888/v1", api_key="any-key")
# All requests are compressed by the proxy before being forwarded
response = client.chat.completions.create(model="gpt-4o", messages=messages)
```

Or with `httpx`:

```python
import httpx

async with httpx.AsyncClient(base_url="http://127.0.0.1:8888/v1") as client:
    resp = await client.post(
        "/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
```

#### Proxy options

| Option | Default | Description |
|--------|---------|-------------|
| `--host` | `127.0.0.1` | Host to bind (proxy dashboard + API) |
| `--port` | `8888` | Port to bind (proxy dashboard + API) |
| `--target` | `http://127.0.0.1:8080/v1/chat/completions` | Target LLM API URL (or env `LEGROOM_TARGET_URL`) |
| `--api-key` | env var | API key (or env `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `LEGROOM_API_KEY`) |
| `--no-compress` | false | Disable context compression |
| `--budget`, `--target-budget` | unset | Target for the full upstream request token estimate |
| `--max-iterations` | `3` | Maximum budget compression attempts |
| `--budget-policy` | `forward` | Forward infeasible input, or `reject` it locally with HTTP 413 |
| `--compression-concurrency` | `8` | Maximum outstanding compression workers, including timed-out work |
| `--compression-timeout` | `60` | Queue plus execution deadline in seconds |
| `--mode` | `token` | `token` compresses full history; `cache` freezes prior items and compresses only the live item |
| `--backend` | `openai` | Target inference backend: `openai` or `llama_cpp` (see below) |
| `--provider-cache` | `off` | Provider prompt-cache policy: `off`, `implicit`, or `explicit` |
| `--prompt-cache-key` | derived | Stable explicit-cache key; caller-supplied request fields take precedence |
| `--prompt-cache-ttl` | provider default | OpenAI extended prompt-cache retention (`24h`, `openai` backend only) |
| `--shadow-mode` | false | Evaluate compression and potential savings without changing outbound context |
| `--uncached-input-price` | `0` | USD per million uncached input tokens |
| `--cache-write-price` | `0` | USD per million cache-write input tokens |
| `--cache-read-price` | `0` | USD per million cache-read input tokens |

The proxy compresses `POST /v1/chat/completions` and message-shaped
`POST /v1/responses` requests. Other paths, methods, and bodies are forwarded
byte-for-byte, including binary and non-JSON payloads.

For cache-sensitive production traffic, start in shadow mode and preserve the
stable prefix while measuring actual provider cache reads:

```bash
legroom proxy --mode cache --provider-cache explicit \
  --prompt-cache-ttl 24h --shadow-mode \
  --uncached-input-price 2.50 --cache-write-price 3.00 \
  --cache-read-price 0.25
```

Pricing is deliberately supplied by the operator because provider and model
rates change independently of Legroom releases. Once the quality and savings
metrics meet your release gate, remove `--shadow-mode` to mutate outbound
requests. Legroom never replaces prompt-cache fields already supplied by the
caller.

#### llama.cpp backend

`--backend openai` (the default) targets a stateless chat API: there is no
client-visible KV cache, so token-count tricks like KV-cache prefix
deduplication are harmless.

`--backend llama_cpp` targets a `llama-server` instance, which keeps a real,
per-slot KV cache and reuses it by matching the incoming prompt's token
prefix **byte-for-byte** against what a slot already holds. Selecting this
backend changes three things:

- **Provider-cache controls** switch from OpenAI's `prompt_cache_key` /
  `prompt_cache_retention` to llama.cpp's own `cache_prompt` (keep the slot's
  KV cache instead of discarding it) and `id_slot` (pin a conversation to one
  slot, derived deterministically from `--prompt-cache-key` so the same
  conversation keeps landing on the same slot). As always, fields already set
  by the caller are left untouched.
- **KV-cache prefix deduplication is disabled**, regardless of any config
  passed to the library directly. That phase saves tokens by rewriting a
  repeated prefix into a pointer like `[same prefix as message 3]` — which is
  a win against a stateless API, but against llama.cpp it destroys the exact
  prefix match the server needs and forces it to reprocess the whole prompt
  instead of reusing cached KV state.
- **Cache alignment turns on by default**, normalizing volatile UUIDs and
  timestamps that would otherwise change the prompt prefix — and therefore
  bust the slot cache — on every single turn.
- **JSON canonicalization turns on by default**, re-serializing embedded JSON
  with sorted keys, compact formatting, and integer normalization (``1.0`` →
  ``1``). Two JSON documents that differ only in key order tokenize to
  different sequences and bust the KV cache — canonicalization eliminates
  this class of misses entirely.

```bash
legroom proxy --target http://127.0.0.1:8080/v1/chat/completions \
  --backend llama_cpp --provider-cache implicit
```

#### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | API key for OpenAI (fallback for `--api-key`) |
| `ANTHROPIC_API_KEY` | — | API key for Anthropic (fallback) |
| `LEGROOM_API_KEY` | — | Generic API key (fallback) |
| `LEGROOM_TARGET_URL` | `http://127.0.0.1:8080/v1/chat/completions` | Target LLM API URL |

#### Dashboard API

| Endpoint | Description |
|----------|-------------|
| `GET /` | Dashboard UI |
| `GET /api/stats` | Compression, provider-cache, shadow, and calibration stats |
| `GET /api/history?limit=50&offset=0` | Recent requests |
| `GET /api/read-lifecycle` | Read lifecycle statistics |
| `GET /api/ccr` | CCR store statistics |
| `GET /livez` | Process liveness |
| `GET /readyz` | HTTP-client readiness |
| `GET /metrics` | Prometheus request, phase, cache-token, cost, shadow, latency, and token metrics |
| `GET /ws/events` | WebSocket live events |
| `GET /api/events` | SSE fallback live events |

#### Architecture

The proxy listens on `127.0.0.1:8888` by default and forwards compressed traffic to your OpenAI-compatible server at `127.0.0.1:8080`:

```
Client → Proxy (127.0.0.1:8888) → OpenAI Server (127.0.0.1:8080)
```

## Architecture

```
Phase 1: OutputShaper (verbosity steering)
Phase 2: CacheAligner (volatile content detection)
Phase 2.5: CrossTurnDedup (identical span dedup)
Phase 3: CompressPhase
  ├─ Lossless compaction (ANSI, runs, headings)
  ├─ ContentRouter (SmartCrusher, LogCompressor, etc.)
  └─ Recursive JSON routing (nested JSON compression)
Phase 4: ThinkingCompactor (reasoning block removal)
Phase 5: CCR Tool Injection (retrieval tool + instructions)
```

Provider requests first pass through lossless OpenAI Chat Completions or
Responses adapters into a typed, provider-neutral conversation IR. Unknown
provider fields and opaque content blocks round-trip unchanged. Each enabled
pipeline phase then follows the same `analyze → propose → validate → apply`
contract. Results include `metadata["phase_reports"]` with phase status, token
delta, protected spans, reversibility, latency, confidence, failures, and
phase-specific metadata.

The IR assigns provenance and compression-risk labels at the provider boundary.
System/developer instructions, structured tool calls, opaque provider data, and
the current user turn are restored after every phase if a transform touches
them. A rolling calibration controller can disable phases whose validated
success or downstream-quality score falls below configured gates; per-request
quality failures roll back the whole candidate. Shadow mode exercises the same
pipeline and reports potential savings without changing the request sent
upstream.

Token counts include protocol framing, roles, tool calls, structured content,
and tool identifiers. They are still estimates: providers may use private wire
serialization and media-token accounting.

## Testing

```bash
pytest tests/ -v
```

## Benchmarks

```bash
python benchmarks/run_benchmark.py           # table output
python benchmarks/run_benchmark.py --json     # machine-readable
python benchmarks/run_benchmark.py --model claude-3-5-sonnet
```

Fixtures live in [`benchmarks/fixtures/`](benchmarks/fixtures/) as plain `{"description", "messages"}` JSON — drop in your own traces to benchmark against your actual workload. Each run reports tokens before/after, compression ratio, latency, memory, invariants, and task-success scores per trace. The Python harness also accepts a typed callable evaluator, so repository tests, model graders, or complete agent tasks can produce executable pass/fail and score evidence instead of relying only on retained terms.

Standard reports and matched-budget reports share source/corpus SHA-256
fingerprints, Python/package/dependency versions, source-file counts, and repeat
counts. Standard reports identify selected strategy implementations and record
declared `CompressConfig` settings for Legroom strategies. API-key fields,
endpoint userinfo, and authentication query values are redacted. These settings
are collected outside the timed compression window.

Evaluator and external callable identities are recorded, but their private state,
remote model revisions, and model weights are not fingerprinted. A custom task
with non-JSON metadata still runs; the report marks its corpus fingerprint
unavailable with an error type instead of hashing an unstable object representation.
These records identify available local inputs and code rather than guaranteeing
complete environment or downstream-model reproducibility.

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
not invoke a shell, rejects malformed results, bounds captured output, and turns
timeouts or ordinary non-zero task exits into failed `task_verified` evidence.

## Model Integration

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

ML scoring uses source offsets to preserve retained characters, protects numeric
values, identifiers, paths, and negation words, and removes only whole-word spans
that save tokens after marker overhead. `min_compression_ratio` gates the measured
final savings. Long inputs use overlapping windows (8,192 model tokens by default)
with maximum retention confidence across overlaps; special tokens are identified
by the tokenizer mask. A bounded process cache reuses one loaded model/tokenizer
pair across requests and invalidates it when either artifact changes. These safeguards do not guarantee semantic equivalence.

If `legroom[ml]` isn't installed or the model files aren't present, this
degrades gracefully: a warning is logged once at startup (or compression
silently falls back per-message) and sentence-ranking text compression is
used instead — it never raises or blocks the rest of the pipeline.

To verify local model inference as well as the lightweight unit contracts:

```bash
LEGROOM_TEST_ML_MODEL=1 python -m pytest tests/test_ml_compressor.py -q
```

This opt-in check uses the downloaded ONNX/tokenizer files above, forces multiple
small windows, checks tail evidence, and performs no model download.

## License

MIT

YAML compression is conservative: comments, scalar values and styles, explicit
tags, anchors, duplicate keys, list order, and document boundaries survive.
Only whitespace candidates with an identical YAML scanner token stream and a
strict token saving are accepted; malformed input passes through unchanged.
Legacy YAML sorting, truncation, and approximate deduplication options remain
accepted for compatibility but no longer perform destructive transformations.
