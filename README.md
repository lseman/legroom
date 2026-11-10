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
- **CacheAligner** — Explicit opt-in replacement of recognized UUIDs, timestamps, hashes, and other identifiers; disabled by default because those literal values may be task evidence
- **JsonCanonicalizer** — Auto-enabled for `llama_cpp` backend; canonicalizes embedded JSON and tool call arguments (key ordering and formatting outside strings, preserving numeric spellings and literal values) so the tokenized output is identical turn-over-turn
- **ToolSchemaCanonicalizer** — Auto-enabled for `llama_cpp` backend; canonicalizes the `tools` field in request bodies (sorted keys and compact formatting while preserving numeric types and signed zero). Tool definitions are often 10-50KB sent in full every request — two requests with the same schema but different key ordering tokenize differently and bust the KV cache
- **SequentialNumberNormalizer** — Standalone lossy display utility requiring `allow_lossy=True`; source line numbers, indices, and steps remain intact in the default pipeline
- **ThinkingCompactor** — Removes leading `<think>...</think>` blocks from assistant messages while retaining tool evidence and inline examples
- **Query-aware log compression** — Keeps matching log rows intact so timestamps, entity IDs, and field associations survive while unrelated patterns are summarized.
- **Search compression** — Factors contiguous file groups without sorting hits or discarding diagnostics, context lines, duplicates, or truncation warnings. Query-relevant hits retain their full path, line number, and source text.
- **Python code compaction** — Compacts token layout only when the parsed AST remains identical. Keeps literals, docstrings, comments, type directives, and repeated statements; incomplete and unsupported code passes through. Fenced blocks remain exact inside Markdown compression.
- **Markdown compaction** — Defaults to exact, case-sensitive local repetitions with explicit counts. Keeps distinct requirements, mixed table rows, ordered steps, comments, hard line breaks, and protected source. `MarkdownCompressor(near_dup_threshold=0.85)` explicitly enables approximate, lossy matching.
- **Git diff compression** — Losslessly factors repeated patch lines into a tagged dictionary when smaller. `expand_diff()` restores exact patch text, including headers, binary data, and no-newline markers.
- **CSV/TSV compression** — Retains complete cell strings, row order, and multiplicity. Factors constant columns and exact repeated runs only when smaller; `expand_table()` restores delimited records. Irregular tables pass through.
- **ContentRouter** — Dispatches to the best compressor (JSON, logs, search, code)
- **Query-aware text compression** — Retains sentences matching distinguishing terms in the current question, including exact values and punctuation, before filling the remaining sentence budget with TF-IDF ranking. Each omitted span is marked at its source position so separated passages do not appear adjacent. Marker overhead is included in token counts, and output that would grow passes through unchanged. Query evidence may exceed the budget; the LLM text pass is bypassed when query terms are present, and the optional ML pass protects matching sentences. Disable with `CompressConfig(query_aware=False)`. Matching uses Unicode words, canonical accent normalization, and case folding while keeping source evidence unchanged. Two-character non-stopwords, single Unicode letters outside the stopword list, uppercase two-letter code/acronym cues, and quoted short ASCII identifiers are retained as query signals. This is lexical matching, without translation or language-specific word segmentation.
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

SDK configuration validates `disabled_phases` as an array of non-empty strings
before committing calibration changes. A rejected field shape cannot reset learned
calibration or clear cached candidates; valid calibration changes still do both.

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
byte limit; metadata and Python object overhead are additional. Explicit retrieval
keys must contain 1–64 lowercase hexadecimal characters; invalid keys are
rejected before admission or eviction. Marker parsing follows the same length
limit and does not resolve a hexadecimal prefix of a longer invalid identifier.
Proxy retrieval arguments must be unambiguous JSON with a compatible key and
no more than 4,096 characters. Malformed, duplicate-key, nonstandard-constant,
or oversized arguments return a tool error while valid sibling calls continue.
References can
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
Query tokens containing decimal digits remain evidence signals even when they
occur in most records. A rare generic question word cannot displace a repeatedly
mentioned identifier such as `batch079`. This can retain more context; ordinary
shared field names still use frequency-based filtering.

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

Automatic budgets use 80% of a recognized model's documented API context window.
The following entries were verified against official model pages on 2026-11-10:

| API model | Context window | Automatic target |
| --- | ---: | ---: |
| [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra), [GPT-6.1 Sol](https://developers.openai.com/api/docs/models/gpt-6.1-sol), [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra), [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) | 1,050,000 | 840,000 |
| [GPT-5](https://developers.openai.com/api/docs/models/gpt-5), including `gpt-5-2025-08-07` | 400,000 | 320,000 |
| [GPT-4.1](https://developers.openai.com/api/docs/models/gpt-4.1), including `gpt-4.1-2025-04-14` | 1,047,576 | 838,060 |

Unknown IDs retain the conservative 25,600-token target, subject to `min_budget`.
Entries match exact IDs; custom deployment names do not inherit a family limit.
Pass `target_budget` for deployment-specific limits or a smaller desired budget.
These are context-planning estimates, independent of model availability and
provider billing/token counting.

When retrieval storage is supplied, budget retries write to isolated store
snapshots. Only the selected candidate's references are published to the live
store, including existing markers that remain in its output. Marker discovery
covers native input/output text blocks and block-form tool results. Unsupported
block types and malformed `parts` containers are skipped without hiding valid
sibling markers. If publication cannot preserve active references within storage limits,
the original conversation is returned with a warning.

Budget retries validate numeric controls before tokenization: `text_keep_ratio`
and `retention_threshold` must be finite numbers from 0 through 1, and
`size_bias` must be finite and positive. Configurations and per-call overrides
reject booleans, strings, nulls, and nonfinite values without mutating caller
configuration.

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
Matched-budget benchmark reports also expose `policy_protection_by_fixture` in
metadata and a Markdown policy-cost table. A cost above target explains a known
floor; a lower cost does not establish feasibility because other retention rules
and request framing still apply.

`metadata["budget_constraints"]` reports the policy-protected message indices,
their estimated token count, whether those messages alone exceed the target, and
the budget remaining after their cost. It uses the original conversation's token
protocol and honors `risk_policy_enabled=False`. This diagnoses one source of an
unmet budget; query retention, recent-message protection, and other overhead can
also prevent fitting when the protected-message estimate is below the target.
It does not measure provider billing or weaken protection to force a fit.
If every message is protected by policy, the budget loop stops after one validated
attempt. Mixed conversations still retry so unprotected content can shrink even
when protected content alone exceeds the target. `metadata["budget_stop_reason"]`
is `budget_met`, `all_messages_policy_protected`, `iteration_limit`, or
`retrieval_publication_failed` if a selected retrieval-backed candidate is discarded.

The content router's LRU cache preserves complete compressor results, including
content type and validation metadata. Entries are isolated by content, model,
and source hint; query-aware requests continue to bypass it. Direct router users
can set `ContentRouter(cache_size=512, cache_max_bytes=16 * 1024 * 1024)`.
Either capacity set to zero disables storage. The byte limit counts UTF-8
key/value payloads; Python container overhead is additional. Oversized results
are returned normally without being cached. `get_stats()` exposes payload usage
and both limits.

The per-compression content cache is also bounded: 2,048 entries and 8 MiB of
retained key/value strings, measured with `sys.getsizeof`. Oversized values bypass
admission, and LRU eviction respects both limits. Access and accounting are locked
because message compression can run on parallel workers. Dictionary and tuple
overhead remains bounded by the entry limit.
The outer compression cache namespaces results by phase instance and model, so
reusing a phase across models or sharing a cache between configured phases cannot
reuse another phase's output. Query-aware calls continue to bypass this cache.
The router bypasses cache-key construction for query-aware compression. Other
router calls hash length-delimited content, model, and source-hint fields directly,
avoiding a full JSON-escaped input copy while preserving cache isolation.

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

Historical plain `text`, `input_text`, and `output_text` blocks use the same
compression path as scalar text. Block order, images, tool-result blocks, and
message metadata remain intact. Text blocks with annotations, citations, or other
additional fields pass through unchanged because their metadata may reference
source positions. Protected messages and the recent-message window still apply.
Query context carries across adjacent plain text blocks, so an “Its destination…”
continuation can remain protected after a preceding block names the queried item.
Explicit sentence protections reach both sentence selection and the ML pass;
background in the continuation block can still shrink. Opaque blocks break this
context chain, and conditioned results bypass the compression caches.

Query extraction reads both `text` and native Responses `input_text` blocks in
the newest user message. Image metadata and malformed non-string text fields do
not become query terms. An opaque newest request produces no textual query signal
rather than reusing an older user's question.

Query-aware text retention also keeps immediately following sentences beginning
with English backward-reference pronouns such as “it”, “its”, and “they”, including
contiguous chains. One leading English connector such as “However,”, “But”, or
“Therefore,” may precede the pronoun; the connector alone does not protect an
unrelated named subject. Explicitly protected sentences seed the same continuation
protection, including when no query terms are supplied. Native text blocks carry
this protection across adjacent text blocks; opaque blocks end the chain.
A final check restores the original text body if structured routing or an embedded
JSON rewrite removes explicitly protected sentences or their reference chains. This preserves constraints
that do not repeat the queried name.
The optional ML final pass uses the same protected-sentence selection, so it
cannot remove those continuation sentences after TF-IDF/MMR retained them.
The downstream ML pass protects all remaining query matches rather than choosing
new distinguishing terms from the reduced text. Changed term frequencies cannot
reclassify first-pass query evidence as removable background; this can reduce the
additional savings available to ML.
It is a conservative lexical cue, not general coreference resolution; additional
retained evidence may make a tight budget infeasible.

The pipeline skips ANSI presentation cleanup when query terms or explicit
sentence protections are present. Escape sequences inside retained literals stay
exact in both scalar text and native text blocks; unconditioned terminal cleanup
remains available.

Text compression preserves spaces and tabs inside selected sentences, including
quoted values. Short inputs and documents whose sentences are all retained pass
through unchanged, preserving their original layout. Selecting a subset still
joins sentence fragments with newlines and marks omitted spans.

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

Punctuation-bearing language names `C++`, `C#`, and `F#` remain whole query
terms rather than collapsing to single letters. Matching is caseless and requires
identifier boundaries; `C++` does not match `C++17`, `C`, or `prefix_C++`.

With the default risk policy, earlier direct user text containing explicit
constraint phrases (`must`, `never`, `do not`, `should not`, their common
contractions with straight/typographic apostrophes, `only if`, `use only`, or
`only use`) remains
exact across phases, including native text blocks. Tool-result blocks do not
become user instructions merely because their payloads contain those words.
This is a conservative English lexical rule, not a complete instruction detector;
`risk_policy_enabled=False` disables policy protection.

Query extraction skips unsupported or malformed content-block types while
still reading valid sibling text blocks. If the latest user message contains
no usable text, it does not reuse an older question. Provider payloads remain
unchanged. The rewrite pass likewise preserves malformed assistant blocks as
opaque data while compressing eligible sibling text.

Unquoted single Unicode letters outside the stopword list also survive query
extraction: “What is x?” retains evidence for the token `x`, without matching
`x2`, `prefix_x_suffix`, or longer words. This supports short code/math variable
questions, including Greek variables such as `α` and `λ`, while ordinary
English articles and pronouns remain filtered. Visually similar letters from
different scripts do not match each other.

Unquoted single-digit decimal identifiers are retained too: “order 7” can select
that record instead of protecting every row containing “order”. Matching remains
whole-word and script-literal: `7` does not match `73` or `prefix_7_suffix`, and
Unicode decimal forms are not transliterated into one another.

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

The CLI is also available as `python -m legroom`, using the same commands and
options as the installed `legroom` executable. For example, run
`python -m legroom expand packed.json -o restored.patch`.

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

Conversation JSON passed to `compress`, or selected with `expand --message-index`,
rejects duplicate object fields, nonstandard numeric constants, and floating-point
overflow. These input checks leave JSON-looking message strings intact. Input and file-output
I/O failures produce normal CLI errors; failed artifact replacement preserves
the existing destination.

### Expand reversible artifacts

CLI file output uses a temporary file in the destination directory and replaces
regular artifact files only after the write succeeds. Failed sync/replacement
leaves an existing destination intact. In-place expansion preserves exact bytes
and existing file permissions; symlinks still target their destination. Standard
output and explicit device/pipe destinations remain streams.

```bash
# Restore a packed diff/table payload, or pass plain content through unchanged.
legroom expand packed.json -o restored.patch

# Select a zero-based message from saved `legroom compress` output.
legroom expand compressed.json --message-index 2 -o restored.patch

# Select a native text block inside that message
legroom expand compressed.json --message-index 2 --block-index 0 -o restored.patch
```

`expand` detects `_legroom_diff`, `_legroom_table`, and versioned record arrays.
Use `--format diff`, `--format table`, or `--format records` to require a particular
codec when the input is packed. Diffs restore exact
UTF-8 bytes, including CRLF and missing final newlines; tables restore exact cell
strings with canonical CSV quoting and record endings. The command writes raw
expanded content, without an extra newline or JSON wrapper.

The output-character cap also applies to plain passthrough content and selected
native text blocks. It counts Unicode characters, and oversize output fails before
writing stdout or replacing an existing output file.

Limits must be positive integers and selectors must be nonnegative integers,
including when calling `expand_stdin` directly. Invalid options fail before
input reads or output writes.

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

Tool-schema canonicalization preserves floating-point defaults and constants,
including `1.0` and `-0.0`. The JSON-string helper also retains exact number
spellings, including high-precision fractions and underflow-scale exponents,
while sorting keys. Duplicate fields, nonstandard numeric constants, and
floating-point overflow make that helper return the original string unchanged.

Evaluation JSON includes both the tradeoff `quality_token_frontier` and the
`qualified_quality_token_frontier`. Qualification requires the declared fixture
list to be known and covered exactly once per strategy, every declared task check to pass, every
invariant score to equal 1, and every requested token budget to be met. Markdown
shows both frontier labels. Unknown or incomplete scope does not qualify; an
empty qualified frontier is reported openly. Repeated trials belong inside each
fixture result; duplicate fixture rows do not qualify. Passing these corpus checks does
not establish downstream answer quality or SOTA performance.

Embedded-JSON canonicalization and recursive routing skip quoted literals,
backtick/tilde code regions, and recognized source-code assignments or headers.
This protects JSON-looking program strings from value-changing reordering.
Unquoted JSON data outside those regions can still be processed. These are
conservative exclusions, not a general source-language parser.

The llama.cpp pipeline does not globally collapse whitespace, replace tabs, or
normalize Unicode. Those edits can change literal paths, indentation, quoted
values, and evidence even when text looks similar. JSON key ordering and
formatting outside strings still use the value-preserving JSON canonicalizer.
The standalone `WhitespaceCanonicalizer.normalize` utility preserves source by
default; `allow_lossy=True` explicitly enables display formatting. It neither
stores originals nor supplies CCR restoration, so that formatting is not a
lossless compression transform. The standalone `SequentialNumberNormalizer`
also requires `allow_lossy=True`; its line/index/step placeholders discard the
original coordinates and provide no CCR recovery. The compression pipeline and
proxy preserve those coordinates automatically.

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

### Proxy Server

Legroom includes a FastAPI reverse proxy that compresses context on the fly and serves a live dashboard.
Chat Completions and Responses request bodies must be UTF-8 JSON objects with
unique fields and finite numbers. Duplicate fields (including nested objects),
nonstandard numeric constants, floating-point overflow, and parser-limit failures
return HTTP 400 before compression or forwarding. Decoded lone Unicode surrogates
are also rejected before text hashing; valid escaped surrogate pairs and literal
backslash escape text remain accepted. UTF-8 BOM input is accepted;
JSON-looking text inside a message remains literal evidence. Responses items with
unrecognized `role` or `type` shapes remain opaque and retain their positions;
recognized sibling messages can still compress, and opaque items still count
against an explicit request budget.

Start the proxy:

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
backend configures request handling as follows:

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
- **Literal identifiers remain intact.** The proxy does not automatically enable
  UUID, timestamp, or checksum replacement. SDK configurations can still request
  the experimental `cache_align_enabled=True` transform explicitly; its generic
  placeholders do not retain the original values or distinct-value associations.
- **JSON canonicalization turns on by default**, re-serializing recognized JSON
  with sorted keys and compact formatting outside strings. Numeric spellings,
  signed zero, and literal string whitespace remain exact. Ambiguous JSON spans
  and tool arguments pass through unchanged. This makes supported formatting
  differences stable without treating value changes as cache normalization.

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
provider fields and opaque content blocks round-trip unchanged. Native items
without `role` keep that field absent; existing provider role values are preserved
unless the typed role is explicitly changed. Missing `content`,
`null`, empty text, and block payloads retain their shapes through compression,
thinking compaction, and cross-turn deduplication, including when risk restoration
is disabled. Each enabled
pipeline phase then follows the same `analyze → propose → validate → apply`
contract. Results include `metadata["phase_reports"]` with phase status, token
delta, protected spans, reversibility, latency, confidence, failures, and
phase-specific metadata. Phase execution uses isolated message copies, including
nested provider payloads. Rejected or failed transforms return the unchanged
input even if a phase mutated its working messages before failing. Strict mode
still raises the phase error while preserving caller-owned messages. This
message rollback does not undo a custom phase's external side effects.
The runner checks proposal and applied message containers and includes final
token accounting in that failure boundary. Malformed outputs or payloads that
cannot be counted produce a failed phase report and restore the input; strict
mode raises the original error. Provider extension fields remain unrestricted.
At commit time, `message:N` protected spans must remain exact. Count-preserving
phases retain their positions; phases that insert or remove messages must retain
every protected occurrence in order. A violation rejects the whole phase,
including changes made by a custom `apply()` after proposal validation.
`tool_call:ID` spans likewise preserve every matching result occurrence and its
order for Chat tool messages, Responses function outputs, and Anthropic
`tool_result` blocks. Text beside a protected result block can still be compressed.

The IR assigns provenance and compression-risk labels at the provider boundary.
Pipeline risk assessment reads mapping roles and call metadata directly, using
the same classification rules as the typed IR without copying payload blocks.
System/developer instructions, structured tool calls, opaque provider data, and
the current user turn are restored after every phase if a transform touches
them. Positional restoration rolls back the full candidate when its message count
changes and protected messages cannot be mapped safely. A rolling calibration controller can disable phases whose validated
success or downstream-quality score falls below configured gates; per-request
quality failures roll back the whole candidate. Shadow mode exercises the same
pipeline and reports potential savings without changing the request sent
upstream.

Salience telemetry uses a locked 1,024-entry LRU with full source SHA-256 keys.
Hits refresh recency, and concurrent admission cannot exceed the entry bound.
Its numeric scores remain heuristic telemetry, not downstream quality evidence.
Uncached scoring computes term weights once per distinct word and streams the
position-weighted accumulation, avoiding per-word numeric intermediate arrays.

Shared model-to-encoding lookups use a 128-entry LRU, so arbitrary model aliases
do not grow the resolver cache indefinitely. Token-count caching remains bounded
to 2,048 entries; zero capacity disables storage for custom count-cache instances.
Count-cache keys use the resolved encoding identity and the full source SHA-256.
Aliases sharing one encoding reuse counts; distinct encodings remain isolated.
This shares local estimates, not provider-specific billing or media accounting.

Token counts include protocol framing, roles, tool calls, structured content,
and tool identifiers. Literal tokenizer control spellings such as
`<|endoftext|>` are counted as ordinary source text rather than rejected or treated
as active control tokens. The optional token normalizer and boundary aligner use
the same ordinary-text treatment; normalizer encodings are cached per model.
They use canonical tokenization directly and verify exact text decoding without
rewriting whitespace or looping over per-token normalization candidates. Their
verification uses tiktoken, not a llama.cpp model's native tokenizer or an upstream
cache probe.
Token-normalizer fingerprints now use full SHA-256 over the encoding identity
and complete token sequence, rather than a truncated hash of the first 16 tokens.
The fingerprint format has changed; regenerate previously saved fingerprints
before comparing them with current results.
They are still estimates: providers may use private wire
serialization and media-token accounting.
Native Responses items are included even when their payload is outside `content`:
function-call arguments, function outputs, reasoning items, and unknown item types
are counted as complete serialized objects. This remains a local payload estimate,
including opaque fields whose provider billing treatment can differ.

Cross-turn exact deduplication uses hashes to find candidates and compares the
complete source strings before emitting a pointer. Distinct colliding strings
remain separate, and genuine duplicates reference their own first occurrence.
Exact deduplication runs after content rewrites and retrieval-instruction insertion.
Protected policy/request messages and the configured recent-message window are
excluded from pointer replacement, allowing unrelated duplicates to save tokens
without causing the phase to be rejected.
Pointer block numbers are zero-based indices in the final message list, and their
character counts describe the final retained target rather than an earlier version.
A duplicate becomes a pointer only when that pointer uses fewer estimated tokens
under the requested model. Large byte counts alone do not justify replacement.

## Testing

```bash
pytest tests/ -v
```

Budget targets, minimum budgets, and iteration limits must be positive integers;
boolean, fractional, and nonfinite inputs are rejected at construction. Native
text-block conversations use the same measured retry loop as scalar text while
retaining opaque blocks and the active request.

`compress(..., config=cfg, **overrides)` applies overrides to a per-call copy.
The caller's configuration remains reusable, including across concurrent calls;
a one-call `optimize=False` override does not disable later compression.
Unknown override names raise `ValueError` listing the unsupported options instead
of silently using defaults. Budget-aware calls enforce the same declared config
fields while retaining supported pipeline arguments.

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
in strategy provenance. The [threshold comparison](benchmarks/local-ml-thresholds.json)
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
savings; see [the recorded comparison](benchmarks/local-ml-results.json).
These are offline retention checks, not downstream model-answer measurements.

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
[the suite tests](tests/test_model_answer_suite.py). Metadata stays inert without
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
nonempty `expected_answer` object. The `expected_answer` metadata is never added to prompts.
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

Search compression measures both indented and compact file-group layouts.
Only added display indentation is removed; source body whitespace, zero-padded
line numbers, duplicate occurrences, row order, and diagnostics remain intact.
Query-relevant rows continue to retain their complete path/line/text form.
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
[local inference validation](benchmarks/local-semantic-validation.json) records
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
Text omission markers use `[{n} sentences omitted]`: the count is computed
from omitted sentence units, and removing the former approximation prefix saves
one estimated token per marker in the tested tokenizers. Gap positions and
retained source sentences are unchanged. Full-output inflation checks still
include marker costs.
Lossless JSON record matrices serialize valid Unicode directly rather than
expanding strings into ASCII escapes. Japanese, Arabic, and decomposed accented
values round-trip without normalization; unpaired-surrogate input remains an
unchanged no-op. The main 18-trace corpus includes a complete 30-record Japanese
round-trip check. Its full context compresses from 1,240 to 740 estimated tokens
and fits the 75% target. The earlier 17-trace semantic comparison is frozen in
`benchmarks/semantic-evidence-suite-v1.json` for reproducibility.
Table row-run selection measures compact JSON with the same separators used
for the emitted matrix. This avoids missing beneficial repeated-row encodings
because of a spaced-JSON cost estimate. A 30-row regression table improves from
156 to 137 encoded tokens with exact cells, order, and multiplicity retained;
CSV, TSV, and pipe-delimited inputs are covered. The current 18-trace benchmark
has unchanged token and retention outcomes for this adjustment.
Record constant detection compares parsed JSON values directly rather than
serializing each field repeatedly. Type distinctions, nested values, signed zero,
and first-seen field order are preserved. A seeded differential test checks the
preceding canonical-serialization decisions; the complete 18-trace benchmark
also retains every trial's output hash. Reproduce local field-detection timing
and allocation measurements with `python benchmarks/benchmark_record_fields.py`.
JSON record packing defers serialization of the fallback source copy until
matrix selection finishes, reducing overlap between large temporary strings.
Local 1,000-record measurements reduce temporary peak allocation from 19.7 to
14.9 MB for constant values and 24.5 to 19.7 MB for varying values, with identical
outputs. These measurements use a warm token cache and exclude input creation;
reproduce with `python benchmarks/benchmark_record_packing_memory.py`.
Unspaced Han/kana queries expose decimal and Latin identifier fragments at
script boundaries. For example, `批次079的校验和是什么？` supplies the exact signal
`079`, and `batch_079のチェックサムは？` supplies `batch_079`. Whole-identifier
matching still rejects `0790`/`batch_0790`; no translation or general native-word
segmentation is performed. The new 19th trace retains checksum evidence that the
query-unaware ablation drops, compressing 1,314→709 estimated tokens. It also has
a source-checked JSON answer task in the eight-task replay suite.
Expected-term retention grading recognizes complete ASCII identifiers at
Han/kana script boundaries, matching the compressor's evidence matcher. It
still rejects longer identifiers and embedded ASCII substrings, and removes
the active question before grading. This avoids marking an unchanged native
source line as missing simply because its identifier touches surrounding prose.
The native checksum fixture checks `ZQK_8841` directly as well as the exact source
line. These remain heuristic retention checks, separate from model-answer replay.
