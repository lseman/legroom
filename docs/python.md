# Python API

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
schema version 2; older and unversioned state is discarded.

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
not save tokens. Truncation and sampling options have been removed.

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
duplicate counts. Version-1 tagged record artifacts are rejected; version 2
retains count validation without prose summaries.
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
Unprofitable patches pass through unchanged. Context-removal and hunk-merging
options have been removed.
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
selected model's preset values for `protect_recent`, compression threshold.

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
and `retention_threshold` must be finite numbers from 0 through 1.
Configurations and per-call overrides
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
`CompressConfig.text_keep_ratio`. JSON matrices remain lossless. The text keep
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
execution or a full HTML5 DOM model. HTML deduplication options have been removed.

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

### Adaptive selection for numbered records

For targeted lookups in repetitive text, opt in with the following configuration.

```python
config = CompressConfig(text_selection_strategy="adaptive")
result = compress(messages, config=config)
```

When at least 12 sentences contain a run of numbered records and the query
matches evidence in the document, Legroom checks adjacent sentences. It can
omit a middle record when the same decimal fields advance by one on both
sides and every other character stays identical. The selection keeps run
boundaries, irregular records, protected evidence and its immediate neighbors.
Omission markers show where records were removed.

Adaptive selection can retain fewer sentences than `text_keep_ratio` requests.
It falls back to TF-IDF when no evidence matches or the proposed selection
would retain at least the normal sentence budget. That fallback uses ordinary
ranking and can omit irregular records. Use the default strategy or preserve
the source when later questions may require individual values from omitted
rows. A ratio of 1.0 with no sentence cap disables sentence selection.

See the [local model comparison](../benchmarks/adaptive-replay.md) for the
tested tasks, exact-answer grades and limitations.

### Semantic selection for repetitive prose

Install the optional dependencies with `pip install 'legroom[ml]'` and follow
the [MiniLM setup and benchmark instructions](../benchmarks/prose-replay.md).
Then configure sentence selection independently of cross-turn deduplication.

```python
config = CompressConfig(
    text_selection_strategy="semantic",
    semantic_dedup_model_path="models/minilm-l6-v2/model.onnx",
    semantic_dedup_vocab_path="models/minilm-l6-v2/tokenizer.json",
)
result = compress(messages, config=config)
```

This experimental strategy compares similar sentences within one plain-text
passage of up to 256 sentences. It considers simple ASCII prose with the same
opening two words and substantial word overlap. A later sentence can be omitted
only when its cosine similarity to a retained sentence reaches the greater of
0.96 and `semantic_dedup_threshold`. Numbers, negation, selected time and
constraint words, query matches, their immediate neighbors and recognized
backward references receive additional protection. Distinct facts can still
look similar, so preserve original records when every detail matters.

This selector keeps unmatched sentences even above the normal keep ratio or
sentence cap. A ratio of 1.0 with no cap bypasses selection. Missing model
resources or unusable embeddings leave affected sentences in place. Other
enabled pipeline transforms still apply. Session and tokenizer reuse avoids
loading the same files on each call. Embedding caches stay instance-local.

### Redundancy-aware selection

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

## Configuration and validation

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
