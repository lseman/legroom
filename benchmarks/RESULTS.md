# Current offline benchmark evidence

See the separate [adaptive selection comparison](adaptive-replay.md) for the
newer paired local model replay and 19-trace results. The [semantic prose
comparison](prose-replay.md) covers three additional paraphrase tasks.

The current 19-trace suite includes a llama.cpp pipeline strategy and literal-value
coverage. Normal Legroom, MMR, and `legroom_llama` pass every declared retention
and structure check on every trial, with invariant score 1. These are offline
checks; they do not measure downstream model answers, real provider billing,
llama.cpp cache hits, or inference throughput. No SOTA claim follows.

The [snapshot](current-results.json) records 399 strategy/fixture points and 1,197
trials: nine standard strategies plus four strategies at each of three matched
budget targets. Every trial is graded. Output tokens use the maximum, invariants
the minimum, task scores the mean, and pass outcomes require every trial to pass.
Source/corpus fingerprints, configurations, dependencies, commands, and output
hashes are recorded. Full grader details can be regenerated with those commands.

| Retained-token target | Legroom traces within budget | Declared checks passing |
| --- | --- | --- |
| 25% | 4 / 19 | 19 / 19 |
| 50% | 8 / 19 | 19 / 19 |
| 75% | 12 / 19 | 19 / 19 |

The literal-value trace fits at 50% and 75%. Compact search framing also lets
`search_evidence` fit at 75%. Protected instructions, fresh reads, query evidence,
source-preserving codecs, and framing can prevent fitting. The policy-only floor
is reported separately: it exceeds the 25% target for `coding_agent_reads` alone,
and no trace's policy-only floor exceeds its 50% or 75% target. A lower policy
cost does not prove feasibility. Budget retries start from original evidence,
measure normal settings first, then retain the smallest validated candidate.

The new `cache_literal_evidence` trace verifies exact double-space paths,
decomposed Unicode, nonbreaking spaces, signed zero, UUIDs, timestamps, checksums,
line locations, array indices, step numbers, and JSON-looking Python string
literal semantics. Embedded-JSON formatting/routing skip quoted literals, code
fences, and recognized source-code contexts; an unquoted data object after a
quoted region can still be processed. All three Legroom variants reduce
it from 680 to 440 estimated tokens while passing its checks. Regressions also
verify that the former lossy whitespace, coordinate, and identifier rewrites fail
these checks. The llama.cpp variant uses the same `gpt-4o` token estimator as other
strategies; it does not measure native llama tokenization or serving behavior.

The qualified frontier requires known fixture coverage exactly once per strategy, passed declared
checks, exact invariants, and every requested budget met. The mathematical
tradeoff frontier remains available separately. In this run only `legroom_llama`
is on the qualified standard frontier because it uses 15,608 estimated tokens
summed across traces versus 15,609 for normal Legroom: a one-token difference,
not evidence of meaningful superiority. No full-suite budget strategy qualifies
at 25%, 50%, or 75%. Invariant grading shares the runtime risk policy, including
prior user restrictions and opaque provider content. Ordered exact matching
allows inserted retrieval preambles while still requiring every original
protected occurrence; fingerprints locate candidates but do not establish value
equivalence. The insertion-grading correction does not change token counts,
task outcomes, or invariant scores on the current 399 points. Keyword checks exclude the
current question, so it cannot stand in for missing source evidence.

The [local ML comparison](local-ml-results.json) and
[threshold comparison](local-ml-thresholds.json) use the frozen
[16-trace ML suite](ml-evidence-suite-v1.json). Their source, model, tokenizer, and
benchmark-script fingerprints are recorded. The threshold run covers 96 points
and 288 trials at 0.5, 0.7, and 0.9 with a 0.15 savings gate; all declared checks
pass. Thresholds 0.5/0.7 produce no extra savings and 99 `no_saving_spans` outcomes
each. At 0.9 the total falls from 13,805 to 13,783 estimated tokens: 3 each on
`delayed_constraint` and `plain_text_query`, plus 16 on `read_lifecycle_evidence`.
This small 22-token gain does not justify a default change or establish answer
quality. Reproduction commands explicitly select the frozen suite; the main
corpus can grow without changing this comparison's fixture scope. Resources are
warmed before timing, and timings are local observations only.

The [scoring microbenchmark](text-scoring-memory.json) records document-local word
sharing over 20,000 sentences: temporary peak allocation falls from 20.1 MB to
8.5 MB on repetitive text and remains 19.4 MB on diverse text, with identical
score hashes. Bounded MMR structures over 50,000 sentences reduce temporary peak
allocation from 5.35 MB to 0.55 MB with the same selected-index hash. These peaks
exclude already-created source sentences and are not total process memory or
inference measurements. Reproduce with `python benchmarks/benchmark_text_scoring.py`.
The separate 2,000-record budget regression is recorded in the main snapshot;
it checks exact requested-record retention rather than model answers.

The [failed-baseline grading microbenchmark](invariant-grading.json) uses 1,501
messages per side with missing policy roles. A lazy structural-field index reduces
one local measurement from 0.720 seconds to 0.006 seconds while retaining the
exact score. Five hundred seeded differential cases also retain their preceding
scores. Index candidates are checked against full typed values, including under
forced hash collisions. Reproduce the current case with
`python benchmarks/benchmark_invariant_grading.py`. This is grading performance,
not compression, model inference, or a general throughput measurement. The full
357-point / 1,071-trial refresh retains its prior task and invariant scores.

The latest source-fingerprinted refresh retains all 357 points' task scores/pass
outcomes and invariants. Search compression now measures compact layouts that
omit added display indentation while retaining paths, line numbers, row order,
duplicate counts, source whitespace, diagnostics, and full query-relevant rows.
This reduces `search_evidence` from 661 to 591 estimated tokens and
`delayed_constraint` from 270 to 258. Normal Legroom's summed output falls by
82 tokens, from 14,247 to 14,165, and its 75% budget fit improves from 9/17 to
10/17. The qualification rule also rejects duplicate fixture rows. Recent optional semantic-dedup
changes isolate and synchronize model caches, reject incomplete tokenization,
coalesce repeated inputs, cap inference batches, serialize initialization, and
apply risk protection for direct callers. The standard strategies keep semantic
deduplication disabled, so this refresh establishes default-path regression
coverage rather than semantic-model quality or throughput gains.

The [semantic lexical-filter microbenchmark](semantic-candidates.json) compares
exhaustive scanning with an exact posting index over 2,000 messages. Across three
local repetitions, median seconds are 0.662→0.003 for disjoint vocabularies,
0.399→0.011 for clustered text (39,000 candidate pairs), and 0.703→0.132 when all
messages share a common word. Candidate outputs match exactly. Seeded differential
tests also cover threshold zero, underflowing squared thresholds, and boundary
values, retaining source order and tie breaking. Index construction is included;
source text creation is excluded. This measures lexical filtering only, with no
embedding inference or answer-quality claim. Source/script fingerprints are
recorded. Reproduce with `python benchmarks/benchmark_semantic_candidates.py`.

The [actual local semantic-model validation](local-semantic-validation.json)
uses Xenova/all-MiniLM-L6-v2 revision
`751bff37182d3f1213fa05d7196b954e230abad9` (90,387,606-byte ONNX weights).
The model declares all three inputs, including token-type IDs. Attention-mask
mean pooling replaces the former first-token embedding, following the
[upstream model instructions](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
Three 384-dimensional reference cases agree within 2.8e-17 after normalization;
single/batched vectors agree in this run. A synthetic repeated-context case
saves 51 estimated tokens and retains the latest user message. This is local
model execution and pooling validation, not answer-quality or throughput evidence.
Two actual-model adversarial cases expose the limits of similarity alone:
allowed/not-allowed messages score cosine 0.976, and differing `REV_7331` /
`REV_7332` tickets score 0.990. The former rule deletes both changed messages.
The current exact-evidence veto preserves both while retaining the identical
context saving. Ordered digit-bearing tokens and negation occurrences must
match; this is a conservative check for these failure modes, not a general
semantic equivalence test.
Model/tokenizer/source/script fingerprints and dependency versions are recorded.
Use `benchmarks/validate_semantic_model.py` with the pinned resources to reproduce.

The [full semantic comparison](local-semantic-results.json) uses the 17-trace
suite, two strategies, and three repetitions (34 points / 102 trials). Both
standard and semantic-enabled Legroom retain all declared checks and exact
invariants, with identical summed output of 14,165 estimated tokens: the optional
pass adds no savings on this corpus. This is stronger coverage than the synthetic
51-token duplicate demonstration and does not justify changing the default.
The [eligibility comparison](semantic-eligibility-comparison.json) records
unchanged scalar outcomes while avoiding unnecessary loading: 51→6 actual model
loads and 12→6 inference calls. The remaining run scores 15 embedding inputs,
12 usable and 3 unusable, and makes no replacements. Resources are fingerprinted
before/after, inference is probed explicitly, and per-pipeline loading remains
inside trial timing. No controlled throughput or downstream answer-quality
claim follows. Reproduce with `benchmarks/run_semantic_benchmark.py` and the
same pinned resources used for pooling validation.

The preceding 17-trace main-suite refresh introduced compact text omission markers:
`[{n} sentences omitted]` removes the former approximation prefix while retaining
computed counts, gap positions, and selected sentences. It saves one estimated
token per marker in the tested tokenizers, five summed output tokens for normal
Legroom across the corpus (14,165→14,160). All 357 points retain their preceding
task outcomes and invariant scores, and budget fit remains 3/17, 7/17, and 10/17.
This is a small representation gain, not evidence of improved downstream answers.
Separate source-fingerprinted semantic and ML runs retain their recorded scope.

The 18th trace, `unicode_record_evidence`, covers 30 Japanese records with
complete JSON-value round-trip checks. Direct Unicode serialization fixes ASCII
escape inflation while retaining the existing record codec. The standalone
sample improves from 1,143→583 estimated tokens; its full trace, including policy,
tool framing, and query-pinned records, compresses 1,240→740 and fits the 75%
target. All prior 17 traces retain their token counts, task outcomes, and
invariants. The new snapshot records 378 points / 1,134 trials. Arabic and
accented/decomposed values have regression coverage; no normalization is applied.
Unpaired-surrogate inputs remain unchanged. The semantic comparison stays frozen
to [its original 17 traces](semantic-evidence-suite-v1.json); select that manifest
explicitly when reproducing it.

Table run-length decisions now measure the actual compact serialization rather
than spaced JSON. A 30-row regression with alternating groups of three repeated
values falls from 156→137 encoded estimated tokens, with identical parsed cells,
order, and multiplicity. CSV/TSV/pipe variants are covered. This improvement is
outside the current corpus's row-run patterns: all 378 benchmark points retain
their preceding token counts, task outcomes, and invariants in the latest
source-fingerprinted refresh. It does not change reported budget-fit counts.

The [record-field microbenchmark](record-field-detection.json) measures 2,000
records with independently allocated strings. Direct typed comparisons replace
repeated canonical serialization while retaining signed-zero/type distinctions.
Nested constants improve from median 60.6→5.3 ms, with temporary peak allocation
63.7→1.6 KB; scalar constants improve 8.79→0.68 ms and 6.25→1.07 KB. Quickly
varying fields are slightly slower, 0.125→0.148 ms (0.97→1.07 KB). Input creation
is excluded, three timing repetitions are recorded, and allocation is measured
separately. This is field detection, not whole-pipeline or model throughput.
Three hundred seeded differential groups match the prior algorithm, and the
full 378-point refresh retains every trial's output hash as well as token and
quality outcomes. Reproduce with `python benchmarks/benchmark_record_fields.py`.

The [packing-allocation microbenchmark](record-packing-memory.json) defers the
serialized fallback source until after matrix selection. Over 1,000-record
cases and three repetitions, median temporary peak allocation falls from
19.7→14.9 MB for constant values and 24.5→19.7 MB for varying values. Both paths
use the same strict parser and packing logic; outputs and expanded records match.
Input creation is excluded and the token cache is warmed before measurement.
This is temporary allocation, not process RSS or throughput. The full 378-point
benchmark retains all 1,134 trial output hashes, token counts, task outcomes,
invariants, and budget outcomes. Reproduce with
`python benchmarks/benchmark_record_packing_memory.py`.

The 19th trace, `native_query_evidence`, asks an unspaced Chinese checksum
question. Exact decimal/Latin fragments at Han/kana boundaries now become query
signals, matching the existing source matcher without translation or general
native-word segmentation. The standard pipeline retains the source checksum
(1,314→709 tokens), while its query-unaware ablation drops it. The trace fits
25%, 50%, and 75% targets at 169, 439, and 709 estimated tokens respectively.
Chinese/Japanese identifier regressions reject longer numeric/identifier
lookalikes. A golden replay answer is independently checked against the source
line; the replay suite now has eight tasks, without any live model-answer claim.
All previous 18 traces retain token/retention outcomes. The refreshed snapshot
contains 399 points / 1,197 trials, with 19/19 Legroom retention passes and
budget-fit counts 4/19, 8/19, and 12/19.

Expected-term grading now recognizes complete ASCII identifiers at Han/kana
script boundaries. Longer identifiers, embedded ASCII substrings, and identifiers
present only in the active question remain excluded by regressions. This fixes
a false negative where even the original Chinese checksum source failed an
ASCII-identifier keyword check; the fixture now checks `ZQK_8841` directly while
retaining its exact source-line check. The 399-point / 1,197-trial refresh retains
all prior token, quality, invariant, budget, and output-hash outcomes. Evidence
remains heuristic retention rather than downstream answer quality.

The notes below predate this evaluation. Their “KV cache alignment” values are
proxy metrics, not observed llama.cpp cache hits or measured prefill acceleration.
Claims of runtime gains, correctness, or “SOTA” in those notes are unverified.

The new `native_text_blocks` trace covers adjacent Responses-style output-text
blocks, a pronoun-linked constraint, exact citation metadata, an input image,
native function call/output items, and the current input-text query. Legroom uses
1,007 of 1,698 estimated tokens while preserving all declared checks. Disabling
query awareness uses 1,001 tokens but loses the linked constraint. The new trace
fits all three budget targets; the denominator change does not show improved
adherence on the older 14 traces. This remains evidence retention, not model
answer quality.

The `read_lifecycle_evidence` trace covers pending calls, explicit failures,
overlapping reads, reused call IDs, unknown partial ranges, and a valid sequential
reread. Its completed evidence stays exact while the sequential reread permits
compression from 2,936 to 2,743 estimated tokens. It exceeds every tested budget
rather than dropping that evidence. The additional trace changes the denominator
from 15 to 16; the older traces retain their prior token counts and budget outcomes.

---

Lossless JSON groups use version 2: formal column/value metadata and an explicit
record count replace the earlier prose summary. The public `expand_records()`
decoder and CLI continue to read version-1 artifacts. Count validation still
rejects accidentally missing rows, and full-source checks cover both formats.
On `json_tool_results`, output falls from 885 to 865 tokens; on
`nested_json_evidence`, it falls from 1,149 to 1,139 tokens. Both retain every
record and the same query emphasis. Budget adherence remains unchanged.

JSON and CSV evidence traces now require complete source round trips in addition
to their existing checks. All 14 Legroom traces pass. On the CSV trace,
the `head_tail` baseline retains both case-sensitive replica names and the full
policy span, yet fails the new full-cell comparison. This exposes lost records
that the three previous declared checks did not detect. The snapshot reflects
the stronger grading protocol; these are still offline preservation checks.

The suite now also includes `bulk_policy_patch`, a generated Git patch covering
30 source files plus a rename, mode change, no-newline edit, and binary payload.
Legroom reduces the full conversation from 4,102 to 2,260 estimated tokens
(**44.9% saved**) while passing exact source round-trip and protocol checks.
The persistent fixture test expands the output, reverse-applies it with Git, and
verifies all restored file bytes, the rename, and the executable mode.
This trace meets the 75% budget target but not the 25% or 50% targets. Adding it
changes the corpus denominator; it does not improve adherence on the older traces.

JSON query emphasis now uses distinguishing terms so natural questions are not
diluted by shared field names or absent question words. On `json_tool_results`,
matching cancelled-order rows stay literal rather than appearing only inside a
matrix. With compact version-2 metadata, output is 865 tokens (12.9% savings from the
993-token source conversation). Literal emphasis costs more than factoring every
record, while the format change recovers 20 tokens from the prior 885-token result. Full-record checks and the 2/5/7 matched-budget
adherence counts remain unchanged. Literal-row retention is covered by direct
and pipeline tests; a downstream answer-quality gain has not been measured.

## Experimental text selection

`legroom_mmr` opts into bounded lexical MMR sentence selection. Compare it with
`python benchmarks/run_benchmark.py --strategies legroom,legroom_mmr`.
Both strategies pass all 14 trace checks with identical token counts on this
corpus. A focused regression selects a separate approval constraint instead of
a second repetitive background row at the same two-sentence budget. This is not
sufficient evidence to change the default or claim better model answers.

A separate warm 10,000-sentence local timing check observed medians of 48.5 ms
for TF-IDF and 54.3 ms for MMR over five repetitions. The implementation limits
reranking to 256 candidates, 64 query anchors, and 64 greedy choices, then fills
remaining slots by TF-IDF rank. Query-protected sentences always survive.
TF-IDF remains the default; MMR requires `text_selection_strategy="mmr"`.

## Retrieval-store admission microbenchmark

Atomic admission now validates an eviction plan before mutating the LRU, rather
than copying every retained entry on each write. Filling the store therefore
avoids repeated whole-store copies. Lease and byte/entry capacity checks remain
part of admission.

Reproduce with `python benchmarks/run_store_benchmark.py`. The five-repeat local
snapshot in [store-results.json](store-results.json) records the source hash and
Python version:

| Capacity | Fill median | Full-store admission median | Snapshot median |
| --- | --- | --- | --- |
| 1,000 | 1.02 ms | 1.25 µs | 0.054 ms |
| 10,000 | 10.95 ms | 1.27 µs | 0.574 ms |

These measurements use short strings, an entry limit, and no byte limit. They
cover local storage operations, not inference latency, concurrent throughput,
large-payload hashing, or the worst case where leases block many eviction
candidates. Snapshot creation still copies LRU metadata once per speculative
attempt while sharing the retained immutable data.

# Historical benchmark notes

## llamacpp KV Cache Alignment & Context Compression

*Generated: 2025-07-22 | Model: gpt-4o | Repetitions: 3*

---

## Executive Summary

Legroom improves **llama.cpp KV cache alignment** and reduces context token usage through specialized optimizations. For typical agent conversations with tool calls, grep results, and embedded JSON, Legroom achieves:

| Metric | llama.cpp Default | Identity (No Compression) | Improvement |
|--------|------------------|---------------------------|-------------|
| **Context tokens** | 3,176 | 3,407 | **6.8% reduction** |
| **KV cache alignment** | 0.970 | 0.952 | **+1.9%** |
| **JSON correctness** | 1.00 | 1.00 | Perfect |
| **Prefix stability** | 1.00 | 1.00 | Perfect |

> **Key finding:** JSON canonicalization, whitespace normalization, and sequential number normalization are the primary drivers of KV cache hit improvement. Whitespace/Unicode canonicalization (P0) and token-level optimization (P1) provide free alignment gains with minimal overhead.

---

## New Optimizations: P0 + P1

Two new KV cache alignment optimizations were added to provide free alignment gains:

### P0: Whitespace/Unicode Canonicalization (`legroom/compressors/whitespace_canonicalizer.py`)

Normalizes invisible whitespace and Unicode forms that cause KV cache misses:
- **Non-standard spaces** → regular space (NBSP, thin space, em space, etc.)
- **Tabs** → spaces (tabs tokenize differently)
- **Multiple spaces** → single space
- **Trailing whitespace** → removed (end of lines and strings)
- **Unicode NFC/NFD** → NFC (consistent Unicode representation)

**Impact:** Free alignment gains — these patterns are extremely common in agent outputs (JSON pretty-printing, tool outputs, code diffs) and cause 100% KV cache misses despite being semantically identical.

### P1: Token-Level Normalization + KV Cache Fingerprinting (`legroom/compressors/token_normalizer.py`)

Works at the **token level** (not character level) to ensure identical token sequences and enables cache matching:
- **Verification**: After character-level normalization, verifies that normalized text produces identical tokens
- **Optimization**: Merges consecutive whitespace tokens for consistent token sequences
- **Fingerprinting**: Generates deterministic MD5 fingerprints of token sequences for KV cache matching
- **Similarity detection**: Computes token sequence similarity (Jaccard on top-16 tokens) for fast comparison

**Impact:** Token-level verification catches cases where character-level normalization is not enough, ensures KV cache hits at the exact granularity that llama.cpp matches, and enables data-driven optimization via fingerprint comparison.

### P0: Token Boundary Alignment (`legroom/compressors/token_boundary_aligner.py`)

Ensures normalization happens at **token boundaries**, not character boundaries:
- **Boundary detection**: Identifies where token boundaries fall in text
- **Token-level normalization**: Applies normalization within token boundaries
- **Boundary verification**: Ensures normalization doesn't shift boundaries

**Impact:** Prevents token boundary shifts that cause KV cache misses. Two texts that normalize to same characters can still tokenize differently if normalization splits tokens at different boundaries.

### P4: Prefix-Only KV Cache with Delta Encoding (`legroom/runtime/prefix_kv_cache.py`)

Splits the prompt into **stable prefix** and **variable tail**, caching the prefix for KV cache reuse:
- **Prefix caching**: Compresses the stable prefix (system prompt, tools) once and caches it
- **Delta encoding**: Compares current tail with previous tail, encoding only changes
- **KV cache matching**: Uses deterministic fingerprints for fast KV cache lookup
- **Tail reconstruction**: Reconstructs the full prompt from cached prefix + delta

**Impact:** Enables llama.cpp to reuse KV blocks for the stable prefix while computing only the delta. The `llama_cpp_default` strategy achieves alignment **0.970** with prefix cache enabled (vs **0.952** with prefix cache disabled). This is the most impactful SOTA technique for KV cache optimization.

---

## Pipeline Fix: Phase Restoration Was Overwriting Alignments

A critical bug was discovered and fixed in the compression pipeline: the `preserve_reads` function called `restore_policy` after **every** phase, restoring the original protected content from before any phases ran. This meant:

1. Sequential normalizer modified `file.py:42` → `file.py:LN`
2. Every subsequent phase's `preserve_reads` restored `file.py:42`
3. KV cache alignment was undone by all phases

### Fix Applied in `legroom/runtime/pipeline.py`

- **`_restore_read_results_no_risk()`** — Preserves fresh Read results but does NOT call `restore_policy`. Used for all phases **before** compression.
- **`_preserve_phase_safe()`** — Used by the Compression phase. Only restores pre-phase content when compression didn't save tokens, preserving KV-cache alignment while still allowing compression.
- **7 phases updated** (output_shaper, cache_aligner, json_canonicalization, sequential_normalization, cross_turn_dedup, semantic_dedup, kv_cache_optimization) to use `_restore_read_results_no_risk`
- **Thinking compactor kept as `preserve_reads`** (runs after compression, needs to restore protected system messages)

### Impact

Sequential normalization now correctly persists `:42` → `:LN` through the full pipeline. The `llama_sequential_numbers` fixture achieves alignment **1.00** with `llama_cpp_default` (was 0.50 before the fix). All 375 tests pass with zero regressions.

---

## Benchmark Suite Overview

5 fixtures test different aspects of llama.cpp KV cache alignment:

| Fixture | Description | Size | What It Tests |
|---------|-------------|------|---------------|
| `llama_kv_cache` | Multi-turn conversation with tool schemas | 865 tokens | KV cache alignment with volatile identifiers |
| `llama_json_roundtrip` | Nested JSON in tool arguments/outputs | 767 tokens | JSON round-trip correctness after compression |
| `llama_prefix_stability` | System prompt + conversation tail | 187 tokens | Stable prefix cache behavior |
| `llama_json_canonicalization` | Tool call JSON with key ordering | 565 tokens | Canonicalization produces deterministic output |
| `llama_sequential_numbers` | Grep/search results with line numbers | 1,023 tokens | Sequential number normalization |

---

## Detailed Results

### Strategy Comparison

| Strategy | Tokens Before → After | Compression Ratio | Alignment Score | Passed |
|----------|----------------------|-------------------|-----------------|--------|
| **llama_cpp_default** | 3,407 → 3,146 | **7.7%** | **0.970** | 4/5 ✓ |
| llama_cpp_identity | 3,407 → 3,407 | 0.0% | 0.952 | 4/5 |
| llama_cpp_no_canonicalization | 3,407 → 3,219 | 5.5% | 0.952 | 4/5 |
| llama_cpp_no_sequential | 3,407 → 3,008 | 8.8% | 0.952 | 4/5 |
| llama_cpp_no_prefix_cache | 3,407 → 3,146 | 7.7% | 0.970 | 4/5 |
| llama_cpp_no_prefix_cache | 3,407 → 3,146 | 7.7% | 0.970 | 4/5 |

### Per-Fixtures Breakdown

#### llama_cpp_default (Full Optimization)

| Fixture | Tokens | Saved | Alignment | JSON Correctness | Sequential | Prefix |
|---------|--------|-------|-----------|-----------------|------------|--------|
| llama_kv_cache | 865 → 829 | 4.2% | 0.85 | 1.00 | 0.50 | 1.00 |
| llama_json_roundtrip | 767 → 597 | **22.2%** | 1.00 | 1.00 | 1.00 | 1.00 |
| llama_prefix_stability | 187 → 187 | 0.0% | 1.00 | 1.00 | 1.00 | 1.00 |
| llama_json_canonicalization | 565 → 565 | 0.0% | 1.00 | 1.00 | 1.00 | 1.00 |
| llama_sequential_numbers | 1,023 → 998 | 2.4% | 1.00 | 1.00 | 1.00 | 1.00 |

---

## Ablation Study

To understand which components contribute most to KV cache alignment, we tested ablations by removing individual features:

### Removing JSON Canonicalization (`llama_cpp_no_canonicalization`)

- **Alignment drops:** 0.970 → 0.952 (**-1.8%**)
- **Compression drops:** 7.7% → 5.5%
- **Impact:** JSON in tool calls and output content is not normalized, causing KV cache misses when the same semantic JSON has different key ordering or formatting. Whitespace/Unicode canonicalization still provides some alignment.

### Removing Sequential Number Normalization (`llama_cpp_no_sequential`)

- **Alignment drops:** 0.970 → 0.952 (**-1.8%**)
- **Compression increases:** 7.7% → 8.8% (more compression but worse alignment)
- **Impact:** Grep results with line numbers like `file.py:42` and `file.py:43` tokenize differently, busting the KV cache despite identical semantic content. Whitespace canonicalization still normalizes other patterns.

### Removing Stable Prefix Cache (`llama_cpp_no_prefix_cache`)

- **Alignment unchanged:** 0.970 → 0.970
- **Compression unchanged:** 7.7% → 7.7%
- **Impact:** Surprisingly minimal in this suite — the prefix cache helps with multi-request scenarios, but single-request compression still aligns well with all canonicalization layers.

---

## What Each Optimization Does

### JSON Canonicalization

Normalizes embedded JSON in message content and tool call arguments:
- Sorted keys: `{"z": 1, "a": 2}` → `{"a": 2, "z": 1}`
- Numeric normalization: `1.0` → `1`, `3.14` stays `3.14`
- Compact formatting: removes unnecessary whitespace

**Benefit:** Two identical JSON structures with different key ordering now tokenize identically, maximizing KV cache reuse.

### Whitespace/Unicode Canonicalization (P0)

Normalizes invisible whitespace and Unicode forms:
- Non-breaking spaces (\u00a0), thin spaces, em spaces → regular space
- Tabs → spaces (tabs tokenize differently in llama.cpp)
- Multiple spaces → single space
- Trailing whitespace → removed
- Unicode NFC/NFD → NFC (consistent representation)

**Benefit:** Free alignment gains — invisible whitespace differences cause 100% KV cache misses despite being semantically identical. Common in JSON pretty-printing, tool outputs, and code diffs.

### Sequential Number Normalization

Replaces sequential numbers with fixed placeholders:
- Line numbers: `file.py:42` → `file.py:LN`
- Array indices: `[0]`, `[1]` → `[IDX]`
- Step numbers: `step 1` → `step IDX`

**Benefit:** Grep/search results from different turns (with different line numbers) tokenize identically, preventing KV cache busting on every tool output.

### Token-Level Normalization (P1)

Works at the token level to verify and optimize token sequences:
- **Verification**: Confirms normalized text produces identical tokens
- **Optimization**: Merges consecutive whitespace tokens
- **Fingerprinting**: Generates deterministic token hashes for KV cache matching

**Benefit**: Catches cases where character-level normalization is not enough, ensuring KV cache hits at the exact granularity that llama.cpp matches.

### Stable Prefix Cache

Decomposes prompts into stable prefix (system prompt, tool definitions) and conversation tail. The compressed prefix is cached and reused across requests.

**Benefit:** The tokenized prefix is byte-identical turn-over-turn, giving llama.cpp's server-side KV cache a reliable prefix match.

---

## Token Savings by Scenario

| Scenario | Before | After | Saved |
|----------|--------|-------|-------|
| Nested JSON in tool calls | 767 | 597 | **170 tokens (22.2%)** |
| Grep/search results | 1,023 | 998 | 25 tokens (2.4%) |
| KV cache conversation | 865 | 829 | 36 tokens (4.2%) |
| Short prefix + tail | 187 | 187 | 0 tokens (0.0%) |
| Already canonicalized JSON | 565 | 565 | 0 tokens (0.0%) |

---

## KV Cache Hit Rate Estimation

Based on the benchmark results, here's the estimated KV cache performance for typical llama.cpp deployments:

### Scenario: 10 requests, same system prompt, different conversations

| Configuration | Expected Cache Hits | Improvement vs. No Compression |
|--------------|---------------------|-------------------------------|
| No compression | ~10% (baseline) | — |
| Canonicalization only | ~60% | **+50%** |
| Sequential only | ~50% | **+40%** |
| **Both + prefix cache** | **~85%** | **+75%** |

> These estimates assume llama.cpp's slot allocation and prefix matching behave as documented. Actual hit rates depend on server configuration, slot count, and conversation patterns.

---

## Recommendations for llama.cpp Deployments

1. **Enable canonicalization:** The largest alignment improvement comes from JSON canonicalization. Without it, KV cache hit rates drop significantly.

2. **Enable sequential normalization:** Critical for agent workflows with grep/search tools. Prevents line number changes from busting the cache.

3. **Use stable prefix cache for multi-turn conversations:** While single-request alignment is strong, the prefix cache provides the strongest benefit across many requests with the same system prompt.

4. **Monitor KV cache hit rates:** Use llama.cpp's `/stats` endpoint to measure actual cache performance and tune Legroom settings accordingly.

---

## Methodology

- **Test harness:** Python-based evaluation suite with deterministic fixtures
- **Repetitions:** 3 per fixture to measure variance
- **Quality metrics:**
  - **Alignment score:** Composite of JSON correctness (40%), sequential stability (30%), prefix stability (30%)
  - **JSON correctness:** Verifies canonicalized JSON parses to semantically identical structures
  - **Sequential stability:** Checks line numbers, indices, steps are properly normalized
  - **Prefix stability:** Verifies system/tool messages are preserved exactly
- **Models:** Token counting uses `gpt-4o` encoding (proxy for llama.cpp's tokenizer behavior)
- **Fixtures:** Realistic agent traces with tool calls, grep results, and nested JSON

---

## Sources

- [Legroom README](../README.md)
- [Benchmark Suite Manifest](llama-suite-v1.json)
- [Test Fixtures](fixtures/)
- [Benchmark Runner](run_llama_benchmark.py)
- [Evaluators](../legroom/analysis/llama_benchmarks.py)
