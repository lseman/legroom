# Compression pipeline

## How it compresses

- **SmartCrusher** — Defaults to lossless matrices for contiguous JSON record groups: constant fields appear once and varying fields retain complete per-row values. Record order, duplicate counts, nested values, and long strings survive. Metadata-key collisions bypass factoring; duplicate object keys and numbers that cannot round-trip at their original precision retain the original text.
- **CacheAligner** — Explicit opt-in replacement of recognized UUIDs, timestamps, hashes, and other identifiers; disabled by default because those literal values may be task evidence
- **JsonCanonicalizer** — Auto-enabled for `llama_cpp` backend; canonicalizes embedded JSON and tool call arguments (key ordering and formatting outside strings, preserving numeric spellings and literal values) so the tokenized output is identical turn-over-turn
- **ToolSchemaCanonicalizer** — Auto-enabled for `llama_cpp` backend; canonicalizes the `tools` field in request bodies (sorted keys and compact formatting while preserving numeric types and signed zero). Tool definitions are often 10-50KB sent in full every request — two requests with the same schema but different key ordering tokenize differently and bust the KV cache
- **SequentialNumberNormalizer** — Standalone lossy display utility requiring `allow_lossy=True`; source line numbers, indices, and steps remain intact in the default pipeline
- **ThinkingCompactor** — Removes leading `<think>...</think>` blocks from assistant messages while retaining tool evidence and inline examples
- **Failure retention** — Plain-text selection pins lines reporting errors, failures, or exit codes, with their indented detail lines and stack frames. Failures that differ only in digits are pinned three times. Matching is lexical, so failures worded differently can still be omitted.
- **Source retention** — Line-numbered file listings and text that looks like code or configuration pass through exactly. Detection is heuristic. The proxy also leaves results of `Read`, `read`, and `read_file` tools unchanged.
- **Repeated lines** — Four or more identical adjacent lines in plain text become one line and a count, unless the current question matches them.
- **Log grouping** — Recognizes ISO timestamps with a `T` or space, bracketed fields, and Python's `time - logger - LEVEL - message` layout. Messages differing only in `key=value` fields or standalone numbers are grouped. Long value lists are truncated; numeric ones also show their minimum and maximum.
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
- **ML Compressor** — Kompress-v2-base ONNX model for token-level retention scoring
- **CCR (Compression Cache Retrieval)** — Reversible compression with a retrieval tool, so compressed content can be pulled back on demand instead of being lost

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
pipeline phase runs one transform followed by central validation. Results include `metadata["phase_reports"]` with phase status, token
delta, protected spans, reversibility, latency, confidence, failures, and
phase-specific metadata. Phase execution uses isolated message copies, including
nested provider payloads. Rejected or failed transforms return the unchanged
input even if a phase mutated its working messages before failing. Strict mode
still raises the phase error while preserving caller-owned messages. This
message rollback does not undo a custom phase's external side effects.
The runner checks the transformed message container and includes final token
accounting in that failure boundary. Malformed outputs or payloads that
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

## Format details

YAML compression is conservative: comments, scalar values and styles, explicit
tags, anchors, duplicate keys, list order, and document boundaries survive.
Only whitespace candidates with an identical YAML scanner token stream and a
strict token saving are accepted; malformed input passes through unchanged.
YAML sorting, truncation, and approximate deduplication options have been removed.

Search compression measures both indented and compact file-group layouts.
Only added display indentation is removed; source body whitespace, zero-padded
line numbers, duplicate occurrences, row order, and diagnostics remain intact.
Query-relevant rows continue to retain their complete path/line/text form.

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
and fits the 75% target.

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
