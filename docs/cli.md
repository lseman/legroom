# Command line and agent integrations

## CLI

The CLI is also available as `python -m legroom`, using the same commands and
options as the installed `legroom` executable. For example, run
`python -m legroom expand packed.json -o restored.patch`.

```bash
echo '[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi!"}]' | legroom compress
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
rejects duplicate object fields, nonstandard numeric constants, unpaired Unicode surrogates, and floating-point
overflow. These input checks leave JSON-looking message strings intact. Input and file-output
I/O failures produce normal CLI errors; failed artifact replacement preserves
the existing destination.

### Diagnose prompt cache misses

Run a local audit on a JSON message array. Omit the input file to read stdin.
Supply an earlier array to see where the two conversations diverge.

```bash
legroom audit-cache current.json --previous previous.json
```

```python
from legroom import audit_cache

previous = [{"role": "system", "content": "Request req-12345678"}]
current = [{"role": "system", "content": "Request req-abcdef12"}]
report = audit_cache(current, previous=previous)
assert report.shared_prefix_messages == 0
assert report.findings[0].kind == "hex_prefix"
```

The audit scans strings and text blocks in message `content` and native
`function_call_output` results (the `output` field) for UUIDs, timestamps,
hex identifiers, epoch-like numbers, and PID suffixes. It reports counts
and the first character offset per category in each block. All indices start
at zero. The report omits prompt text and matched values.

A match can be stable across turns. Check the first differing message before
moving per-request metadata behind reusable instructions. The prefix count
compares whole parsed messages including field order and opaque fields.
Provider templates, tokenization, and actual cache hits are outside this check.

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

# Select a text block in content or in a function_call_output output array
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
# Equivalent: python -m legroom.integration.sdk_worker
```

Each stdin line is a request and each stdout line is its correlated response:

```json
{"id":"1","method":"compress","model":"gpt-4o","messages":[{"role":"user","content":"Hello"}],"config":{"protect_recent":2}}
```

For a successful `compress` request, read the compressed messages from
`stats.metadata.messages` and the token counts from `stats.tokens_before` and
`stats.tokens_after`. The response includes the request `id` and `ok: true`.
If a request fails, check `error` and `ok: false`. The worker echoes the ID
when it can parse the request and stays alive for subsequent requests.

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

### Local MCP server

Install the optional MCP dependency with `pip install 'legroom[mcp]'`.
For a stdio client, use this server entry (use the absolute executable path
if the client runs outside your virtual environment).

```json
{
  "mcpServers": {
    "legroom": {"command": "legroom", "args": ["mcp", "serve"]}
  }
}
```

Call `legroom_compress` with `text` and an optional `model`. Changed text
gets a `retrieval_id` for `legroom_retrieve`. An unchanged result has a null
ID. `legroom_stats` shows cache usage and evictions. Originals live in memory
until eviction or server exit, with limits of 1,000 entries and 64 MiB
including compressed text. These tools run only when the client calls them.

### Launch Claude Code or Codex

```bash
legroom wrap claude
legroom wrap --uncached-input-price 2.50 codex
legroom wrap --no-savings codex exec "Review the latest changes"
```

Install the agent separately. Codex uses `OPENAI_API_KEY` when set; otherwise it
uses your existing ChatGPT login (`codex login`). Subscription requests go to
the ChatGPT Codex backend through an HTTP Responses provider. Claude Code uses its gateway authentication and
`ANTHROPIC_BASE_URL`. Each launch starts a proxy on a temporary loopback port,
forwards the client's authentication, and stops the proxy when the agent exits.
No agent config files are edited. Put Legroom options before the agent name.
All following arguments go to the agent.

By default the wrapper uses the corresponding provider API, honoring
`OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL` when set. Use `--target` for a
trusted upstream base URL. The upstream receives the client's credentials.

### Persistent savings

```bash
legroom savings
legroom savings --json
legroom proxy --savings-db ./usage.db --uncached-input-price 2.50
legroom savings --savings-db ./usage.db
```

Wrapped sessions share `$XDG_STATE_HOME/legroom/savings.db` (by default
`~/.local/state/legroom/savings.db`). Pass `--no-savings` to disable recording
or `--savings-db PATH` to choose another file. Standalone proxy recording is opt-in.

SQLite stores daily UTC totals without prompts, keys, or request identifiers.
The ledger counts completed HTTP 2xx requests with recognized message views
while compression is enabled, excluding shadow mode. It estimates input tokens
before and after forwarding changes, including request overhead. Cost uses
each request's supplied USD price per million uncached tokens. Zero or omitted
prices are unpriced. The report shows priced request counts. Estimates exclude
cache discounts, output tokens and follow-up retrieval requests. Claude token
counts use a local approximation.
