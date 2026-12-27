# Proxy server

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

## Proxy configuration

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

## Using the proxy as a drop-in replacement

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

## Proxy options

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
| `--mode` | `token` | `token` compresses full history; `cache` compresses only the live item and resends earlier items as they were first sent |
| `--backend` | `openai` | Target inference backend: `openai` or `llama_cpp` (see below) |
| `--provider-cache` | `off` | Provider prompt-cache policy: `off`, `implicit`, or `explicit` |
| `--prompt-cache-key` | derived | Stable explicit-cache key; caller-supplied request fields take precedence |
| `--prompt-cache-ttl` | provider default | OpenAI extended prompt-cache retention (`24h`, `openai` backend only) |
| `--shadow-mode` | false | Evaluate compression and potential savings without changing outbound context |
| `--uncached-input-price` | `0` | USD per million uncached input tokens |
| `--cache-write-price` | `0` | USD per million cache-write input tokens |
| `--cache-read-price` | `0` | USD per million cache-read input tokens |

The proxy compresses `POST /v1/chat/completions`, message-shaped
`POST /v1/responses` requests, and successful user-side tool results in
`POST /v1/messages`. For Anthropic, ordinary user text, tool errors, signed
thinking blocks, system instructions, and file reads stay intact. Other paths, methods, and bodies are forwarded
byte-for-byte, including binary and non-JSON payloads.

Each Anthropic tool result is compressed for the user request that preceded it,
so a new question does not rewrite earlier results.

Cache mode remembers what it sent in memory. After a proxy restart, or once old
entries are evicted, earlier items revert to their original text, which causes
one provider cache miss from that point.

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

## llama.cpp backend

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

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | API key for OpenAI (fallback for `--api-key`) |
| `ANTHROPIC_API_KEY` | — | API key for Anthropic (fallback) |
| `LEGROOM_API_KEY` | — | Generic API key (fallback) |
| `LEGROOM_TARGET_URL` | `http://127.0.0.1:8080/v1/chat/completions` | Target LLM API URL |

## Dashboard API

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

## Architecture

The proxy listens on `127.0.0.1:8888` by default and forwards compressed traffic to your OpenAI-compatible server at `127.0.0.1:8080`:

```
Client → Proxy (127.0.0.1:8888) → OpenAI Server (127.0.0.1:8080)
```
