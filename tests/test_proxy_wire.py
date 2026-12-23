"""Behavioral tests for the proxy's HTTP wire contract."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from starlette.requests import Request
from starlette.responses import StreamingResponse

from legroom.proxy.headers import filter_request_headers
from legroom.proxy.proxy_server import LegroomProxy


class _BytesStream(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def _request(
    body: bytes,
    *,
    path: str = "/v1/chat/completions",
    method: str = "POST",
    query: bytes = b"",
) -> Request:
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": query,
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        },
        receive,
    )


@pytest.mark.asyncio
async def test_unmodified_request_preserves_original_bytes():
    original = b'{ "model": "gpt-4o", "messages": [] , "emoji": "\xf0\x9f\x94\xa5" }'
    captured: list[bytes] = []

    async def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(await request.aread())
        return httpx.Response(
            200,
            stream=_BytesStream(b'{"ok":true}'),
            headers={"content-type": "application/json"},
        )

    proxy = LegroomProxy(target_url="https://upstream.test/v1/chat/completions")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(original))
    finally:
        await proxy.app.state.http_client.aclose()

    assert response.status_code == 200
    assert captured == [original]


@pytest.mark.asyncio
async def test_mutated_request_is_canonical_utf8(monkeypatch: pytest.MonkeyPatch):
    original = json.dumps(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "🔥 verbose"}]},
        indent=2,
        ensure_ascii=False,
    ).encode()
    captured: list[bytes] = []

    result = SimpleNamespace(
        messages=[{"role": "user", "content": "🔥"}],
        tokens_before=2,
        tokens_after=1,
        transforms_applied=["test"],
        warnings=[],
        metadata={},
    )
    monkeypatch.setattr("legroom.proxy.proxy_server.compress", lambda *args, **kwargs: result)

    async def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(await request.aread())
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    proxy = LegroomProxy(target_url="https://upstream.test/v1/chat/completions")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        await proxy._handle_request(_request(original))
    finally:
        await proxy.app.state.http_client.aclose()

    assert captured == [
        '{"model":"gpt-4o","messages":[{"role":"user","content":"🔥"}]}'.encode()
    ]


@pytest.mark.asyncio
async def test_non_json_response_is_preserved_verbatim():
    payload = b"upstream overloaded\n"

    async def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            stream=_BytesStream(payload),
            headers={"content-type": "text/plain", "x-upstream": "yes"},
        )

    proxy = LegroomProxy(target_url="https://upstream.test/v1/chat/completions")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(b'{"messages":[]}'))
    finally:
        await proxy.app.state.http_client.aclose()

    assert response.status_code == 503
    assert response.body == payload
    assert response.headers["content-type"] == "text/plain"
    assert response.headers["x-upstream"] == "yes"


@pytest.mark.asyncio
async def test_unrelated_tools_do_not_force_a_second_response_read():
    payload = b'{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}]}'
    calls = 0

    async def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, stream=_BytesStream(payload))

    request_body = json.dumps(
        {
            "messages": [],
            "tools": [{"type": "function", "function": {"name": "other_tool"}}],
        }
    ).encode()
    proxy = LegroomProxy(target_url="https://upstream.test/v1/chat/completions")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(request_body))
    finally:
        await proxy.app.state.http_client.aclose()

    assert calls == 1
    assert response.body == payload


@pytest.mark.asyncio
async def test_stream_preserves_status_headers_and_raw_chunks():
    async def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            stream=_BytesStream(b'data: {"error":', b'"slow down"}\r\n\r\n'),
            headers={"content-type": "text/event-stream", "retry-after": "7"},
        )

    proxy = LegroomProxy(target_url="https://upstream.test/v1/chat/completions")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    response = await proxy._handle_request(_request(b'{"messages":[],"stream":true}'))
    assert isinstance(response, StreamingResponse)
    assert response.status_code == 429
    assert response.headers["content-type"] == "text/event-stream"
    assert response.headers["retry-after"] == "7"
    assert proxy._metrics.inflight == 1
    assert b"".join([chunk async for chunk in response.body_iterator]) == (
        b'data: {"error":"slow down"}\r\n\r\n'
    )
    assert proxy._metrics.inflight == 0
    await proxy.app.state.http_client.aclose()


def test_connection_nominated_headers_are_removed():
    filtered = filter_request_headers(
        [
            (b"host", b"proxy.test"),
            (b"connection", b"keep-alive, X-Internal-Hop"),
            (b"x-internal-hop", b"secret"),
            (b"x-end-to-end", b"keep"),
        ]
    )
    assert filtered == [(b"x-end-to-end", b"keep")]


@pytest.mark.asyncio
async def test_responses_input_is_compressed_in_native_document(monkeypatch: pytest.MonkeyPatch):
    seen_by_compressor: list[list[dict]] = []
    captured: list[dict] = []

    def fake_compress(messages, **kwargs):
        seen_by_compressor.append(messages)
        return SimpleNamespace(
            messages=[{**messages[0], "content": "short"}],
            tokens_before=10,
            tokens_after=2,
            transforms_applied=["test"],
            warnings=[],
            metadata={},
        )

    monkeypatch.setattr("legroom.proxy.proxy_server.compress", fake_compress)

    async def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(await request.aread()))
        assert request.url.path == "/v1/responses"
        return httpx.Response(200, stream=_BytesStream(b'{"id":"resp_1"}'))

    body = {
        "model": "gpt-5",
        "input": [{"type": "message", "role": "user", "content": "very long"}],
        "metadata": {"keep": True},
    }
    proxy = LegroomProxy(target_url="https://upstream.test/v1/chat/completions")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(
            _request(json.dumps(body).encode(), path="/v1/responses")
        )
    finally:
        await proxy.app.state.http_client.aclose()

    assert response.status_code == 200
    assert seen_by_compressor == [body["input"]]
    assert captured[0]["input"][0]["content"] == "short"
    assert captured[0]["metadata"] == {"keep": True}


@pytest.mark.asyncio
async def test_cache_mode_freezes_prior_response_items(monkeypatch: pytest.MonkeyPatch):
    compressed_inputs: list[list[dict]] = []
    captured: list[dict] = []

    def fake_compress(messages, **kwargs):
        compressed_inputs.append(messages)
        return SimpleNamespace(
            messages=[{**messages[0], "content": "live-short"}],
            tokens_before=5,
            tokens_after=2,
            transforms_applied=["test"],
            warnings=[],
            metadata={},
        )

    monkeypatch.setattr("legroom.proxy.proxy_server.compress", fake_compress)

    async def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b"{}"))

    prior = {"type": "message", "role": "assistant", "content": "frozen"}
    live = {"type": "message", "role": "user", "content": "live-long"}
    proxy = LegroomProxy(target_url="https://upstream.test", mode="cache")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        await proxy._handle_request(
            _request(
                json.dumps({"input": [prior, live]}).encode(),
                path="/v1/responses",
            )
        )
    finally:
        await proxy.app.state.http_client.aclose()

    assert compressed_inputs == [[live]]
    assert captured[0]["input"] == [prior, {**live, "content": "live-short"}]


@pytest.mark.asyncio
async def test_catch_all_preserves_method_path_query_and_binary_body():
    captured = {}

    async def upstream(request: httpx.Request) -> httpx.Response:
        captured.update(
            method=request.method,
            path=request.url.path,
            query=request.url.query,
            body=await request.aread(),
        )
        return httpx.Response(201, stream=_BytesStream(b"accepted"))

    proxy = LegroomProxy(target_url="https://upstream.test/base")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    payload = b"\x00\xffnot-json"
    try:
        response = await proxy._handle_request(
            _request(payload, path="/uploads/blob", method="PUT", query=b"part=2")
        )
    finally:
        await proxy.app.state.http_client.aclose()

    assert captured == {
        "method": "PUT",
        "path": "/base/uploads/blob",
        "query": b"part=2",
        "body": payload,
    }
    assert response.status_code == 201
    assert response.body == b"accepted"


@pytest.mark.asyncio
async def test_compression_result_cache_and_prometheus_metrics(monkeypatch: pytest.MonkeyPatch):
    compression_calls = 0

    def fake_compress(messages, **kwargs):
        nonlocal compression_calls
        compression_calls += 1
        return SimpleNamespace(
            messages=[{**messages[0], "content": "short"}],
            tokens_before=9,
            tokens_after=2,
            transforms_applied=["test"],
            warnings=[],
            metadata={},
        )

    monkeypatch.setattr("legroom.proxy.proxy_server.compress", fake_compress)

    async def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_BytesStream(b"{}"))

    proxy = LegroomProxy(target_url="https://upstream.test")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    body = json.dumps({"messages": [{"role": "user", "content": "long"}]}).encode()
    try:
        await proxy._handle_request(_request(body))
        await proxy._handle_request(_request(body))
    finally:
        await proxy.app.state.http_client.aclose()

    assert compression_calls == 1
    assert proxy._compression_cache.hits == 1
    metrics = proxy._metrics.render_prometheus()
    assert 'route="/v1/chat/completions",status="200"} 2' in metrics
    assert "legroom_proxy_request_duration_seconds_count" in metrics


@pytest.mark.asyncio
async def test_provider_cache_controls_and_usage_metrics():
    captured: dict = {}

    async def upstream(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(await request.aread()))
        payload = {
            "usage": {
                "prompt_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 70},
            }
        }
        return httpx.Response(200, stream=_BytesStream(json.dumps(payload).encode()))

    proxy = LegroomProxy(
        target_url="https://upstream.test",
        compress_context=False,
        provider_cache_mode="explicit",
        provider_cache_ttl="24h",
    )
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    body = json.dumps(
        {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hello"}]}
    ).encode()
    try:
        await proxy._handle_request(_request(body))
    finally:
        await proxy.app.state.http_client.aclose()

    assert captured["prompt_cache_key"].startswith("legroom-")
    assert captured["prompt_cache_retention"] == "24h"
    metrics = proxy._metrics.render_prometheus()
    assert "legroom_provider_cache_read_tokens_total 70" in metrics
    assert "legroom_provider_input_tokens_total 100" in metrics


@pytest.mark.asyncio
async def test_shadow_mode_measures_without_mutating_request(monkeypatch: pytest.MonkeyPatch):
    original_messages = [{"role": "user", "content": "long original"}]
    captured: dict = {}
    result = SimpleNamespace(
        messages=[{"role": "user", "content": "short"}],
        tokens_before=10,
        tokens_after=2,
        transforms_applied=["compress"],
        warnings=[],
        metadata={"phase_reports": []},
    )
    monkeypatch.setattr("legroom.proxy.proxy_server.compress", lambda *args, **kwargs: result)

    async def upstream(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b"{}"))

    proxy = LegroomProxy(target_url="https://upstream.test", shadow_mode=True)
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        await proxy._handle_request(_request(json.dumps({"messages": original_messages}).encode()))
    finally:
        await proxy.app.state.http_client.aclose()

    assert captured["messages"] == original_messages
    assert proxy._metrics.shadow_requests == 1
    assert proxy._metrics.shadow_tokens_potentially_saved == 8


@pytest.mark.asyncio
async def test_quality_failure_rolls_back_candidate(monkeypatch: pytest.MonkeyPatch):
    original_messages = [{"role": "user", "content": "critical identifier abc123"}]
    captured: dict = {}
    result = SimpleNamespace(
        messages=[{"role": "user", "content": "short"}],
        tokens_before=10,
        tokens_after=2,
        transforms_applied=["compress"],
        warnings=[],
        metadata={
            "phase_reports": [{"name": "Compression", "status": "applied"}]
        },
    )
    monkeypatch.setattr("legroom.proxy.proxy_server.compress", lambda *args, **kwargs: result)

    async def upstream(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b"{}"))

    proxy = LegroomProxy(
        target_url="https://upstream.test",
        quality_evaluator=lambda original, candidate: 0.0,
    )
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        await proxy._handle_request(_request(json.dumps({"messages": original_messages}).encode()))
    finally:
        await proxy.app.state.http_client.aclose()

    assert captured["messages"] == original_messages
    assert proxy._metrics.errors["quality_rollback"] == 1


@pytest.mark.asyncio
async def test_ccr_retry_uses_identity_encoding_and_returns_raw_bytes():
    captured_headers = None
    final = b'{"choices":[{"finish_reason":"stop","message":{"content":"done"}}]}'

    async def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal captured_headers
        captured_headers = request.headers
        return httpx.Response(
            200,
            stream=_BytesStream(final),
            headers={"content-type": "application/json", "content-length": str(len(final))},
        )

    proxy = LegroomProxy(target_url="https://upstream.test")
    hash_key = proxy._compression_store.store("original", "short")
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    response_document = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "ccr_retrieve",
                                "arguments": json.dumps({"hash": hash_key}),
                            },
                        }
                    ],
                },
            }
        ]
    }
    try:
        document, response, raw = await proxy._resolve_ccr_retrieve_loop(
            client,
            {"messages": []},
            response_document,
            [(b"accept-encoding", b"gzip")],
            httpx.Response(200),
            "https://upstream.test/v1/chat/completions",
        )
    finally:
        await client.aclose()

    assert captured_headers is not None
    assert captured_headers["accept-encoding"] == "identity"
    assert response.status_code == 200
    assert raw == final
    assert document["choices"][0]["message"]["content"] == "done"


@pytest.mark.asyncio
async def test_calibration_quarantine_partitions_cached_candidates(monkeypatch):
    from legroom.integration.calibration import CalibrationConfig

    original = [{"role": "tool", "tool_call_id": "history", "content": "original evidence"}]
    configurations = []
    forwarded = []

    def compress_candidate(messages, *, config, **kwargs):
        configurations.append(config.disabled_phases)
        disabled = "compress" in config.disabled_phases
        return SimpleNamespace(
            messages=messages if disabled else [{**messages[0], "content": "compact evidence"}],
            tokens_before=20, tokens_after=20 if disabled else 5,
            transforms_applied=[] if disabled else ["compress"], warnings=[],
            metadata={"phase_reports": [{"name": "Compression", "status": "skipped" if disabled else "applied"}]},
        )

    monkeypatch.setattr("legroom.proxy.proxy_server.compress", compress_candidate)

    async def upstream(request):
        forwarded.append(json.loads(await request.aread())["messages"])
        return httpx.Response(200, stream=_BytesStream(b"{}"))

    proxy = LegroomProxy(target_url="https://upstream.test", calibration_config=CalibrationConfig(
        min_samples=2, window_size=2, minimum_success_rate=0.0,
    ))
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    body = json.dumps({"messages": original}).encode()
    try:
        await proxy._handle_request(_request(body))
        proxy._calibration.record({"name": "Compression", "status": "applied"}, quality=0.0)
        assert "compress" in proxy._calibration.disabled_phases
        await proxy._handle_request(_request(body))
        await proxy._handle_request(_request(body))
    finally:
        await proxy.app.state.http_client.aclose()
    assert configurations == [(), ("compress",)]
    assert forwarded[0] != original
    assert forwarded[1:] == [original, original]
    assert proxy._calibration.snapshot("compress").disabled


@pytest.mark.asyncio
async def test_same_tail_with_different_prefixes_never_reuses_another_conversation():
    forwarded = []

    async def upstream(request):
        forwarded.append(json.loads(await request.aread())["messages"])
        return httpx.Response(200, stream=_BytesStream(b"{}"))

    proxy = LegroomProxy(target_url="https://upstream.test", backend="llama_cpp")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    contexts = [
        [{"role": "system", "content": f"Private context {name}"},
         {"role": "user", "content": "Same current question."}]
        for name in ("ALPHA", "BETA", "ALPHA", "BETA")
    ]
    try:
        for messages in contexts:
            await proxy._handle_request(_request(json.dumps({"messages": messages}).encode()))
    finally:
        await proxy.app.state.http_client.aclose()
    assert forwarded == contexts
    assert proxy._compression_cache.hits == 2


@pytest.mark.asyncio
async def test_quality_evaluator_failure_rolls_back_without_inventing_a_grade(monkeypatch):
    original = [{"role": "tool", "tool_call_id": "history", "content": "original evidence"}]
    forwarded = []
    result = SimpleNamespace(
        messages=[{**original[0], "content": "compact"}], tokens_before=20, tokens_after=5,
        transforms_applied=["compress"], warnings=[],
        metadata={"phase_reports": [{"name": "Compression", "status": "applied"}]},
    )
    monkeypatch.setattr("legroom.proxy.proxy_server.compress", lambda *args, **kwargs: result)

    def unavailable(*args):
        raise RuntimeError("grader unavailable")

    async def upstream(request):
        forwarded.append(json.loads(await request.aread())["messages"])
        return httpx.Response(200, stream=_BytesStream(b"{}"))

    proxy = LegroomProxy(target_url="https://upstream.test", quality_evaluator=unavailable)
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        await proxy._handle_request(_request(json.dumps({"messages": original}).encode()))
    finally:
        await proxy.app.state.http_client.aclose()
    assert forwarded == [original]
    snapshot = proxy._calibration.snapshot("compress")
    assert snapshot.mean_quality is None
    assert snapshot.quality_samples == 0
    assert proxy._metrics.errors["quality_evaluator"] == 1
    assert proxy._metrics.errors["quality_rollback"] == 1


@pytest.mark.asyncio
async def test_proxy_compresses_stale_read_then_retrieves_exact_original_end_to_end():
    from legroom.ccr.marker_resolution import parse_markers

    original = "Original audit evidence: 東京 ledger K73\n" * 100
    messages = [
        {"role": "system", "content": "Exact caller policy."},
        {"role": "assistant", "tool_calls": [{"id": "read", "type": "function", "function": {
            "name": "Read", "arguments": json.dumps({"file_path": "ledger.py"}),
        }}]},
        {"role": "tool", "tool_call_id": "read", "content": original},
        {"role": "assistant", "tool_calls": [{"id": "edit", "type": "function", "function": {
            "name": "Edit", "arguments": json.dumps({"file_path": "ledger.py"}),
        }}]},
        {"role": "tool", "tool_call_id": "edit", "content": "Edit completed."},
        {"role": "user", "content": "Review the edit."},
    ]
    forwarded = []
    final = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Verified original evidence."}}]}

    async def upstream(request):
        document = json.loads(await request.aread())
        forwarded.append(document)
        if len(forwarded) == 1:
            read_result = next(message for message in document["messages"] if message.get("tool_call_id") == "read")
            hashes = parse_markers(read_result["content"])
            assert len(hashes) == 1
            assert any(tool.get("function", {}).get("name") == "ccr_retrieve" for tool in document["tools"])
            response = {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "retrieve", "type": "function", "function": {
                        "name": "ccr_retrieve", "arguments": json.dumps({"hash": hashes[0]}),
                    },
                }],
            }}]}
        else:
            assert document["messages"][-1]["tool_call_id"] == "retrieve"
            assert document["messages"][-1]["content"].encode() == original.encode()
            response = final
        return httpx.Response(200, stream=_BytesStream(json.dumps(response).encode()),
                              headers={"content-type": "application/json"})

    proxy = LegroomProxy(target_url="https://upstream.test/v1/chat/completions")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(json.dumps({"messages": messages}).encode()))
    finally:
        await proxy.app.state.http_client.aclose()
    assert json.loads(response.body) == final
    assert len(forwarded) == 2
    assert proxy._state.total_ccr_retrieved == 1
    assert messages[0] in forwarded[0]["messages"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path,field", [
    ("/v1/chat/completions", "messages"), ("/v1/responses", "input"),
])
@pytest.mark.parametrize("budget_policy", ["forward", "reject"])
async def test_proxy_budget_compresses_long_context_and_reports_cached_status(path, field, budget_policy):
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    source = "\n".join(
        f"Background observation {index} describes the archived experiment and measured outcomes."
        for index in range(2000)
    )
    messages = [{"role": "assistant", "content": source},
                {"role": "user", "content": "What did observation 1999 describe?"}]
    proxy = LegroomProxy(target_url="https://upstream.test", target_budget=200, budget_policy=budget_policy)
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        for _ in range(2):
            response = await proxy._handle_request(_request(
                json.dumps({"model": "gpt-4o", field: messages}).encode(), path=path,
            ))
            assert response.status_code == 200
            assert response.headers["x-legroom-token-budget"] == "200"
            assert response.headers["x-legroom-budget-met"] == "true"
            assert int(response.headers["x-legroom-estimated-input-tokens"]) <= 200
    finally:
        await proxy.app.state.http_client.aclose()
    assert captured[0] == captured[1]
    assert messages[1] == captured[0][field][-1]
    assert "Background observation 1999 describes the archived experiment and measured outcomes." in captured[0][field][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["frozen", "tools", "opaque", "shadow", "disabled"])
async def test_proxy_budget_counts_actual_outbound_content(scenario):
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    path = "/v1/responses" if scenario == "opaque" else "/v1/chat/completions"
    field = "input" if scenario == "opaque" else "messages"
    messages = [{"role": "system", "content": "Policy."},
                {"role": "user", "content": "Hello."}]
    body = {"model": "gpt-4o", field: messages}
    if scenario in {"frozen", "shadow", "disabled"}:
        messages.insert(1, {"role": "assistant", "content": "Background information. " * 1000})
    if scenario == "tools":
        body["tools"] = [{"type": "function", "function": {
            "name": "lookup", "description": "Detailed tool documentation. " * 1000,
            "parameters": {"type": "object"},
        }}]
    if scenario == "opaque":
        messages.insert(1, {"type": "reasoning", "encrypted_content": "Opaque evidence. " * 1000})
    proxy = LegroomProxy(
        target_url="https://upstream.test", target_budget=100,
        mode="cache" if scenario == "frozen" else "token",
        shadow_mode=scenario == "shadow", compress_context=scenario != "disabled",
    )
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(json.dumps(body).encode(), path=path))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 200
    assert response.headers["x-legroom-budget-met"] == "false"
    assert int(response.headers["x-legroom-estimated-input-tokens"]) > 100
    assert captured[0] == body


@pytest.mark.parametrize("options", [
    {"target_budget": 0}, {"target_budget": -1}, {"target_budget": True},
    {"target_budget": 1.5}, {"budget_max_iterations": 0},
])
def test_proxy_budget_rejects_invalid_settings(options):
    with pytest.raises(ValueError):
        LegroomProxy(**options)


@pytest.mark.asyncio
@pytest.mark.parametrize("path,field", [
    ("/v1/chat/completions", "messages"), ("/v1/responses", "input"),
])
@pytest.mark.parametrize("stream", [False, True])
async def test_reject_budget_policy_never_sends_infeasible_request(path, field, stream):
    calls = []

    async def upstream(request):
        calls.append(request)
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    body = {"model": "gpt-4o", field: [
        {"role": "system", "content": "Protected policy. " * 200},
        {"role": "user", "content": "Hello"},
    ]}
    body["stream"] = stream
    proxy = LegroomProxy(target_url="https://upstream.test", target_budget=100, budget_policy="reject")
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        for _ in range(2):  # The second request exercises the result cache.
            response = await proxy._handle_request(_request(json.dumps(body).encode(), path=path))
            assert response.status_code == 413
            assert response.headers["x-legroom-budget-met"] == "false"
            error = json.loads(response.body)["error"]
            assert error["type"] == "context_budget_exceeded"
            assert error["budget"] == 100
            assert error["estimated_input_tokens"] > 100
            assert "Protected policy" not in response.body.decode()
    finally:
        await proxy.app.state.http_client.aclose()
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("policy,expected_status,expected_calls", [
    ("forward", 200, 2), ("reject", 413, 1),
])
async def test_budget_policy_covers_expanded_ccr_followups(policy, expected_status, expected_calls):
    calls = []
    proxy = LegroomProxy(
        target_url="https://upstream.test", target_budget=500, budget_policy=policy,
    )
    key = proxy._compression_store.store("Original retained evidence. " * 2000, "short")

    async def upstream(request):
        calls.append(json.loads(await request.aread()))
        if len(calls) == 1:
            document = {"usage": {"prompt_tokens": 50, "completion_tokens": 1}, "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "retrieve_1", "type": "function", "function": {
                    "name": "ccr_retrieve", "arguments": json.dumps({"hash": key}),
                }}],
            }}]}
        else:
            document = {"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": "Done.",
            }}]}
        return httpx.Response(200, stream=_BytesStream(json.dumps(document).encode()))

    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}],
            "tools": [{"type": "function", "function": {"name": "ccr_retrieve"}}]}
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(json.dumps(body).encode()))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == expected_status
    assert len(calls) == expected_calls
    assert proxy._metrics.cache_input_tokens == 50
    assert response.headers["x-legroom-budget-met"] == "false"
    assert int(response.headers["x-legroom-estimated-input-tokens"]) > 500
    if policy == "forward":
        assert calls[1]["messages"][-1]["content"] == "Original retained evidence. " * 2000
    else:
        assert json.loads(response.body)["error"]["type"] == "context_budget_exceeded"


@pytest.mark.parametrize("options", [
    {"budget_policy": "unknown"}, {"budget_policy": "reject"},
    {"budget_policy": "reject", "target_budget": 100, "shadow_mode": True},
])
def test_budget_policy_rejects_invalid_combinations(options):
    with pytest.raises(ValueError):
        LegroomProxy(**options)


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [
    "[]", "null", "17", '"text"', '{"hash": []}', '{"hash": {}}', '{"hash": ""}', "not JSON",
    '{"hash":"abc123","hash":"def456"}', '{"hash":"abc123","extra":NaN}',
    '{"hash":"abc123","extra":Infinity}', '{"hash":"ABC123"}',
    json.dumps({"hash": "a" * 65}), '{"hash":"abc123xyz"}',
    pytest.param('{"hash":"abc123","extra":' + '[' * 20000 + '0' + ']' * 20000 + '}', id='excessive-nesting'),
])
async def test_ccr_malformed_arguments_produce_valid_tool_error_turn(arguments):
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"done"}}]}'))

    proxy = LegroomProxy()
    document = {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "tool_calls": [{"id": "call_1", "function": {
            "name": "ccr_retrieve", "arguments": arguments,
        }}],
    }}]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        _, response, _ = await proxy._resolve_ccr_retrieve_loop(
            client, {"messages": []}, document, [], httpx.Response(200), "https://upstream.test",
        )
    assert response.status_code == 200
    assert len(captured) == 1
    assert captured[0]["messages"][-1]["tool_call_id"] == "call_1"
    assert "Invalid ccr_retrieve arguments" in captured[0]["messages"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["mixed", "null_function", "null_call", "missing_id", "duplicate_ids", "multiple_choices", "null_choice", "null_message", "null_calls"])
async def test_ccr_unsupported_tool_turns_pass_through_without_partial_retry(shape):
    calls = []

    async def upstream(request):
        calls.append(request)
        return httpx.Response(200, stream=_BytesStream(b'{}'))

    call = {"id": "ccr_1", "function": {"name": "ccr_retrieve", "arguments": '{}'}}
    message = {"role": "assistant", "tool_calls": [call]}
    document = {"choices": [{"finish_reason": "tool_calls", "message": message}]}
    if shape == "mixed":
        message["tool_calls"].append({"id": "external_1", "function": {"name": "search", "arguments": '{}'}})
    elif shape == "null_function":
        call["function"] = None
    elif shape == "null_call":
        message["tool_calls"].append(None)
    elif shape == "missing_id":
        del call["id"]
    elif shape == "duplicate_ids":
        message["tool_calls"].append(dict(call))
    elif shape == "multiple_choices":
        document["choices"].append(dict(document["choices"][0]))
    elif shape == "null_choice":
        document["choices"] = [None]
    elif shape == "null_message":
        document["choices"][0]["message"] = None
    else:
        message["tool_calls"] = None
    proxy = LegroomProxy()
    initial = httpx.Response(200)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        actual, response, raw = await proxy._resolve_ccr_retrieve_loop(
            client, {"messages": []}, document, [], initial, "https://upstream.test",
        )
    assert actual == document
    assert response is initial
    assert raw is None
    assert calls == []


class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self, *, fail=False, block=False):
        import asyncio

        self.fail = fail
        self.block = block
        self.reading = asyncio.Event()
        self.release = asyncio.Event()
        self.closes = 0

    async def __aiter__(self):
        yield b'data: {"usage":{"prompt_tokens":7}}\n\n'
        self.reading.set()
        if self.fail:
            raise httpx.ReadError("upstream read failed")
        if self.block:
            await self.release.wait()
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        import asyncio

        await asyncio.sleep(0)
        self.closes += 1


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
async def test_stream_explicit_close_releases_upstream_and_finishes_once(started):
    tracked = _TrackedStream()

    async def upstream(request):
        return httpx.Response(200, stream=tracked)

    proxy = LegroomProxy(target_url="https://upstream.test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy.app.state.http_client = client
        response = await proxy._handle_request(_request(b'{"messages":[],"stream":true}'))
        if started:
            await anext(response.body_iterator)
            await response.body_iterator.aclose()
        await response.aclose()
        await response.aclose()
    assert tracked.closes == 1
    assert proxy._metrics.inflight == 0
    assert sum(proxy._metrics.requests.values()) == 1
    assert proxy._metrics.cache_input_tokens == (7 if started else 0)


@pytest.mark.asyncio
async def test_stream_header_send_failure_closes_unstarted_upstream():
    tracked = _TrackedStream()

    async def upstream(request):
        return httpx.Response(200, stream=tracked)

    async def send(message):
        raise RuntimeError("client disconnected before response headers")

    proxy = LegroomProxy(target_url="https://upstream.test")
    request = _request(b'{"messages":[],"stream":true}')
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy.app.state.http_client = client
        response = await proxy._handle_request(request)
        with pytest.raises(RuntimeError, match="client disconnected"):
            await response({**request.scope, "asgi": {"spec_version": "2.4"}}, request.receive, send)
    assert tracked.closes == 1
    assert proxy._metrics.inflight == 0


@pytest.mark.asyncio
async def test_buffered_read_failure_closes_upstream():
    tracked = _TrackedStream(fail=True)

    async def upstream(request):
        return httpx.Response(200, stream=tracked)

    proxy = LegroomProxy(target_url="https://upstream.test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy.app.state.http_client = client
        response = await proxy._handle_request(_request(b'{"messages":[]}'))
    assert response.status_code == 502
    assert tracked.closes == 1
    assert proxy._metrics.inflight == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_cancellation_closes_upstream_and_propagates(streaming):
    import asyncio

    tracked = _TrackedStream(block=True)

    async def upstream(request):
        return httpx.Response(200, stream=tracked)

    proxy = LegroomProxy(target_url="https://upstream.test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy.app.state.http_client = client
        if streaming:
            response = await proxy._handle_request(_request(b'{"messages":[],"stream":true}'))
            await anext(response.body_iterator)
            pending = asyncio.create_task(anext(response.body_iterator))
        else:
            pending = asyncio.create_task(proxy._handle_request(_request(b'{"messages":[]}')))
        await asyncio.wait_for(tracked.reading.wait(), timeout=1)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert tracked.closes == 1
    assert proxy._metrics.inflight == 0
    assert sum(proxy._metrics.requests.values()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["accepted", "shadow", "quality_rollback", "publication_failure"])
async def test_proxy_publishes_only_accepted_retrieval_references(monkeypatch, scenario):
    from legroom.ccr.compression_store import CompressionStore
    from legroom.runtime.config import CompressResult

    captured = []
    written = []

    def compressor(messages, *, compression_store, **kwargs):
        key = compression_store.store("speculative original evidence", "short")
        written.append(key)
        refs = [key]
        if scenario == "publication_failure":
            refs.append(compression_store.store("another speculative original", "short"))
        return CompressResult(
            [{**message, "content": "compressed"} for message in messages],
            100, 20, 80, ["test_candidate"], metadata={"ccr_hashes": refs},
        )

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    monkeypatch.setattr("legroom.proxy.proxy_server.compress", compressor)
    proxy = LegroomProxy(
        target_url="https://upstream.test", shadow_mode=scenario == "shadow",
        quality_evaluator=(lambda before, after: 0.0) if scenario == "quality_rollback" else None,
    )
    proxy._compression_store = CompressionStore(max_entries=1)
    live = proxy._compression_store.store("live original evidence", "short")
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "source"}]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy.app.state.http_client = client
        response = await proxy._handle_request(_request(json.dumps(body).encode()))
    assert response.status_code == 200
    if scenario == "accepted":
        assert proxy._compression_store.retrieve(written[0]) == "speculative original evidence"
        assert captured[0]["messages"][0]["content"] == "compressed"
    else:
        assert captured == [body]
        assert proxy._compression_store.retrieve(live) == "live original evidence"
        assert proxy._compression_store.retrieve(written[0]) is None
        assert proxy._compression_store.get_stats()["evictions"] == 0


@pytest.mark.asyncio
async def test_active_proxy_retrievals_survive_concurrent_publication(monkeypatch):
    import asyncio

    from legroom.ccr.compression_store import CompressionStore
    from legroom.runtime.config import CompressResult

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    captured = []
    hashes = {}

    def compressor(messages, *, compression_store, **kwargs):
        source = messages[0]["content"]
        key = compression_store.store("original evidence " + source, "short")
        hashes[source] = key
        return CompressResult(
            [{"role": "user", "content": "compressed " + source}], 100, 20, 80,
            ["test_candidate"], metadata={"ccr_hashes": [key]},
        )

    async def upstream(request):
        document = json.loads(await request.aread())
        captured.append(document)
        if document["messages"][0]["content"] == "compressed A":
            first_started.set()
            await release_first.wait()
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    monkeypatch.setattr("legroom.proxy.proxy_server.compress", compressor)
    proxy = LegroomProxy(target_url="https://upstream.test")
    proxy._compression_store = CompressionStore(max_entries=1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy.app.state.http_client = client
        first = asyncio.create_task(proxy._handle_request(_request(json.dumps({
            "messages": [{"role": "user", "content": "A"}],
        }).encode())))
        try:
            await asyncio.wait_for(first_started.wait(), timeout=1)
            assert proxy._compression_store.get_stats()["leased_entries"] == 1
            second = await proxy._handle_request(_request(json.dumps({
                "messages": [{"role": "user", "content": "B"}],
            }).encode()))
            assert second.status_code == 200
            assert captured[-1]["messages"][0]["content"] == "B"
            assert proxy._compression_store.retrieve(hashes["A"]) == "original evidence A"
            assert proxy._compression_store.retrieve(hashes["B"]) is None
        finally:
            release_first.set()
            await first
    assert proxy._compression_store.get_stats()["leased_entries"] == 0
    proxy._compression_store.store("now eligible for eviction", "short")
    assert proxy._compression_store.retrieve(hashes["A"]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["exhaust", "close", "failure"])
async def test_streaming_request_releases_retrieval_lease_on_completion(monkeypatch, finish):
    from legroom.runtime.config import CompressResult

    tracked = _TrackedStream(fail=finish == "failure")

    def compressor(messages, *, compression_store, **kwargs):
        key = compression_store.store("leased evidence", "short")
        return CompressResult(messages, 100, 20, 80, [], metadata={"ccr_hashes": [key]})

    async def upstream(request):
        return httpx.Response(200, stream=tracked)

    monkeypatch.setattr("legroom.proxy.proxy_server.compress", compressor)
    proxy = LegroomProxy(target_url="https://upstream.test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy.app.state.http_client = client
        response = await proxy._handle_request(_request(b'{"messages":[{"role":"user","content":"Hello"}],"stream":true}'))
        assert proxy._compression_store.get_stats()["leased_entries"] == 1
        if finish == "close":
            await response.aclose()
        elif finish == "failure":
            with pytest.raises(httpx.ReadError):
                async for _ in response.body_iterator:
                    pass
        else:
            async for _ in response.body_iterator:
                pass
    assert tracked.closes == 1
    assert proxy._compression_store.get_stats()["leased_entries"] == 0
    assert proxy._metrics.inflight == 0


@pytest.mark.asyncio
async def test_responses_proxy_compresses_native_function_output_and_preserves_envelope():
    from legroom.compressors.smart_crusher import expand_records

    records = [{'account': i, 'policy': 'Complete audit review is required before deployment approval.'} for i in range(100)]
    source = json.dumps(records)
    call = {'type': 'function_call', 'call_id': 'lookup_1', 'name': 'lookup', 'arguments': '{}'}
    opaque = {'type': 'reasoning', 'encrypted_content': 'opaque-retained-evidence'}
    body = {'model': 'gpt-4o', 'input': [opaque, call,
            {'type': 'function_call_output', 'call_id': 'lookup_1', 'output': source},
            {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Find account 73.'}]}]}
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    proxy = LegroomProxy(target_url='https://upstream.test', mode='token')
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(json.dumps(body).encode(), path='/v1/responses'))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 200
    forwarded = captured[0]['input']
    assert forwarded[0] == opaque
    assert forwarded[1] == call
    assert set(forwarded[2]) == {'type', 'call_id', 'output'}
    assert len(forwarded[2]['output']) < len(source)
    assert json.loads(expand_records(forwarded[2]['output'])) == records
    assert forwarded[-1] == body['input'][-1]
    assert 'tools' not in captured[0]


@pytest.mark.asyncio
async def test_invalid_retrieval_arguments_do_not_disrupt_valid_sibling_calls():
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"done"}}]}'))

    proxy = LegroomProxy()
    proxy._compression_store.store('Exact retrieved evidence.', '', explicit_hash='abc123')
    calls = [
        {'id': 'invalid', 'type': 'function', 'function': {'name': 'ccr_retrieve', 'arguments': '{"hash":"abc123","hash":"def456"}'}},
        {'id': 'valid', 'type': 'function', 'function': {'name': 'ccr_retrieve', 'arguments': '{"hash":"abc123"}'}},
    ]
    document = {'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'tool_calls': calls}}]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        await proxy._resolve_ccr_retrieve_loop(
            client, {'messages': []}, document, [], httpx.Response(200), 'https://upstream.test',
        )
    assert len(captured) == 1
    results = captured[0]['messages'][-2:]
    assert [result['tool_call_id'] for result in results] == ['invalid', 'valid']
    assert 'Invalid ccr_retrieve arguments' in results[0]['content']
    assert results[1]['content'] == 'Exact retrieved evidence.'


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/responses'])
@pytest.mark.parametrize('body', [
    b'{"model":"first","model":"second"}',
    b'{"messages":[],"metadata":{"label":"first","label":"second"}}',
    b'{"messages":[],"temperature":NaN}',
    b'{"messages":[],"temperature":Infinity}',
    b'{"messages":[],"temperature":-Infinity}',
    b'{"messages":[],"temperature":1e9999}',
    '{"messages":[]}'.encode('utf-16'),
])
async def test_proxy_rejects_ambiguous_or_nonfinite_json_before_forwarding(path, body):
    async def unexpected(request):
        pytest.fail('invalid JSON reached upstream')

    proxy = LegroomProxy(target_url='https://upstream.test/v1')
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(unexpected))
    try:
        response = await proxy._handle_request(_request(body, path=path))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 400
    assert json.loads(response.body)['error']['type'] == 'invalid_request'


@pytest.mark.asyncio
@pytest.mark.parametrize('bom', [b'', b'\xef\xbb\xbf'])
@pytest.mark.parametrize('evidence', [
    '{"key":"first","key":"second","value":NaN}',
    r'Literal \ud800 marker', '\U0001f600',
])
async def test_proxy_strict_parsing_preserves_json_looking_message_text_and_signed_zero(bom, evidence):
    document = {'model': 'gpt-4o', 'messages': [{'role': 'user', 'content': evidence}], 'temperature': -0.0}
    original = bom + json.dumps(document).encode()
    captured = []

    async def upstream(request):
        captured.append(await request.aread())
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    proxy = LegroomProxy(target_url='https://upstream.test/v1', compress_context=False)
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(original))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 200
    assert captured == [original]
    assert json.loads(captured[0])['messages'][0]['content'] == evidence


@pytest.mark.asyncio
@pytest.mark.parametrize('body', [b'{"value":' + b'9' * 10000 + b'}', b'[' * 2000 + b'0' + b']' * 2000],
                         ids=['oversized_integer', 'excessive_nesting'])
async def test_proxy_json_parser_resource_limits_return_client_error(body):
    proxy = LegroomProxy(target_url='https://upstream.test/v1')
    response = await proxy._handle_request(_request(body))
    assert response.status_code == 400
    assert json.loads(response.body)['error']['type'] == 'invalid_request'


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/responses'])
@pytest.mark.parametrize('body', [
    b'{"messages":[{"role":"assistant","content":"\\ud800 background text"}]}',
    b'{"input":[{"role":"user","content":[{"type":"input_text","text":"\\udfff"}]}]}',
    b'{"metadata":{"\\ud800":"label"}}',
    b'{"metadata":{"labels":["\\udfff"]}}',
])
async def test_proxy_rejects_lone_surrogates_before_text_hashing_or_forwarding(path, body):
    async def unexpected(request):
        pytest.fail('invalid Unicode reached upstream')

    proxy = LegroomProxy(target_url='https://upstream.test/v1')
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(unexpected))
    try:
        response = await proxy._handle_request(_request(body, path=path))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 400
    assert json.loads(response.body)['error']['type'] == 'invalid_request'


@pytest.mark.asyncio
@pytest.mark.parametrize('opaque', [
    {'role': [], 'content': 'opaque role'}, {'role': {}, 'content': 'opaque role'},
    {'type': [], 'role': 'assistant', 'content': 'opaque type'},
    {'type': {}, 'role': 'assistant', 'content': 'opaque type'},
])
async def test_responses_budget_preserves_opaque_items_with_unrecognized_field_shapes(opaque):
    original = {'model': 'gpt-4o', 'input': [
        opaque, {'role': 'assistant', 'content': 'Routine background discussion.\n' * 80},
        {'role': 'user', 'content': 'Summarize.'},
    ]}
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    proxy = LegroomProxy(target_url='https://upstream.test/v1', target_budget=1000)
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(json.dumps(original).encode(), path='/v1/responses'))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 200
    assert captured[0]['input'][0] == opaque
    assert captured[0]['input'][-1] == original['input'][-1]
    assert len(captured[0]['input']) == len(original['input'])
    assert len(captured[0]['input'][1]['content']) < len(original['input'][1]['content'])


@pytest.mark.asyncio
async def test_llama_schema_sorting_preserves_float_defaults_and_negative_zero():
    import math

    body = {'model': 'local', 'messages': [{'role': 'user', 'content': 'Inspect the tool.'}],
            'tools': [{'type': 'function', 'function': {'parameters': {
                'type': 'object', 'properties': {'value': {'default': -0.0, 'maximum': 1.0, 'type': 'number'}},
            }, 'name': 'measure'}}]}
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    proxy = LegroomProxy(target_url='https://upstream.test/v1', backend='llama_cpp')
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(json.dumps(body).encode()))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 200
    value = captured[0]['tools'][0]['function']['parameters']['properties']['value']
    assert type(value['maximum']) is float
    assert type(value['default']) is float
    assert math.copysign(1, value['default']) == -1


@pytest.mark.asyncio
@pytest.mark.parametrize('path,field', [('/v1/chat/completions', 'messages'), ('/v1/responses', 'input')])
async def test_llama_proxy_preserves_literal_identifiers_timestamps_and_checksums(path, field):
    source = ('Request 550e8400-e29b-41d4-a716-446655440000 at 2026-08-21T09:00:19Z '
              'has checksum 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef.')
    body = {'model': 'local', field: [{'role': 'assistant', 'content': source},
                                    {'role': 'user', 'content': 'What was recorded?'}]}
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    proxy = LegroomProxy(target_url='https://upstream.test/v1', backend='llama_cpp')
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(json.dumps(body).encode(), path=path))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 200
    assistant = next(message for message in captured[0][field] if message.get('role') == 'assistant')
    assert assistant['content'] == source


@pytest.mark.asyncio
@pytest.mark.parametrize('path,field', [('/v1/chat/completions', 'messages'), ('/v1/responses', 'input')])
async def test_llama_proxy_preserves_literal_source_coordinates(path, field):
    source = 'Location src/main.py:42 uses items[7] during step 3.'
    body = {'model': 'local', field: [{'role': 'assistant', 'content': source},
                                    {'role': 'user', 'content': 'What was reported?'}]}
    captured = []

    async def upstream(request):
        captured.append(json.loads(await request.aread()))
        return httpx.Response(200, stream=_BytesStream(b'{"ok":true}'))

    proxy = LegroomProxy(target_url='https://upstream.test/v1', backend='llama_cpp')
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        response = await proxy._handle_request(_request(json.dumps(body).encode(), path=path))
    finally:
        await proxy.app.state.http_client.aclose()
    assert response.status_code == 200
    assistant = next(message for message in captured[0][field] if message.get('role') == 'assistant')
    assert assistant['content'] == source


@pytest.mark.parametrize("stream,status,shadow", [(True, 200, False), (False, 200, False),
                                                 (False, 400, False), (False, 200, True)])
async def test_anthropic_wire_and_persistent_savings(tmp_path, monkeypatch, stream, status, shadow):
    from legroom.proxy.savings import SavingsLedger

    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    path = tmp_path / "stats.db"
    proxy = LegroomProxy(target_url="https://example.test", forward_client_auth=True,
                         shadow_mode=shadow, savings_db=path)
    text = json.dumps([{"id": i, "description": "repeated content " * 10} for i in range(60)])
    body = {"model": "claude", "system": "unchanged", "stream": stream, "messages": [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call",
                                      "content": [{"type": "text", "text": text}]}]}]}

    async def upstream(request):
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "client"
        assert "authorization" not in request.headers
        sent = json.loads(await request.aread())
        assert sent["system"] == "unchanged"
        output = sent["messages"][0]["content"][0]["content"][0]["text"]
        assert output == text if shadow else len(output) < len(text)
        return httpx.Response(status, stream=_BytesStream(b'{"ok":true}'))

    request = _request(json.dumps(body).encode(), path="/v1/messages")
    request.scope["headers"].append((b"x-api-key", b"client"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy.app.state.http_client = client
        response = await proxy._handle_request(request)
        assert response.status_code == status
        if stream:
            assert [chunk async for chunk in response.body_iterator]
    totals = SavingsLedger(path).report()["totals"]
    assert totals["requests"] == int(status == 200 and not shadow)
    if totals["requests"]:
        assert totals["tokens_saved"] > 0
    assert b"repeated content" not in path.read_bytes()
