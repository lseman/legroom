import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from legroom.integration.wrap import launch
from legroom.proxy.protocols import compression_view
from legroom.proxy.savings import SavingsLedger


def records():
    return json.dumps([{"index": i, "label": "a long repeated string" * 5} for i in range(60)])


async def test_mcp_stdio_round_trip():
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    params = mcp.StdioServerParameters(
        command=sys.executable, args=["-m", "legroom", "mcp", "serve"]
    )
    async with stdio_client(params) as streams, mcp.ClientSession(*streams) as session:
        await session.initialize()
        assert {tool.name for tool in (await session.list_tools()).tools} == {
            "legroom_compress",
            "legroom_retrieve",
            "legroom_stats",
        }
        result = await session.call_tool("legroom_compress", {"text": records()})
        data = result.structuredContent
        assert data["tokens_after"] < data["tokens_before"]
        restored = await session.call_tool(
            "legroom_retrieve", {"retrieval_id": data["retrieval_id"]}
        )
        assert restored.content[0].text == records()
        assert (await session.call_tool("legroom_stats", {})).structuredContent["entries"] == 1
        assert (await session.call_tool("legroom_retrieve", {"retrieval_id": "gone"})).isError


@pytest.mark.parametrize(
    "agent,key", [("claude", "ANTHROPIC_BASE_URL"), ("codex", "OPENAI_BASE_URL")]
)
def test_wrap_child_scope_and_shutdown(monkeypatch, agent, key):
    monkeypatch.setenv(key, "https://upstream.test")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    seen = []

    def run(command, env, check):
        assert command[0] == agent
        assert command[-2:] == ["--example", "a b"]
        assert "dummy" not in str(command)
        base = env[key].removesuffix("/v1")
        assert base.startswith("http://127.0.0.1:")
        assert httpx.get(base + "/livez", trust_env=False).status_code == 200
        if agent == "codex":
            assert env[key] in str(command)
        seen.append(base)
        return SimpleNamespace(returncode=17)

    monkeypatch.setattr(subprocess, "run", run)
    assert launch(agent, ["--example", "a b"], target=None, savings_db=None, price=0) == 17
    assert os.environ[key] == "https://upstream.test"
    with pytest.raises(httpx.ConnectError):
        httpx.get(seen[0] + "/livez", trust_env=False)


def test_anthropic_cache_only_edits_latest_tool_result():
    block = {"type": "tool_result", "tool_use_id": "abc", "content": records()}
    body = {
        "messages": [
            {"role": "user", "content": [deepcopy(block)]},
            {"role": "assistant", "content": [{"type": "thinking", "signature": "keep"}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "keep"},
                    {**block, "is_error": True},
                    {**block, "cache_control": {"type": "ephemeral"}},
                ],
            },
        ]
    }
    expected = deepcopy(body)
    expected["messages"][-1]["content"][-1]["content"] = "short"
    view = compression_view("/v1/messages", body, "cache")
    assert len(view.messages) == 1
    assert view.apply(body, [{**view.messages[0], "content": "short"}])
    assert body == expected


def test_savings_concurrent_writers_and_reopen(tmp_path):
    path = tmp_path / "ledger.db"
    ledger = SavingsLedger(path)
    ledger.record(10, 20, 0)
    assert ledger.report()["totals"]["estimated_usd"] is None
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: ledger.record(1000, 500, 2), range(20)))
    totals = SavingsLedger(path).report()["totals"]
    assert totals["tokens_saved"] == 9990
    assert totals["requests"] == 21
    assert totals["priced_requests"] == 20
    assert totals["estimated_usd"] == pytest.approx(0.02)


def test_headroom_baseline(monkeypatch):
    from legroom.analysis import headroom_benchmark

    monkeypatch.setattr(headroom_benchmark, "version", lambda _: "test")
    monkeypatch.setitem(
        sys.modules,
        "headroom.compress",
        SimpleNamespace(
            CompressConfig=dict,
            compress=lambda messages, model, config: SimpleNamespace(messages=[{"content": model}]),
        ),
    )
    baseline = headroom_benchmark.HeadroomBaseline()
    assert baseline([], "test-model") == [{"content": "test-model"}]
    assert baseline.benchmark_configuration["version"] == "test"


def test_wrap_codex_subscription(monkeypatch):
    from starlette.requests import Request

    from legroom.proxy.proxy_server import LegroomProxy

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    def run(command, env, check):
        provider = command[4]
        assert 'requires_openai_auth=true' in provider
        assert 'env_key' not in provider
        assert 'supports_websockets=false' in provider
        assert 'OPENAI_API_KEY' not in env
        assert httpx.get(env['OPENAI_BASE_URL'].removesuffix('/v1') + '/livez', trust_env=False).status_code == 200
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    assert launch('codex', [], target=None, savings_db=None, price=0) == 0
    proxy = LegroomProxy(target_url='https://chatgpt.com/backend-api/codex/responses', forward_client_auth=True)
    request = Request({'type': 'http', 'method': 'POST', 'scheme': 'http', 'server': ('localhost', 80), 'path': '/v1/responses', 'query_string': b'', 'headers': []})
    assert proxy._target_for(request) == 'https://chatgpt.com/backend-api/codex/responses'
