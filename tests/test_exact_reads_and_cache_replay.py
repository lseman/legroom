"""File contents stay exact, and cache mode never rewrites what it already sent."""

from __future__ import annotations

import json
from copy import deepcopy

import httpx
import pytest

from legroom import CompressConfig, compress
from legroom.compressors.content_detector import is_numbered_listing, looks_like_source
from legroom.integration.provider_adapters import OpenAIChatAdapter
from legroom.proxy.protocols import compression_view
from legroom.proxy.proxy_server import LegroomProxy
from legroom.proxy.sent_history import SentHistory

TOML = "[build-system]\nrequires = [\n" + "".join(f'    "package-{i}>={i}.0",\n' for i in range(30)) + "]\n"
MAKEFILE = "".join(f"target{i}: dep{i}\n\tcc -o out{i} src{i}.c\n\t@echo built {i}\n\n" for i in range(12))
TYPESCRIPT = "".join(
    f"export function f{i}(a: number): number {{\n  const k{i} = a * {i};\n  return k{i} + 1;\n}}\n\n" for i in range(20)
)
YAML = "".join(f"job{i}:\n  steps:\n    - run: make {i}\n" for i in range(20))
PROSE = "\n".join(f"Checked region {i} and found nothing unusual to report today" for i in range(60))


def numbered(text: str) -> str:
    return "\n".join(f"{i:6d}\t{line}" for i, line in enumerate(text.split("\n"), 1))


def tool(content: str) -> dict:
    return {"role": "tool", "tool_call_id": "x", "content": content}


def shrink(messages: list[dict], **config) -> list[dict]:
    return compress(messages, config=CompressConfig(protect_recent=0, ccr_enabled=False, **config)).messages


@pytest.mark.parametrize("source", [TOML, MAKEFILE, TYPESCRIPT, YAML, PROSE], ids=["toml", "make", "ts", "yaml", "prose"])
def test_numbered_listings_are_exact(source):
    assert shrink([tool(numbered(source))]) == [tool(numbered(source))]


@pytest.mark.parametrize("source", [TOML, MAKEFILE, TYPESCRIPT], ids=["toml", "make", "ts"])
def test_unnumbered_source_is_exact(source):
    assert shrink([tool(source)]) == [tool(source)]


def test_command_output_is_still_compressed():
    metrics = "\n".join(f"step={i} loss=0.{i} rate=0.1" for i in range(60))
    for output in (PROSE, metrics):
        assert not looks_like_source(output) and not is_numbered_listing(output)
        assert len(shrink([tool(output)])[0]["content"]) < len(output)


def test_numeric_tables_are_not_listings():
    assert not is_numbered_listing("5\ta\n3\tb\n9\tc\n1\td")
    assert not is_numbered_listing("10\ta\n200\tb\n3000\tc\n40000\td")


def test_message_queries_select_evidence_per_message():
    messages = [tool(PROSE), tool(PROSE + "\nend")]
    first, second = shrink(messages, message_queries=("region 41", "region 52"), cross_turn_dedup_enabled=False)
    assert "Checked region 41 " in first["content"]
    assert "Checked region 52 " in second["content"]
    with pytest.raises(ValueError, match="message_queries"):
        shrink(messages, message_queries=("only one",), strict=True)


def use(identifier: str, name: str) -> dict:
    return {"role": "assistant", "content": [{"type": "tool_use", "id": identifier, "name": name, "input": {}}]}


def result(identifier: str, content: str, **extra) -> dict:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": identifier, "content": content, **extra}]}


def test_anthropic_view_skips_reads_and_uses_preceding_question():
    injected = {"type": "text", "text": "<system-reminder>ignore me</system-reminder>"}
    body = {"messages": [
        {"role": "user", "content": "first question"}, use("a", "Read"), result("a", PROSE),
        use("b", "Bash"), {"role": "user", "content": [*result("b", PROSE)["content"], injected]},
        {"role": "user", "content": "second question"}, use("c", "Bash"), result("c", PROSE),
    ]}
    view = compression_view("/v1/messages", body, "token")
    assert view.tool_blocks == ((4, 0), (7, 0))
    assert view.queries == ("first question", "second question")


def test_chat_cache_mode_keeps_the_call_naming_the_tool():
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "notes.txt"}'}}]}
    adapted = OpenAIChatAdapter().parse({"messages": [{"role": "user", "content": "q"}, call, tool(PROSE)]}, cache_mode=True)
    assert adapted.indices == (1, 2)
    assert shrink(adapted.conversation.to_mappings())[-1] == tool(PROSE)


class _Stream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"{}"


async def forwarded(mode: str, path: str, bodies: list[dict], **options) -> list[dict]:
    sent: list[dict] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, stream=_Stream(), headers={"content-type": "application/json"})

    proxy = LegroomProxy(target_url="https://upstream.test", mode=mode, **options)
    proxy.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://127.0.0.1") as client:
            for body in bodies:
                assert (await client.post(path, json=body)).status_code == 200
    finally:
        await proxy.app.state.http_client.aclose()
    return sent


def anthropic_turns() -> list[dict]:
    marker = {"cache_control": {"type": "ephemeral"}}
    start = [{"role": "user", "content": "What happened?"}, use("a", "Bash")]
    # The client moves its cache breakpoint, and later turns have nothing to compress.
    first = [*start, result("a", PROSE, **marker)]
    second = [*start, result("a", PROSE), use("b", "Read"), result("b", numbered(TOML), **marker)]
    third = [*second, {"role": "assistant", "content": "None."}, {"role": "user", "content": "What about region 41?"}]
    fourth = [*third, use("c", "Bash"), result("c", PROSE + "\nend")]
    return [{"model": "claude-opus-5-6", "max_tokens": 9, "messages": deepcopy(turn)}
            for turn in (first, second, third, fourth)]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["token", "cache"])
async def test_anthropic_history_is_stable_and_reads_are_exact(mode):
    sent = await forwarded(mode, "/v1/messages", anthropic_turns())
    outputs = [body["messages"][2]["content"][0]["content"] for body in sent]
    assert len(outputs[0]) < len(PROSE)
    assert outputs == [outputs[0]] * 4
    assert all(body["messages"][4]["content"][0]["content"] == numbered(TOML) for body in sent[1:])
    assert "cache_control" not in sent[1]["messages"][2]["content"][0]


@pytest.mark.asyncio
async def test_shadow_mode_does_not_replay():
    turns = anthropic_turns()
    assert await forwarded("cache", "/v1/messages", turns, shadow_mode=True) == turns


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
async def test_openai_cache_mode_resends_compressed_history(path):
    if path.endswith("responses"):
        field = "input"
        history = [{"type": "function_call", "call_id": "x", "name": "bash", "arguments": "{}"},
                   {"type": "function_call_output", "call_id": "x", "output": PROSE}]
    else:
        field = "messages"
        history = [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "x", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}, tool(PROSE)]
    follow_up = [*history, {"role": "user", "content": "And region 41?"}]
    sent = await forwarded("cache", path, [{"model": "gpt-4o", field: turn} for turn in (history, follow_up)])
    assert len(json.dumps(sent[0])) < len(json.dumps(history))
    assert sent[1][field][:2] == sent[0][field]


def test_sent_history_is_bounded():
    for limits in ({"maxsize": 2}, {"max_bytes": 20}):
        history = SentHistory(**limits)
        for index in range(5):
            view = compression_view("/v1/messages", {"messages": [result(str(index), "long")]}, "cache")
            history.record(view, [{**view.messages[0], "content": f"short-{index}"}])
        assert len(history) == 2
        assert history._bytes == sum(map(len, history._entries.values()))
