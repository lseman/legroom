"""Run one agent against a temporary local HTTP proxy."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import uvicorn

from ..proxy.proxy_server import LegroomProxy
from .provider_cache import CachePricing


def launch(
    agent: str, args: list[str], *, target: str | None, savings_db: Path | None, price: float
) -> int:
    env = os.environ.copy()
    subscription = agent == "codex" and not env.get("OPENAI_API_KEY")
    if agent == "codex":
        upstream = target or env.get("OPENAI_BASE_URL") or (
            "https://chatgpt.com/backend-api/codex/responses"
            if subscription else "https://api.openai.com/v1"
        )
        upstream = upstream.rstrip("/").removesuffix("/v1")
    elif agent == "claude":
        upstream = target or env.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
    else:
        raise ValueError("Unsupported agent")
    url = urlsplit(upstream)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "Expected an HTTP(S) upstream base URL without credentials, query or fragment"
        )
    proxy = LegroomProxy(
        target_url=upstream,
        forward_client_auth=True,
        savings_db=savings_db,
        cache_pricing=CachePricing(uncached_input=price),
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{listener.getsockname()[1]}"
        command = [agent]
        if agent == "claude":
            env["ANTHROPIC_BASE_URL"] = base
        else:
            auth = (
                "requires_openai_auth=true" if subscription else 'env_key="OPENAI_API_KEY"'
            )
            env["OPENAI_BASE_URL"] = base + "/v1"
            command += [
                "-c",
                'model_provider="legroom"',
                "-c",
                'model_providers.legroom={name="Legroom",base_url="'
                + base
                + '/v1",' + auth + ',wire_api="responses",supports_websockets=false}',
            ]
        for key in ("NO_PROXY", "no_proxy"):
            env[key] = ",".join(filter(None, (env.get(key), "127.0.0.1")))
        server = uvicorn.Server(uvicorn.Config(proxy.app, log_level="warning", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Local proxy failed to start")
                time.sleep(0.01)
            return subprocess.run([*command, *args], env=env, check=False).returncode
        finally:
            server.should_exit = True
            thread.join(timeout=5)
