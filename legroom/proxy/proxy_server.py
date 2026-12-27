"""FastAPI proxy server — HTTP reverse proxy with compression and live stats."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import sqlite3
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from anyio import CancelScope
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.types import Receive, Scope, Send

from .._json import InvalidJSONValue, strict_loads
from .._version import __version__
from ..analysis.budget import BudgetCompressor, BudgetResult
from ..analysis.tokenizer import count_tokens_messages
from ..ccr.compression_store import CompressionStore
from ..ccr.marker_resolution import parse_retrieval_arguments
from ..ccr.tool_injection import create_ccr_tool_definition
from ..integration.calibration import CalibrationConfig, CalibrationController
from ..integration.provider_cache import (
    Backend,
    CacheMode,
    CachePricing,
    ProviderCachePolicy,
    ProviderCacheUsage,
    StreamingUsageParser,
    parse_cache_usage,
)
from ..runtime.compress import compress
from ..runtime.config import CompressConfig, CompressResult
from ..runtime.stable_prefix import StablePrefixCache
from .body_forwarding import select_outbound_body
from .compression_cache import CachedCompression, CompressionResultCache
from .headers import filter_request_headers, filter_response_headers
from .observability import ProxyMetrics
from .protocols import ProxyMode, compression_view, estimate_request_tokens, normalize_mode
from .proxy_state import ProxyState
from .savings import SavingsLedger
from .sent_history import SentHistory

_CCR_RETRIEVE_MAX_HOPS = 4

logger = logging.getLogger(__name__)


class _UpstreamStreamingResponse(StreamingResponse):
    """Close owned resources even if ASGI sending fails before iteration."""

    def __init__(self, *args: Any, cleanup: Callable[[], Awaitable[None]], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cleanup = cleanup
        self.on_complete: Callable[[], None] | None = None

    async def aclose(self) -> None:
        try:
            with CancelScope(shield=True):
                try:
                    close = getattr(self.body_iterator, "aclose", None)
                    if close is not None:
                        await close()
                finally:
                    await self._cleanup()
        finally:
            if self.on_complete is not None:
                callback, self.on_complete = self.on_complete, None
                callback()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.aclose()


_SURROGATE_CODEPOINT = re.compile(r"[\ud800-\udfff]")


def _parse_request_json(raw: bytes) -> Any:
    """Reject ambiguous objects and non-JSON numbers before choosing evidence."""
    try:
        document = strict_loads(raw.decode("utf-8-sig"))
        pending = [document]
        while pending:
            value = pending.pop()
            if isinstance(value, str):
                if _SURROGATE_CODEPOINT.search(value):
                    raise json.JSONDecodeError("unpaired Unicode surrogate", "", 0)
            elif isinstance(value, dict):
                pending.extend(value)
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
        return document
    except json.JSONDecodeError:
        raise
    except InvalidJSONValue as exc:
        raise json.JSONDecodeError("ambiguous field or non-finite number", "", 0) from exc
    except (RecursionError, ValueError) as exc:
        raise json.JSONDecodeError("request JSON exceeds parser limits", "", 0) from exc


class _BudgetExceeded(Exception):
    def __init__(self, estimated_tokens: int, budget: int) -> None:
        super().__init__("Estimated input exceeds the configured token budget")
        self.estimated_tokens = estimated_tokens
        self.budget = budget


def _with_raw_headers(response: Response, headers: list[tuple[bytes, bytes]]) -> Response:
    """Attach filtered raw headers without collapsing repeated fields."""
    response.raw_headers = headers
    return response


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage httpx client lifecycle."""
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(300.0, connect=10.0),
        http2=False,
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
        ),
    )
    _app.state.http_client = client
    yield
    await client.aclose()


def _resolve_api_key(api_key: str | None = None) -> str | None:
    """Resolve API key from parameter or environment variable."""
    if api_key:
        return api_key
    # Check environment variables in order of precedence
    for env_var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LEGROOM_API_KEY"):
        key = os.environ.get(env_var)
        if key:
            return key
    return None


class LegroomProxy:
    """FastAPI-based reverse proxy with compression tracking and dashboard."""

    def __init__(
        self,
        target_url: str | None = None,
        api_key: str | None = None,
        compress_context: bool = True,
        max_history: int = 1000,
        cors_origins: list[str] | None = None,
        max_compression_concurrency: int = 8,
        compression_timeout: float = 60.0,
        mode: str = "token",
        compression_cache_size: int = 256,
        compression_cache_ttl: float = 300.0,
        provider_cache_mode: CacheMode = "off",
        provider_cache_key: str | None = None,
        provider_cache_ttl: str | None = None,
        backend: Backend = "openai",
        cache_pricing: CachePricing | None = None,
        shadow_mode: bool = False,
        calibration_config: CalibrationConfig | None = None,
        quality_evaluator: Callable[
            [list[dict[str, Any]], list[dict[str, Any]]], float
        ]
        | None = None,
        target_budget: int | None = None,
        budget_max_iterations: int = 3,
        budget_policy: str = "forward",
        savings_db: Path | None = None,
        forward_client_auth: bool = False,
    ) -> None:
        if target_budget is not None and (isinstance(target_budget, bool) or not isinstance(target_budget, int) or target_budget <= 0):
            raise ValueError("target_budget must be a positive integer")
        if isinstance(budget_max_iterations, bool) or not isinstance(budget_max_iterations, int) or budget_max_iterations <= 0:
            raise ValueError("budget_max_iterations must be a positive integer")
        if budget_policy not in {"forward", "reject"}:
            raise ValueError("budget_policy must be 'forward' or 'reject'")
        if budget_policy == "reject" and target_budget is None:
            raise ValueError("budget_policy='reject' requires target_budget")
        if budget_policy == "reject" and shadow_mode:
            raise ValueError("budget_policy='reject' cannot be combined with shadow_mode")
        self.budget_policy = budget_policy
        self.target_budget = target_budget
        self.budget_max_iterations = budget_max_iterations
        # Resolve API key from parameter or environment variable
        self.api_key = None if forward_client_auth else _resolve_api_key(api_key)
        self._anthropic_key = None if forward_client_auth else api_key or os.getenv("ANTHROPIC_API_KEY")
        self._savings = SavingsLedger(savings_db) if savings_db else None

        # Use default target if not specified
        if target_url is None:
            target_url = os.environ.get(
                "LEGROOM_TARGET_URL",
                "http://127.0.0.1:8080/v1/chat/completions",
            )
        self.target_url = target_url
        self.compress_context = compress_context
        self.mode: ProxyMode = normalize_mode(mode)
        self._state = ProxyState(max_history=max_history)
        self._compression_cache = CompressionResultCache(
            maxsize=compression_cache_size, ttl_seconds=compression_cache_ttl
        )
        self._sent_history = SentHistory()
        self._metrics = ProxyMetrics()
        self.backend = backend
        self._provider_cache = ProviderCachePolicy(
            mode=provider_cache_mode,
            key=provider_cache_key,
            ttl=provider_cache_ttl,
            backend=backend,
        )
        self._cache_pricing = cache_pricing or CachePricing()
        self.shadow_mode = shadow_mode
        self._calibration = CalibrationController(calibration_config)
        self._quality_evaluator = quality_evaluator
        self._cors_origins = cors_origins
        self._compression_store = CompressionStore()
        # Shared stable-prefix cache for llama.cpp backend — keeps one
        # LRU cache across all requests so the compressed system prompt
        # stays identical turn-over-turn.
        self._stable_prefix_cache: StablePrefixCache | None = (
            StablePrefixCache() if backend == "llama_cpp" else None
        )
        if isinstance(max_compression_concurrency, bool) or not isinstance(max_compression_concurrency, int) or max_compression_concurrency < 1:
            raise ValueError("max_compression_concurrency must be a positive integer")
        if isinstance(compression_timeout, bool) or not isinstance(compression_timeout, (int, float)) or not math.isfinite(compression_timeout) or compression_timeout <= 0:
            raise ValueError("compression_timeout must be finite and positive")
        self._compression_slots = asyncio.Semaphore(max_compression_concurrency)
        self._compression_tasks: set[asyncio.Task[CompressResult | BudgetResult]] = set()
        self._compression_timeout = compression_timeout

        # Create FastAPI app with lifespan
        self.app = FastAPI(
            title="Legroom — Context Compression Proxy",
            description="Reverse proxy with real-time compression tracking",
            version=__version__,
            lifespan=_lifespan,
        )

        # Add CORS middleware
        if cors_origins:
            self.app.add_middleware(
                CORSMiddleware,
                allow_origins=cors_origins,
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )

        # Add routes
        self._setup_routes()

    def _setup_routes(self) -> None:
        """Set up all API routes."""
        # Proxy routes
        self.app.add_api_route(
            "/v1/chat/completions",
            self._handle_request,
            methods=["POST"],
            summary="Proxy request to LLM API",
        )
        self.app.add_api_route(
            "/v1/responses",
            self._handle_request,
            methods=["POST"],
            summary="Proxy OpenAI Responses request",
        )
        self.app.add_api_route(
            "/",
            self._handle_request,
            methods=["POST"],
            summary="Proxy request to LLM API",
        )

        # API routes for dashboard
        self.app.add_api_route("/api/stats", self._get_stats, methods=["GET"])
        self.app.add_api_route("/api/history", self._get_history, methods=["GET"])
        self.app.add_api_route("/api/read-lifecycle", self._get_read_lifecycle, methods=["GET"])
        self.app.add_api_route("/api/ccr", self._get_ccr_stats, methods=["GET"])
        self.app.add_api_route("/api/cache-stats", self._get_cache_stats, methods=["GET"])
        self.app.add_api_route("/livez", self._get_liveness, methods=["GET"])
        self.app.add_api_route("/readyz", self._get_readiness, methods=["GET"])
        self.app.add_api_route("/metrics", self._get_metrics, methods=["GET"])

        # WebSocket for live updates
        self.app.add_api_route("/ws/events", self._websocket_endpoint, methods=["GET"])

        # Serve dashboard at root
        self.app.add_api_route(
            "/",
            self._serve_dashboard,
            methods=["GET"],
            response_class=HTMLResponse,
        )

        # SSE for live event stream
        self.app.add_api_route(
            "/api/events",
            self._sse_endpoint,
            methods=["GET"],
        )
        self.app.add_api_route(
            "/{path:path}",
            self._handle_request,
            methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"],
            summary="Byte-faithful upstream passthrough",
        )

    async def _serve_dashboard(self, request: Request) -> HTMLResponse:
        """Serve the dashboard HTML."""
        from .proxy_dashboard import get_dashboard_html
        return HTMLResponse(content=get_dashboard_html())

    async def _run_compression(
        self,
        compressor: Callable[..., CompressResult | BudgetResult],
        messages: list[dict[str, Any]],
        *,
        model: str,
        config: CompressConfig,
        compression_store: CompressionStore | None = None,
    ) -> CompressResult | BudgetResult:
        """Bound submitted work until its real thread lifetime ends.

        Queue time consumes the same deadline. Shielding prevents a timeout or
        disconnected caller from cancelling the task that owns the worker slot.
        No task is submitted for callers that time out waiting for a slot.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._compression_timeout
        await asyncio.wait_for(self._compression_slots.acquire(), self._compression_timeout)
        remaining = deadline - loop.time()
        if remaining <= 0:
            self._compression_slots.release()
            raise TimeoutError
        try:
            worker = asyncio.create_task(asyncio.to_thread(
                compressor, messages, model=model, config=config,
                compression_store=compression_store if compression_store is not None else self._compression_store.fork(),
                shared_prefix_cache=self._stable_prefix_cache,
            ))
        except BaseException:
            self._compression_slots.release()
            raise
        self._compression_tasks.add(worker)

        def completed(task: asyncio.Task[CompressResult | BudgetResult]) -> None:
            self._compression_tasks.discard(task)
            self._compression_slots.release()
            # Retrieve late exceptions even when the request already timed out.
            if not task.cancelled():
                task.exception()

        worker.add_done_callback(completed)
        return await asyncio.wait_for(asyncio.shield(worker), remaining)

    async def _handle_request(self, request: Request) -> Response:
        """Compress recognized protocols and transparently forward everything else."""
        route = request.url.path if request.url.path in {
            "/v1/chat/completions", "/v1/responses", "/v1/messages"
        } else "passthrough"
        started = self._metrics.begin()

        def release_retrievals() -> None:
            lease = getattr(request.state, "retrieval_lease", None)
            if lease is not None:
                lease.close()
                request.state.retrieval_lease = None

        try:
            response = await self._handle_request_inner(request)
        except BaseException:
            release_retrievals()
            self._metrics.finish(request.method, route, 500, started)
            raise
        response.headers.setdefault("x-legroom-request-id", request.state.request_id)
        budget_status = getattr(request.state, "budget_status", None)
        if budget_status is not None:
            response.headers["x-legroom-token-budget"] = str(self.target_budget)
            response.headers["x-legroom-estimated-input-tokens"] = str(budget_status)
            response.headers["x-legroom-budget-met"] = str(budget_status <= self.target_budget).lower()
        if isinstance(response, StreamingResponse):
            original_iterator = response.body_iterator

            completed = False

            def finish() -> None:
                nonlocal completed
                if not completed:
                    completed = True
                    release_retrievals()
                    self._metrics.finish(request.method, route, response.status_code, started)

            async def measured_stream() -> AsyncIterator[bytes | str | memoryview]:
                try:
                    async for chunk in original_iterator:
                        yield chunk
                finally:
                    try:
                        with CancelScope(shield=True):
                            close = getattr(original_iterator, "aclose", None)
                            if close is not None:
                                await close()
                    finally:
                        finish()

            if isinstance(response, _UpstreamStreamingResponse):
                response.on_complete = finish

            response.body_iterator = measured_stream()
        else:
            release_retrievals()
            self._metrics.finish(request.method, route, response.status_code, started)
        return response

    async def _handle_request_inner(self, request: Request) -> Response:
        request_id = str(uuid.uuid4())[:8]
        request.state.request_id = request_id
        try:
            original_body = await request.body()
            path = request.url.path
            body: dict[str, Any] | None = None
            view = None
            body_mutated = False

            if request.method == "POST" and path in {"/v1/chat/completions", "/v1/responses", "/v1/messages"}:
                body = _parse_request_json(original_body)
                if not isinstance(body, dict):
                    return JSONResponse(
                        {"error": {"type": "invalid_request", "message": "JSON body must be an object"}},
                        status_code=400,
                    )
                view = compression_view(path, body, self.mode)

            before = None
            if self._savings and view and body and self.compress_context and not self.shadow_mode:
                before = await asyncio.to_thread(estimate_request_tokens, body, view)

            # Earlier items need restoring even when this turn has nothing to compress.
            if self.mode == "cache" and self.compress_context and not self.shadow_mode and view and body:
                body_mutated = self._sent_history.replay(view, body)

            if self.compress_context and view is not None and view.messages:
                assert body is not None
                selected_budget = None
                if self.target_budget is not None:
                    frozen_cost = max(0, estimate_request_tokens(body, view) - count_tokens_messages(view.messages, view.model))
                    selected_budget = max(1, self.target_budget - frozen_cost)
                policy = json.dumps({
                    "version": 6, "queries": view.queries, "ccr": path == "/v1/chat/completions",
                    "sequential_normalization": False, "whitespace_normalization": False,
                    "cache_align_enabled": False,
                    "backend": self.backend,
                    "target_budget": self.target_budget,
                    "selected_budget": selected_budget,
                    "budget_max_iterations": self.budget_max_iterations,
                    "disabled_phases": self._calibration.disabled_phases,
                }, sort_keys=True)

                # ---- Tool schema canonicalization (llama.cpp KV cache) ----
                # Tool definitions are 10-50KB sent in full every request.
                # If key ordering or formatting differs between requests
                # with the same schema, the KV cache misses. Canonicalize
                # the tools field so identical schemas produce identical
                # tokenized prefixes.
                if self.backend == "llama_cpp" and body is not None:
                    from ..compressors.tool_schema_canonicalizer import (
                        ToolSchemaCanonicalizer,
                    )
                    schema_canon = ToolSchemaCanonicalizer()
                    canon_result = schema_canon.canonicalize_body(body)
                    if canon_result.canonicalized_count > 0:
                        body = canon_result.body
                        body_mutated = True

                # Cached values contain full conversations. Both their original
                # context and the active calibration policy must match, even on
                # stable-prefix hits. Prefix reuse remains an internal cache.
                cache_key = self._compression_cache.key(
                    protocol=view.protocol, model=view.model, mode=self.mode,
                    messages=view.messages, policy=policy,
                )

                cached = self._compression_cache.get(cache_key)
                if (
                    cached is not None
                    and cached.ccr_hashes
                    and not self._compression_store.contains_all(cached.ccr_hashes)
                ):
                    self._compression_cache.discard(cache_key)
                    cached = None
                if cached is None:
                    config = CompressConfig(
                        optimize=True,
                        protect_recent=0,
                        ccr_enabled=path == "/v1/chat/completions",
                        read_lifecycle_enabled=path == "/v1/chat/completions",
                        disabled_phases=self._calibration.disabled_phases,
                        message_queries=view.queries,
                        backend=self.backend,
                        # UUIDs, timestamps, and hashes can be answer evidence.
                        # Backend choice does not authorize replacing their values.
                        cache_align_enabled=False,
                        # Decompose into stable prefix + conversation tail so
                        # the compressed prefix is cached and reused identically
                        # across requests — the key to llama.cpp KV cache hits.
                        stable_prefix_cache_enabled=self.backend == "llama_cpp" and selected_budget is None,
                    )
                    compressor = compress if selected_budget is None else BudgetCompressor(
                        target_budget=selected_budget, min_budget=1,
                        max_iterations=self.budget_max_iterations,
                    ).compress
                    result: CompressResult | BudgetResult
                    staged_store = self._compression_store.fork()
                    try:
                        result = await self._run_compression(
                            compressor, view.messages, model=view.model, config=config,
                            compression_store=staged_store,
                        )
                    except TimeoutError:
                        logger.warning(
                            "Compression timed out after %.0fs; falling back to uncompressed",
                            self._compression_timeout,
                        )
                        self._metrics.record_error("compression_timeout")
                        token_count = count_tokens_messages(view.messages, view.model)
                        result = CompressResult(
                            messages=list(view.messages),
                            tokens_before=token_count,
                            tokens_after=token_count,
                            tokens_saved=0,
                            transforms_applied=["compression_timeout"],
                            warnings=[f"compression timed out after {self._compression_timeout:.0f}s"],
                        )
                    quality: float | None = None
                    quality_evaluation_failed = False
                    if self._quality_evaluator is not None:
                        try:
                            quality = self._quality_evaluator(view.messages, result.messages)
                            if isinstance(quality, bool) or not isinstance(quality, (int, float)) or not 0 <= quality <= 1:
                                raise ValueError("quality evaluator must return a number from 0 to 1")
                        except Exception as exc:  # noqa: BLE001 - injected evaluators define errors
                            logger.warning("Quality evaluator failed: %s", exc)
                            self._metrics.record_error("quality_evaluator")
                            quality = None
                            quality_evaluation_failed = True
                    ccr_hashes = result.metadata.get("ccr_hashes") if result.metadata else None
                    phase_reports = result.metadata.get("phase_reports", []) if result.metadata else []
                    if isinstance(phase_reports, list):
                        self._calibration.record_reports(phase_reports, quality=quality)
                        for report in phase_reports:
                            if isinstance(report, dict):
                                self._metrics.record_phase_report(report)
                        self._metrics.set_calibration_disabled(
                            self._calibration.disabled_phases
                        )
                    for warning in result.warnings:
                        if "failed:" in warning.lower():
                            phase = warning.split(" failed:", 1)[0].lower().replace(" ", "_")
                            self._metrics.record_error(f"phase_{phase}")
                    quality_rollback = quality_evaluation_failed or (
                        quality is not None and quality < self._calibration.config.minimum_quality
                    )
                    publication_failed = False
                    if ccr_hashes and not quality_rollback and not self.shadow_mode:
                        publication_failed = not self._compression_store.publish(staged_store, tuple(ccr_hashes))
                    if quality_rollback or publication_failed:
                        cached = CachedCompression(
                            messages=view.messages,
                            tokens_before=result.tokens_before,
                            tokens_after=result.tokens_before,
                            transforms=["retrieval_store_rollback" if publication_failed else "quality_rollback"],
                        )
                        ccr_hashes = None
                        if publication_failed:
                            result.warnings.append("Retrieval store publication failed: original messages preserved")
                        self._metrics.record_error("retrieval_store_rollback" if publication_failed else "quality_rollback")
                    else:
                        if ccr_hashes:
                            self._state.record_ccr_store(len(ccr_hashes))
                        cached = CachedCompression(
                            messages=result.messages,
                            tokens_before=result.tokens_before,
                            tokens_after=result.tokens_after,
                            transforms=result.transforms_applied,
                            ccr_hashes=tuple(ccr_hashes or ()),
                        )
                    self._compression_cache.put(cache_key, cached)
                    transforms = list(cached.transforms)
                    warnings = result.warnings
                else:
                    transforms = [*cached.transforms, "compression_cache_hit"]
                    warnings = []

                if cached.ccr_hashes and not self.shadow_mode:
                    lease = self._compression_store.acquire(cached.ccr_hashes)
                    if lease is None:
                        self._compression_cache.discard(cache_key)
                        cached = CachedCompression(
                            messages=view.messages, tokens_before=cached.tokens_before,
                            tokens_after=cached.tokens_before, transforms=["retrieval_lease_rollback"],
                        )
                        transforms = list(cached.transforms)
                        warnings = [*warnings, "Retrieval references expired before forwarding; original messages preserved"]
                        self._metrics.record_error("retrieval_lease_rollback")
                    else:
                        request.state.retrieval_lease = lease

                assert body is not None
                if self.shadow_mode:
                    self._metrics.record_shadow(cached.tokens_before, cached.tokens_after)
                    transforms = [*transforms, "shadow_mode"]
                else:
                    # Retrieval markers can expire, so they must not be resent later.
                    if self.mode == "cache" and not cached.ccr_hashes:
                        self._sent_history.record(view, cached.messages)
                    body_mutated = view.apply(
                        body, cached.messages, allow_system_prefix=bool(cached.ccr_hashes)
                    ) or body_mutated
                self._state.record_request(
                    request_id=request_id,
                    model=view.model,
                    messages_before=len(view.messages),
                    tokens_before=cached.tokens_before,
                    tokens_after=cached.tokens_after,
                    transforms_applied=transforms,
                    warnings=warnings,
                )
                if cached.has_ccr and path == "/v1/chat/completions" and not self.shadow_mode:
                    tools = body.setdefault("tools", [])
                    names = {
                        tool.get("function", {}).get("name")
                        for tool in tools
                        if isinstance(tool, dict)
                    }
                    if "ccr_retrieve" not in names:
                        tools.append(create_ccr_tool_definition())
                        body_mutated = True

            if body is not None and view is not None:
                body_mutated = self._provider_cache.apply(
                    body, protocol=view.protocol
                ) or body_mutated

            if self.target_budget is not None and body is not None and view is not None:
                request.state.budget_status = estimate_request_tokens(body, view)
                if self.budget_policy == "reject" and request.state.budget_status > self.target_budget:
                    raise _BudgetExceeded(request.state.budget_status, self.target_budget)

            headers = filter_request_headers(request.headers.raw)
            if path == "/v1/messages" or path.startswith("/v1/messages/"):
                if self._anthropic_key and not any(k.lower() in (b"x-api-key", b"authorization") for k, _ in headers):
                    headers.append((b"x-api-key", self._anthropic_key.encode("latin-1")))
            elif self.api_key:
                headers = [(key, value) for key, value in headers if key.lower() != b"authorization"]
                headers.append((b"authorization", f"Bearer {self.api_key}".encode("latin-1")))
            outbound = select_outbound_body(
                body=body or {}, original=original_body, mutated=body_mutated
            )
            client = self.app.state.http_client
            target = self._target_for(request)
            upstream_request = client.build_request(
                request.method, target, content=outbound.content, headers=headers
            )
            after = before
            if before is not None and body_mutated and body and view:
                after = await asyncio.to_thread(estimate_request_tokens, body, view)

            async def record_savings() -> None:
                if (self._savings is not None and before is not None and after is not None
                        and upstream.is_success):
                    try:
                        await asyncio.to_thread(self._savings.record, before, after,
                                                self._cache_pricing.uncached_input)
                    except sqlite3.Error:
                        logger.warning("Could not persist compression totals")

            upstream = await client.send(upstream_request, stream=True)
            is_stream = bool(body and body.get("stream"))

            if is_stream:
                usage_parser = StreamingUsageParser()

                cleanup_started = False

                async def cleanup() -> None:
                    nonlocal cleanup_started
                    if cleanup_started:
                        return
                    cleanup_started = True
                    self._record_provider_usage(usage_parser.usage)
                    with CancelScope(shield=True):
                        await upstream.aclose()

                async def stream_generator() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in upstream.aiter_raw():
                            usage_parser.feed(chunk)
                            yield chunk
                        await record_savings()
                    finally:
                        await cleanup()

                response = _UpstreamStreamingResponse(
                    stream_generator(), status_code=upstream.status_code, media_type=None,
                    cleanup=cleanup,
                )
                return _with_raw_headers(
                    response, filter_response_headers(upstream.headers.raw, streaming=True)
                )

            try:
                raw_body = b"".join([chunk async for chunk in upstream.aiter_raw()])
            finally:
                with CancelScope(shield=True):
                    await upstream.aclose()
            if path == "/v1/chat/completions" and body and upstream.status_code == 200 and "tools" in body:
                try:
                    response_document = json.loads(raw_body)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    response_document = None
                if isinstance(response_document, dict):
                    response_document, upstream, recalled_body = await self._resolve_ccr_retrieve_loop(
                        client, body, response_document, headers, upstream, target,
                        budget_observer=lambda tokens: setattr(request.state, "budget_status", tokens),
                    )
                    if recalled_body is not None:
                        raw_body = recalled_body

            try:
                final_document = json.loads(raw_body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                final_document = None
            if isinstance(final_document, dict):
                self._record_provider_usage(parse_cache_usage(final_document))

            await record_savings()
            standard_response = Response(content=raw_body, status_code=upstream.status_code)
            return _with_raw_headers(
                standard_response, filter_response_headers(upstream.headers.raw, streaming=False)
            )
        except _BudgetExceeded as exc:
            request.state.budget_status = exc.estimated_tokens
            self._metrics.record_error("budget_exceeded")
            return JSONResponse({"error": {
                "type": "context_budget_exceeded",
                "message": str(exc),
                "budget": exc.budget,
                "estimated_input_tokens": exc.estimated_tokens,
            }}, status_code=413)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse(
                {"error": {"type": "invalid_request", "message": "Request body must be valid UTF-8 JSON"}},
                status_code=400,
            )
        except httpx.TimeoutException:
            self._metrics.record_error("upstream_timeout")
            logger.warning("Proxy %s upstream timeout", request_id)
            return JSONResponse(
                {"error": {"type": "upstream_timeout", "message": "Upstream request timed out"}},
                status_code=504,
            )
        except httpx.HTTPError as exc:
            self._metrics.record_error("upstream_transport")
            logger.warning("Proxy %s upstream transport error: %s", request_id, type(exc).__name__)
            return JSONResponse(
                {"error": {"type": "upstream_error", "message": "Upstream request failed"}},
                status_code=502,
            )

    def _record_provider_usage(self, usage: ProviderCacheUsage) -> None:
        self._metrics.record_cache_usage(
            input_tokens=usage.input_tokens,
            write_tokens=usage.cache_write_tokens,
            read_tokens=usage.cached_tokens,
            cost_usd=usage.cost(self._cache_pricing),
        )

    def _target_for(self, request: Request) -> str:
        """Resolve a request path against a base URL or legacy full route URL."""
        target = urlsplit(self.target_url)
        known = {"/v1/chat/completions", "/v1/responses", "/v1/messages"}
        if (request.url.path == "/v1/responses" and target.path.endswith("/responses")) or request.url.path == target.path:
            path = target.path
        elif target.path in known:
            path = request.url.path
        else:
            path = f"{target.path.rstrip('/')}/{request.url.path.lstrip('/')}"
        return urlunsplit((target.scheme, target.netloc, path, request.url.query, ""))
    async def _resolve_ccr_retrieve_loop(
        self,
        client: httpx.AsyncClient,
        request_body: dict[str, Any],
        response_body: dict[str, Any],
        headers: list[tuple[bytes, bytes]],
        initial_response: httpx.Response,
        target_url: str,
        budget_observer: Callable[[int], None] | None = None,
    ) -> tuple[dict[str, Any], httpx.Response, bytes | None]:
        """Resolve any ccr_retrieve tool calls server-side and re-call upstream.

        The proxy — not the client agent harness — owns the CCR store, so it
        must answer ccr_retrieve calls itself: it appends the assistant's
        tool_calls turn plus a synthetic tool result message per call to the
        conversation and re-posts to the upstream API, transparently to the
        caller. Upstream speaks the OpenAI chat-completions wire format (see
        LEGROOM_TARGET_URL / finish_reason handling above), so responses are
        read as `choices[0].message` with `finish_reason == "tool_calls"`,
        not Anthropic's `stop_reason`/`content` blocks. Bounded by
        _CCR_RETRIEVE_MAX_HOPS in case of a pathological loop.
        """
        body = dict(request_body)
        resp_body = response_body
        last_resp: httpx.Response = initial_response
        recalled_body: bytes | None = None

        for _ in range(_CCR_RETRIEVE_MAX_HOPS):
            choices = resp_body.get("choices")
            # Do not pick a completion on the caller's behalf or construct a
            # partial tool-result turn. Unsupported responses pass through.
            if not isinstance(choices, list) or len(choices) != 1:
                break
            choice = choices[0]
            if not isinstance(choice, dict) or choice.get("finish_reason") != "tool_calls":
                break
            message = choice.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                break
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list) or not tool_calls:
                break
            if not all(
                isinstance(call, dict)
                and isinstance(call.get("id"), str) and bool(call["id"])
                and call.get("type", "function") == "function"
                and isinstance(call.get("function"), dict)
                and call["function"].get("name") == "ccr_retrieve"
                for call in tool_calls
            ):
                break
            if len({call["id"] for call in tool_calls}) != len(tool_calls):
                break
            retrieve_calls = tool_calls
            # This upstream call has already been billed, including when the
            # expanded follow-up is rejected before it can be sent.
            self._record_provider_usage(parse_cache_usage(resp_body))

            tool_messages = []
            for call in retrieve_calls:
                func = call.get("function", {})
                hash_key = parse_retrieval_arguments(func.get("arguments"))
                original = self._compression_store.retrieve(hash_key) if hash_key is not None else None
                if hash_key is None:
                    result_content = "[Invalid ccr_retrieve arguments: expected an object with a 1-64 character lowercase hexadecimal hash.]"
                elif original is not None:
                    self._state.record_ccr_retrieve()
                    result_content = original
                else:
                    result_content = f"[No content found for hash={hash_key!r} — it may have expired.]"
                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": result_content,
                })

            messages = list(body.get("messages", []))
            messages.append(message)
            messages.extend(tool_messages)
            body = {**body, "messages": messages}

            if self.target_budget is not None:
                retry_view = compression_view("/v1/chat/completions", body, self.mode)
                if retry_view is not None:
                    estimate = estimate_request_tokens(body, retry_view)
                    if budget_observer is not None:
                        budget_observer(estimate)
                    if self.budget_policy == "reject" and estimate > self.target_budget:
                        raise _BudgetExceeded(estimate, self.target_budget)

            outbound = select_outbound_body(body=body, original=b"", mutated=True)
            retry_headers = [
                (name, value) for name, value in headers if name.lower() != b"accept-encoding"
            ]
            retry_headers.append((b"accept-encoding", b"identity"))
            retry_request = client.build_request(
                "POST", target_url, content=outbound.content, headers=retry_headers
            )
            last_resp = await client.send(retry_request, stream=True)
            try:
                recalled_body = b"".join([chunk async for chunk in last_resp.aiter_raw()])
            finally:
                with CancelScope(shield=True):
                    await last_resp.aclose()
            try:
                parsed_response = json.loads(recalled_body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                break
            if not isinstance(parsed_response, dict):
                break
            resp_body = parsed_response
            if last_resp.status_code != 200:
                break

        return resp_body, last_resp, recalled_body

    async def _get_stats(self) -> JSONResponse:
        """Return aggregate stats."""
        return JSONResponse(content={
            **self._state.get_stats(),
            "mode": self.mode,
            "shadow_mode": self.shadow_mode,
            "inflight_requests": self._metrics.inflight,
            "compression_workers": len(self._compression_tasks),
            "retrieval_store": self._compression_store.get_stats(),
            "provider_cache": {
                "mode": self._provider_cache.mode,
                "input_tokens": self._metrics.cache_input_tokens,
                "write_tokens": self._metrics.cache_write_tokens,
                "read_tokens": self._metrics.cache_read_tokens,
                "cost_usd": self._metrics.cache_cost_usd,
            },
            "calibration": [asdict(snapshot) for snapshot in self._calibration.snapshots()],
            "uptime_seconds": round(__import__("time").time() - self._metrics.started_at, 3),
            "phase_reports": {
                "phase_status": dict(self._metrics.phase_status),
                "phase_latency_ms": dict(self._metrics.phase_latency_ms),
                "phase_token_delta": dict(self._metrics.phase_token_delta),
            },
        })

    async def _get_liveness(self) -> JSONResponse:
        return JSONResponse(content={"service": "legroom-proxy", "alive": True})

    async def _get_readiness(self) -> JSONResponse:
        client = getattr(self.app.state, "http_client", None)
        ready = client is not None and not client.is_closed
        return JSONResponse(
            content={"service": "legroom-proxy", "ready": ready},
            status_code=200 if ready else 503,
        )

    async def _get_metrics(self) -> Response:
        stats = self._state.get_stats()
        cache = self._compression_cache
        operational = self._metrics.render_prometheus()
        compression = (
            "# HELP legroom_compression_tokens_total Compression token totals.\n"
            "# TYPE legroom_compression_tokens_total counter\n"
            f'legroom_compression_tokens_total{{kind="before"}} {stats["total_tokens_before"]}\n'
            f'legroom_compression_tokens_total{{kind="after"}} {stats["total_tokens_after"]}\n'
            f'legroom_compression_tokens_total{{kind="saved"}} {stats["total_tokens_saved"]}\n'
            "# HELP legroom_compression_cache_requests_total Compression cache lookups.\n"
            "# TYPE legroom_compression_cache_requests_total counter\n"
            f'legroom_compression_cache_requests_total{{result="hit"}} {cache.hits}\n'
            f'legroom_compression_cache_requests_total{{result="miss"}} {cache.misses}\n'
        )
        # Prefix cache metrics (llama.cpp KV-cache alignment)
        if self._stable_prefix_cache is not None:
            pfx = self._stable_prefix_cache.metrics
            compression += (
                "# HELP legroom_stable_prefix_cache_requests_total Stable prefix cache lookups.\n"
                "# TYPE legroom_stable_prefix_cache_requests_total counter\n"
                f'legroom_stable_prefix_cache_requests_total{{result="hit"}} {pfx.hits}\n'
                f'legroom_stable_prefix_cache_requests_total{{result="miss"}} {pfx.misses}\n'
            )
        return Response(
            content=operational + compression,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    async def _get_history(self, limit: int = 50, offset: int = 0) -> JSONResponse:
        """Return recent request history."""
        return JSONResponse(content={
            "history": self._state.get_history(limit=limit, offset=offset),
            "total": len(self._state._history),
        })

    async def _get_read_lifecycle(self) -> JSONResponse:
        """Return read lifecycle stats."""
        return JSONResponse(content=self._state.get_read_lifecycle_stats())

    async def _get_ccr_stats(self) -> JSONResponse:
        """Return CCR store stats."""
        return JSONResponse(content={
            "total_stored": self._state.total_ccr_stored,
            "total_retrieved": self._state.total_ccr_retrieved,
        })

    async def _get_cache_stats(self) -> JSONResponse:
        """Return compression-result and prefix cache statistics."""
        dedup_cache = self._compression_cache
        result: dict[str, Any] = {
            "compression_results": {
                "hits": dedup_cache.hits,
                "misses": dedup_cache.misses,
                "size": dedup_cache.size,
                "hit_rate": round(dedup_cache.ratio * 100, 1),
            },
        }
        if self._stable_prefix_cache is not None:
            result["stable_prefix"] = self._stable_prefix_cache.to_dict()
        return JSONResponse(content=result)

    async def _sse_endpoint(self, request: Request) -> StreamingResponse:
        """Server-Sent Events endpoint for live updates (WebSocket fallback)."""

        async def event_stream() -> AsyncIterator[str]:
            queue = self._state.subscribe()
            try:
                while True:
                    event = await self._state.get_live_event(queue, timeout=15)
                    if event:
                        yield f"data: {json.dumps(event)}\n\n"
                    else:
                        yield ": keepalive\n\n"
            finally:
                self._state.unsubscribe(queue)

        resp = StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
        )
        # SSE must NOT carry Content-Length — h11 rejects streaming bodies with it
        resp.headers["Cache-Control"] = "no-cache"
        resp.headers["Connection"] = "keep-alive"
        resp.headers["X-Accel-Buffering"] = "no"
        # Explicitly drop Content-Length so h11 uses chunked transfer
        del resp.headers["content-length"]
        return resp

    async def _websocket_endpoint(self, websocket: WebSocket) -> None:
        """WebSocket endpoint for live updates."""
        await websocket.accept()
        queue = self._state.subscribe()
        try:
            while True:
                event = await self._state.get_live_event(queue, timeout=30)
                if event:
                    await websocket.send_json(event)
                else:
                    # Send keepalive
                    await websocket.send_json({"type": "keepalive"})
        except WebSocketDisconnect:
            logger.info("Dashboard WebSocket disconnected")
        finally:
            self._state.unsubscribe(queue)

    def get_state(self) -> ProxyState:
        """Return the central state tracker."""
        return self._state
