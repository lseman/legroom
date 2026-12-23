"""CLI interface for legroom — compression proxy and dashboard."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import stat
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..analysis.cache_audit import audit_cache
from ..proxy.savings import SavingsLedger, default_database
from .provider_cache import Backend, CacheMode, CachePricing


def _load_conversation_json(content: str) -> Any:
    """Reject ambiguous fields and numbers that cannot survive JSON round trips."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"nonstandard JSON constant: {value}")

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("JSON number exceeds finite floating-point range")
        return number

    return json.loads(content, object_pairs_hook=unique_object,
                      parse_constant=reject_constant, parse_float=finite_float)


def _read_conversation(filename: str) -> list[dict[str, Any]]:
    raw = sys.stdin.read() if filename == "-" else Path(filename).read_text(encoding="utf-8")
    messages = _load_conversation_json(raw)
    if not isinstance(messages, list) or any(not isinstance(msg, dict) for msg in messages):
        raise ValueError("Input must be a JSON array of message objects")
    return messages


def _atomic_write_output(filename: str, data: bytes) -> None:
    """Replace a completed artifact without truncating an existing destination."""
    requested = Path(filename)
    try:
        status = requested.stat()
    except FileNotFoundError:
        mode = None
    else:
        if not stat.S_ISREG(status.st_mode):
            requested.write_bytes(data)
            return
        mode = stat.S_IMODE(status.st_mode)
    destination = requested.resolve()
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".legroom-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            if mode is not None:
                os.chmod(temporary, mode)
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def compress_stdin(
    input_file: str = "-",
    model: str = "gpt-4o",
    output_file: str = "-",
    protect_recent: int = 0,
    no_optimize: bool = False,
    no_ccr: bool = False,
    target_budget: int | None = None,
    min_budget: int = 1,
    max_iterations: int = 3,
) -> None:
    """Compress messages from stdin (or file) and output result."""
    from ..analysis.budget import BudgetResult, compress_with_budget
    from ..runtime.compress import compress
    from ..runtime.config import CompressConfig, CompressResult

    try:
        messages = _read_conversation(input_file)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        print(f"Error: Invalid input: {exc}", file=sys.stderr)
        sys.exit(1)

    config = CompressConfig(
        optimize=not no_optimize,
        ccr_enabled=not no_ccr,
        protect_recent=protect_recent,
    )

    result: CompressResult | BudgetResult
    budget_metadata = None
    if target_budget is None:
        result = compress(messages, model=model, config=config)
    else:
        try:
            budget_result = compress_with_budget(
                messages, model=model, config=config, target_budget=target_budget,
                min_budget=min_budget, max_iterations=max_iterations,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        result = budget_result
        budget_metadata = {
            "budget": budget_result.budget,
            "budget_met": budget_result.budget_met,
            "metadata": budget_result.metadata,
        }

    output = {
        "messages": result.messages,
        "tokens_before": result.tokens_before,
        "tokens_after": result.tokens_after,
        "tokens_saved": result.tokens_saved,
        "transforms_applied": result.transforms_applied,
        "warnings": result.warnings,
    }

    if budget_metadata is not None:
        output.update(budget_metadata)
    output_text = json.dumps(output, indent=2) + "\n"
    try:
        if output_file == "-":
            sys.stdout.write(output_text)
        else:
            _atomic_write_output(output_file, output_text.encode("utf-8"))
    except (OSError, UnicodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def expand_stdin(
    input_file: str = "-", output_file: str = "-", format: str = "auto",
    message_index: int | None = None, max_output_chars: int = 16 * 1024 * 1024,
    max_rows: int = 100_000, max_segments: int = 100_000, max_records: int = 100_000,
    block_index: int | None = None,
) -> None:
    """Expand one reversible payload, preserving diff line endings exactly."""
    from ..compressors.csv_compressor import expand_table
    from ..compressors.git_diff_compressor import expand_diff
    from ..compressors.smart_crusher import expand_records

    try:
        if block_index is not None and message_index is None:
            raise ValueError("block index requires a message index")
        if not isinstance(format, str) or format not in {"auto", "diff", "table", "records"}:
            raise ValueError("format must be auto, diff, table, or records")
        for name, value in (("max_output_chars", max_output_chars), ("max_rows", max_rows),
                            ("max_segments", max_segments), ("max_records", max_records)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name, selector in (("message_index", message_index), ("block_index", block_index)):
            if selector is not None and (not isinstance(selector, int) or isinstance(selector, bool) or selector < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        if input_file == "-":
            input_buffer = getattr(sys.stdin, "buffer", None)
            content = input_buffer.read().decode("utf-8") if input_buffer is not None else sys.stdin.read()
        else:
            content = Path(input_file).read_bytes().decode("utf-8")
        if message_index is not None:
            document = _load_conversation_json(content)
            messages = document.get("messages") if isinstance(document, dict) else document
            if not isinstance(messages, list) or not 0 <= message_index < len(messages):
                raise ValueError("message index must select an existing message")
            message = messages[message_index]
            if not isinstance(message, dict):
                raise ValueError("selected message must be an object")
            if block_index is None:
                field = "output" if message.get("type") == "function_call_output" else "content"
                if not isinstance(message.get(field), str):
                    raise ValueError("selected message must have string content/output; select a text block with --block-index")
                content = message[field]
            else:
                blocks = message.get("content")
                if not isinstance(blocks, list) or not 0 <= block_index < len(blocks):
                    raise ValueError("block index must select an existing content block")
                block = blocks[block_index]
                if (not isinstance(block, dict) or not isinstance(block.get("type"), str)
                        or block["type"] not in {"text", "input_text", "output_text"}
                        or not isinstance(block.get("text"), str)):
                    raise ValueError("selected block must be a text block with string text")
                content = block["text"]
        try:
            document = json.loads(content)
        except ValueError:
            document = None
        is_diff = isinstance(document, dict) and "_legroom_diff" in document
        is_table = isinstance(document, dict) and "_legroom_table" in document
        if is_diff and is_table:
            raise ValueError("payload contains conflicting codec tags")
        is_records = isinstance(document, list) and any(
            isinstance(item, dict) and "_legroom_records" in item for item in document
        )
        detected = "diff" if is_diff else "table" if is_table else "records" if is_records else None
        if detected is not None and format not in {"auto", detected}:
            raise ValueError("payload does not match the requested format")
        if is_diff:
            content = expand_diff(content, max_output_chars=max_output_chars, max_segments=max_segments)
        elif is_table:
            content = expand_table(content, max_output_chars=max_output_chars, max_rows=max_rows)
        elif is_records:
            content = expand_records(content, max_output_chars=max_output_chars, max_records=max_records)
        if len(content) > max_output_chars:
            raise ValueError("output exceeds max_output_chars")
        encoded = content.encode("utf-8")
        if output_file == "-":
            output_buffer = getattr(sys.stdout, "buffer", None)
            if output_buffer is not None:
                output_buffer.write(encoded)
            else:
                sys.stdout.write(content)
        else:
            _atomic_write_output(output_file, encoded)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def run_proxy(
    host: str = "127.0.0.1",
    port: int = 8888,
    target: str = "https://api.openai.com/v1/chat/completions",
    api_key: str | None = None,
    compress_context: bool = True,
    mode: str = "token",
    provider_cache_mode: CacheMode = "off",
    provider_cache_key: str | None = None,
    provider_cache_ttl: str | None = None,
    backend: Backend = "openai",
    shadow_mode: bool = False,
    uncached_input_price: float = 0.0,
    cache_write_price: float = 0.0,
    cache_read_price: float = 0.0,
    target_budget: int | None = None,
    budget_max_iterations: int = 3,
    budget_policy: str = "forward",
    max_compression_concurrency: int = 8,
    compression_timeout: float = 60.0,
    savings_db: Path | None = None,
) -> None:
    """Start the FastAPI proxy server with dashboard."""
    import uvicorn

    from ..proxy.proxy_server import LegroomProxy

    proxy = LegroomProxy(
        target_url=target,
        api_key=api_key,
        compress_context=compress_context,
        mode=mode,
        provider_cache_mode=provider_cache_mode,
        provider_cache_key=provider_cache_key,
        provider_cache_ttl=provider_cache_ttl,
        backend=backend,
        shadow_mode=shadow_mode,
        target_budget=target_budget,
        budget_max_iterations=budget_max_iterations,
        budget_policy=budget_policy,
        max_compression_concurrency=max_compression_concurrency,
        compression_timeout=compression_timeout,
        savings_db=savings_db,
        cache_pricing=CachePricing(
            uncached_input=uncached_input_price,
            cache_write=cache_write_price,
            cache_read=cache_read_price,
        ),
    )

    key_display = "(set via --api-key or OPENAI_API_KEY)" if proxy.api_key else "(not set — requests will fail)"
    print(f"Starting Legroom proxy on http://{host}:{port}")
    print(f"Dashboard: http://{host}:{port}/")
    print(f"Forwarding to: {target}")
    print(f"API key: {key_display}")
    print("Press Ctrl+C to stop")

    uvicorn.run(
        proxy.app,
        host=host,
        port=port,
        log_level="info",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Legroom — Context compression proxy",
        prog="legroom",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    mcp_parser = subparsers.add_parser("mcp", help="Serve local compression tools over MCP stdio")
    mcp_parser.add_argument("action", choices=["serve"], nargs="?", default="serve")

    wrap_parser = subparsers.add_parser("wrap", help="Launch one agent with a temporary loopback proxy")
    wrap_parser.add_argument("--target", help="Upstream HTTP(S) base URL")
    wrap_parser.add_argument("--savings-db", type=Path, default=default_database())
    wrap_parser.add_argument("--no-savings", action="store_true")
    wrap_parser.add_argument("--uncached-input-price", type=float, default=0.0, help="USD per million tokens")
    wrap_parser.add_argument("agent", choices=["claude", "codex"])
    wrap_parser.add_argument("args", nargs=argparse.REMAINDER)

    savings_parser = subparsers.add_parser("savings", help="Show persisted daily compression estimates")
    savings_parser.add_argument("--savings-db", type=Path, default=default_database())
    savings_parser.add_argument("--json", action="store_true")

    audit_parser = subparsers.add_parser("audit-cache", help="Locate potential prompt cache breaks")
    audit_parser.add_argument("input", nargs="?", default="-", help="Message array (default: stdin)")
    audit_parser.add_argument("--previous", help="Earlier message array file for prefix comparison")

    # Compress command
    compress_parser = subparsers.add_parser("compress", help="Compress messages from stdin")
    compress_parser.set_defaults(handler=compress_stdin)
    compress_parser.add_argument("input_file", metavar="input", nargs="?", default="-", help="Input file (default: stdin)")
    compress_parser.add_argument("-o", "--output", dest="output_file", metavar="OUTPUT", default="-", help="Output file (default: stdout)")
    compress_parser.add_argument("--model", default="gpt-4o", help="Model for token counting")
    compress_parser.add_argument("--protect-recent", type=int, default=0, help="Number of recent messages to protect")
    compress_parser.add_argument("--no-optimize", action="store_true", help="Disable compression")
    compress_parser.add_argument("--no-ccr", action="store_true", help="Disable CCR injection")

    compress_parser.add_argument(
        "--target-budget", "--budget", type=int, default=None,
        help="Target conversation token estimate; over-budget results are explicitly reported",
    )
    compress_parser.add_argument(
        "--min-budget", type=int, default=1,
        help="Floor for an explicit budget (default: 1 token)",
    )
    compress_parser.add_argument(
        "--max-iterations", type=int, default=3,
        help="Maximum budget-aware compression attempts (default: 3)",
    )

    expand_parser = subparsers.add_parser("expand", help="Expand reversible diff/table/record payloads")
    expand_parser.set_defaults(handler=expand_stdin)
    expand_parser.add_argument("input_file", metavar="input", nargs="?", default="-", help="Payload or compression-result file (default: stdin)")
    expand_parser.add_argument("-o", "--output", dest="output_file", metavar="OUTPUT", default="-", help="Output file (default: stdout)")
    expand_parser.add_argument("--format", choices=("auto", "diff", "table", "records"), default="auto")
    expand_parser.add_argument("--message-index", type=int, default=None, help="Select string content from a message array or compression result")
    expand_parser.add_argument("--block-index", type=int, default=None, help="Select a native text block within --message-index")
    expand_parser.add_argument("--max-output-chars", type=int, default=16 * 1024 * 1024)
    expand_parser.add_argument("--max-rows", type=int, default=100_000)
    expand_parser.add_argument("--max-segments", type=int, default=100_000)
    expand_parser.add_argument("--max-records", type=int, default=100_000)

    # Proxy command
    proxy_parser = subparsers.add_parser("proxy", help="Start the FastAPI proxy server with dashboard")
    proxy_parser.set_defaults(handler=run_proxy)
    proxy_parser.add_argument("--savings-db", type=Path, help="Persist daily estimates to SQLite")
    proxy_parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    proxy_parser.add_argument("--port", type=int, default=8888, help="Port to bind (default: 8888)")
    proxy_parser.add_argument("--target", default=None, help="Target LLM API URL (default: http://127.0.0.1:8080/v1/chat/completions or env LEGROOM_TARGET_URL)")
    proxy_parser.add_argument("--api-key", default=None, help="API key for target service (or use OPENAI_API_KEY env var)")
    proxy_parser.add_argument("--no-compress", dest="compress_context", action="store_false", help="Disable context compression")
    proxy_parser.add_argument(
        "--mode", choices=("token", "cache"), default="token",
        help="Compression mode: token rewrites history; cache freezes prior items",
    )
    proxy_parser.add_argument(
        "--uncached-input-price", type=float, default=0.0, help="USD per million tokens"
    )
    proxy_parser.add_argument(
        "--cache-write-price", type=float, default=0.0, help="USD per million tokens"
    )
    proxy_parser.add_argument(
        "--cache-read-price", type=float, default=0.0, help="USD per million tokens"
    )
    proxy_parser.add_argument(
        "--backend",
        choices=("openai", "llama_cpp"),
        default="openai",
        help=(
            "Target inference backend. 'llama_cpp' targets a llama.cpp server: "
            "provider-cache controls switch to id_slot/cache_prompt, KV-cache "
            "prefix-pointer rewriting is disabled (it would break the byte-"
            "identical prefix match llama.cpp's real KV cache needs), and "
            "literal UUIDs and timestamps are preserved."
        ),
    )
    proxy_parser.add_argument(
        "--provider-cache", dest="provider_cache_mode",
        choices=("off", "implicit", "explicit"),
        default="off",
        help="Add provider prompt-cache controls without overriding caller fields",
    )
    proxy_parser.add_argument("--prompt-cache-key", dest="provider_cache_key", metavar="PROMPT_CACHE_KEY", default=None)
    proxy_parser.add_argument(
        "--prompt-cache-ttl", dest="provider_cache_ttl",
        choices=("24h",),
        default=None,
        help="OpenAI extended prompt-cache retention (openai backend only)",
    )
    proxy_parser.add_argument(
        "--shadow-mode",
        action="store_true",
        help="Measure compression and quality without mutating outbound context",
    )

    proxy_parser.add_argument(
        "--target-budget", "--budget", type=int, default=None,
        help="Target full-request token estimate, including frozen history and schemas",
    )
    proxy_parser.add_argument(
        "--max-iterations", dest="budget_max_iterations", metavar="MAX_ITERATIONS", type=int, default=3,
        help="Maximum budget compression attempts (default: 3)",
    )

    proxy_parser.add_argument(
        "--budget-policy", choices=("forward", "reject"), default="forward",
        help="Forward infeasible requests (default) or reject them locally with HTTP 413",
    )

    proxy_parser.add_argument(
        "--compression-concurrency", dest="max_compression_concurrency", metavar="COMPRESSION_CONCURRENCY", type=int, default=8,
        help="Maximum outstanding compression workers (default: 8)",
    )
    proxy_parser.add_argument(
        "--compression-timeout", type=float, default=60.0,
        help="Compression queue plus execution deadline in seconds (default: 60)",
    )

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "mcp":
        try:
            from .mcp_server import create_server
        except ImportError:
            parser.error("Install legroom[mcp] to run the MCP server")
        create_server().run(transport="stdio")
        return

    if args.command == "wrap":
        from .wrap import launch

        try:
            status = launch(args.agent, args.args, target=args.target,
                            savings_db=None if args.no_savings else args.savings_db,
                            price=args.uncached_input_price)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            parser.error(str(exc))
        sys.exit(status if status >= 0 else 128 - status)

    if args.command == "savings":
        try:
            report = SavingsLedger(args.savings_db).report()
        except (OSError, sqlite3.Error) as exc:
            parser.error(f"Cannot read savings database: {exc}")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for row in [*report["daily_utc"], report["totals"]]:
                cost = row["estimated_usd"]
                amount = "unpriced" if cost is None else f"${cost:.6f} estimated"
                print(f"{row.get('day', 'Total')}  {row['requests']} requests  "
                      f"{row['tokens_saved']:,} tokens saved  {amount} "
                      f"({row['priced_requests']} priced)")
        return

    if args.command == "audit-cache":
        try:
            current = _read_conversation(args.input)
            previous = _read_conversation(args.previous) if args.previous is not None else None
            audit = audit_cache(current, previous=previous)
        except (OSError, UnicodeError, ValueError, RecursionError):
            parser.error("audit-cache requires readable JSON arrays of message objects")
        print(json.dumps(asdict(audit), indent=2))
        return

    # argparse destinations match each handler's keyword arguments.
    options = vars(args)
    handler = options.pop("handler")
    options.pop("command")
    handler(**options)


if __name__ == "__main__":
    main()
