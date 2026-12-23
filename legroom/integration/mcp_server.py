"""Local stdio MCP tools. Retrieval state belongs to one server process."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from ..ccr.compression_store import CompressionStore
from ..runtime.compress import compress
from ..runtime.config import CompressConfig


def create_server() -> FastMCP:
    server = FastMCP("Legroom")
    store = CompressionStore()

    @server.tool()
    def legroom_compress(text: str, model: str = "gpt-4o") -> dict[str, Any]:
        """Compress a tool result. Save the retrieval_id to recover changed text this session."""
        result = compress(
            [{"role": "tool", "content": text}],
            model=model,
            config=CompressConfig(protect_recent=0, ccr_enabled=False),
        )
        output = result.messages[0]["content"]
        key = store.store(text, output) if output != text else None
        return {
            "text": output,
            "retrieval_id": key,
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
        }

    @server.tool()
    def legroom_retrieve(retrieval_id: str) -> str:
        """Return exact original text from this session's bounded retrieval cache."""
        original = store.retrieve(retrieval_id)
        if original is None:
            raise ValueError("Unknown or evicted retrieval ID")
        return original

    @server.tool()
    def legroom_stats() -> dict[str, Any]:
        """Report retrieval cache entries, byte counts, capacity and evictions."""
        return store.get_stats()

    return server
