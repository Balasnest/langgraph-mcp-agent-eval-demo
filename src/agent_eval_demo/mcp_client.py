"""Thin MCP client wrapper used by the LangGraph agent.

Spawns the authored server (``agent_eval_demo.server``) as a subprocess and
speaks MCP to it over stdio, exactly as an external MCP host would.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def connect() -> AsyncIterator[ClientSession]:
    """Yield an initialised MCP client session connected to our server."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agent_eval_demo.server"],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


def parse_tool_result(result: Any) -> dict:
    """Extract the JSON payload from an MCP tool result."""
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if isinstance(structured, dict):
        # SDK may wrap non-object returns; our tools return dicts directly.
        return structured.get("result", structured) if set(structured) == {"result"} else structured
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    raise ValueError(f"Could not parse MCP tool result: {result!r}")
