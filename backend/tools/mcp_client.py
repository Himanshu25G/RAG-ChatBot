"""Safe async-to-sync loader for GitHub MCP tools."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging

from langchain_mcp_adapters.client import MultiServerMCPClient

from backend.config import GITHUB_MCP_URL, GITHUB_PAT

logger = logging.getLogger(__name__)


def run_async_safely(coro):
    """Execute an async coroutine synchronously, even inside an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def make_sync_compatible(tool_obj):
    """Attach a sync wrapper to async-only tools so sync ToolNode execution succeeds."""
    coroutine = getattr(tool_obj, "coroutine", None)
    if getattr(tool_obj, "func", None) is None and coroutine is not None:
        def _sync_wrapper(*args, **kwargs):
            return run_async_safely(coroutine(*args, **kwargs))

        return tool_obj.model_copy(update={"func": _sync_wrapper})
    return tool_obj


def load_mcp_tools() -> list:
    """Load GitHub MCP tools when GITHUB_PAT is configured, degrading gracefully on failure."""
    if not GITHUB_PAT:
        return []

    client = MultiServerMCPClient(
        {
            "github": {
                "transport": "http",
                "url": GITHUB_MCP_URL,
                "headers": {"Authorization": f"Bearer {GITHUB_PAT}"},
            },
        }
    )
    try:
        loaded = run_async_safely(client.get_tools())
        return [make_sync_compatible(t) for t in loaded]
    except Exception as exc:
        logger.warning("Failed to load GitHub MCP tools: %s", exc)
        return []
