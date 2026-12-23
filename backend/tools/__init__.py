"""Tool registry combining local utility tools and optional MCP tools."""

from backend.tools.local_tools import (
    calculator,
    get_current_date_time,
    get_current_weather,
    get_stock_price,
    rag_tool,
    search_tool,
)
from backend.tools.mcp_client import load_mcp_tools

mcp_tools = load_mcp_tools()

ALL_TOOLS = [
    search_tool,
    get_stock_price,
    calculator,
    rag_tool,
    get_current_weather,
    get_current_date_time,
    *mcp_tools,
]

__all__ = [
    "ALL_TOOLS",
    "mcp_tools",
    "search_tool",
    "get_stock_price",
    "calculator",
    "rag_tool",
    "get_current_weather",
    "get_current_date_time",
]
