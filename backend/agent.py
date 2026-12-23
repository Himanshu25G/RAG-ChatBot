"""LangGraph agent graph definition and compiled chatbot."""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from backend.config import LLM_MODEL, LLM_TEMPERATURE, OLLAMA_CLOUD_URL
from backend.db import checkpointer
from backend.rag.pdf_store import thread_document_metadata, thread_has_document
from backend.tools import ALL_TOOLS

llm = ChatOllama(
    model=LLM_MODEL,
    base_url=OLLAMA_CLOUD_URL,
    temperature=LLM_TEMPERATURE,
)
llm_with_tools = llm.bind_tools(ALL_TOOLS)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _build_system_prompt(thread_id: str | None) -> str:
    has_doc = bool(thread_id and thread_has_document(thread_id))
    if has_doc:
        meta = thread_document_metadata(thread_id)
        files = meta.get("filename", "indexed sources")
        doc_status = (
            f"Data sources currently indexed for this chat: {files}. "
            "Whenever the user asks anything about their uploaded files, spreadsheets, URLs, or pasted notes, "
            "ALWAYS call `rag_tool` with a focused search query and cite source names (and page/sheet/row info when available)."
        )
    else:
        doc_status = (
            "No files, URLs, or notes are currently indexed for this chat. "
            "If the user asks about a personal document or uploaded data, ask them to add it in the sidebar."
        )

    return (
        "You are a helpful, accurate AI assistant.\n"
        f"{doc_status}\n\n"
        "Tool guidelines:\n"
        "- Never answer questions about uploaded files, URLs, or notes from memory; ground answers in `rag_tool` results.\n"
        "- Use `calculator` for arithmetic.\n"
        "- Use `get_current_weather` for current weather.\n"
        "- Use `duckduckgo_search` for recent web information.\n"
        "- Use `get_stock_price` for stock quotes.\n"
        "- Use `get_current_date_time` for the current date or time.\n"
        "- Use GitHub MCP tools (if available) for GitHub queries."
    )


def chat_node(state: ChatState, config=None):
    """LLM node that responds directly or requests tool calls."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    system_message = SystemMessage(content=_build_system_prompt(thread_id))
    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


tool_node = ToolNode(ALL_TOOLS)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)
