"""Backward-compatible facade re-exporting backend chatbot, RAG, and DB helpers."""

from backend.agent import ChatState, chatbot, chat_node, llm, llm_with_tools, tool_node
from backend.db import (
    checkpointer,
    conn,
    delete_thread,
    list_threads,
    retrieve_all_threads,
    upsert_thread,
)
from backend.rag.pdf_store import (
    SUPPORTED_EXTENSIONS,
    delete_thread_documents,
    embeddings,
    get_retriever,
    ingest_file,
    ingest_pdf,
    ingest_text,
    ingest_url,
    thread_document_metadata,
    thread_has_document,
)
from backend.tools import ALL_TOOLS as tools
from backend.tools import mcp_tools
from backend.tools.mcp_client import (
    make_sync_compatible as _make_sync_compatible,
    run_async_safely as _run_async_safely,
)

__all__ = [
    "ChatState",
    "chatbot",
    "chat_node",
    "checkpointer",
    "conn",
    "delete_thread",
    "delete_thread_documents",
    "SUPPORTED_EXTENSIONS",
    "embeddings",
    "get_retriever",
    "ingest_file",
    "ingest_pdf",
    "ingest_text",
    "ingest_url",
    "list_threads",
    "llm",
    "llm_with_tools",
    "mcp_tools",
    "retrieve_all_threads",
    "thread_document_metadata",
    "thread_has_document",
    "tool_node",
    "tools",
    "upsert_thread",
    "_make_sync_compatible",
    "_run_async_safely",
]
