"""Session state and conversation history helpers for Streamlit."""

import uuid

from langchain_core.messages import AIMessage, HumanMessage
import streamlit as st

from backend.rag_chat import (
    chatbot,
    delete_thread,
    delete_thread_documents,
    list_threads,
    thread_document_metadata,
    upsert_thread,
)


def generate_thread_id() -> str:
    """Create a unique string thread ID."""
    return str(uuid.uuid4())


def _extract_text(content) -> str:
    """Normalize string or block-list message content to displayable text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content) if content else ""


def add_thread(thread_id: str, title: str = "New Chat") -> None:
    """Ensure a thread exists in session state and SQLite metadata."""
    tid = str(thread_id)
    upsert_thread(tid, title=title if title != "New Chat" else None)
    if tid not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(tid)


def refresh_threads() -> list[dict]:
    """Fetch ordered thread metadata from SQLite and sync session thread IDs."""
    threads = list_threads()
    st.session_state["chat_threads"] = [item["thread_id"] for item in threads]
    return threads


def reset_chat() -> None:
    """Start a fresh conversation thread."""
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id: str) -> list[dict]:
    """Load persisted user and assistant chat messages for a thread."""
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    messages = state.values.get("messages", [])

    history: list[dict] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            text = _extract_text(msg.content)
            if text:
                history.append({"role": "user", "content": text})
        elif isinstance(msg, AIMessage):
            text = _extract_text(msg.content)
            if text:
                history.append({"role": "assistant", "content": text})
    return history


def switch_thread(thread_id: str) -> None:
    """Switch active session to the selected thread and load its history."""
    tid = str(thread_id)
    st.session_state["thread_id"] = tid
    st.session_state["message_history"] = load_conversation(tid)
    meta = thread_document_metadata(tid)
    docs_map = st.session_state["ingested_docs"].setdefault(tid, {})
    for fname in meta.get("files", []):
        docs_map.setdefault(fname, meta)


def remove_thread(thread_id: str) -> None:
    """Delete a thread's checkpoints, metadata, and persisted PDF vector store."""
    tid = str(thread_id)
    delete_thread(tid)
    delete_thread_documents(tid)
    st.session_state["ingested_docs"].pop(tid, None)
    st.session_state["chat_threads"] = [
        item for item in st.session_state["chat_threads"] if item != tid
    ]
    if st.session_state.get("thread_id") == tid:
        if st.session_state["chat_threads"]:
            switch_thread(st.session_state["chat_threads"][0])
        else:
            reset_chat()


def init_session_state() -> None:
    """Initialize required Streamlit session_state keys once per session."""
    if "message_history" not in st.session_state:
        st.session_state["message_history"] = []

    if "chat_threads" not in st.session_state:
        threads = list_threads()
        st.session_state["chat_threads"] = [t["thread_id"] for t in threads]

    if "thread_id" not in st.session_state:
        tid = generate_thread_id()
        st.session_state["thread_id"] = tid
        add_thread(tid)
    else:
        st.session_state["thread_id"] = str(st.session_state["thread_id"])
        add_thread(st.session_state["thread_id"])

    if "ingested_docs" not in st.session_state:
        st.session_state["ingested_docs"] = {}
