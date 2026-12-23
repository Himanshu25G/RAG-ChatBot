"""Sidebar UI component for thread management and data input."""

from typing import Optional, Tuple

import streamlit as st

from backend.rag_chat import (
    SUPPORTED_EXTENSIONS,
    ingest_file,
    ingest_text,
    ingest_url,
    list_threads,
    thread_document_metadata,
)
from frontend.state import reset_chat


def render_sidebar(thread_key: str) -> Tuple[Optional[str], Optional[str]]:
    """Render a simple sidebar and return `(selected_thread_id, deleted_thread_id)`."""
    thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
    persisted_meta = thread_document_metadata(thread_key)

    st.sidebar.title("RAG-ChatBot")

    if st.sidebar.button("New Chat", use_container_width=True):
        reset_chat()
        st.rerun()

    if persisted_meta:
        st.sidebar.success(f"Indexed: {persisted_meta.get('filename')}")

    tab_files, tab_url, tab_notes = st.sidebar.tabs(["Files", "URL", "Notes"])

    with tab_files:
        uploaded_files = st.file_uploader(
            "Upload files",
            type=sorted(SUPPORTED_EXTENSIONS),
            accept_multiple_files=True,
            key=f"file-uploader-{thread_key}",
        )
        if uploaded_files:
            known_files = set(thread_docs.keys()) | set(persisted_meta.get("files", []))
            pending_files = [f for f in uploaded_files if f.name not in known_files]
            if pending_files:
                with st.spinner("Indexing…"):
                    indexed_any = False
                    for uploaded in pending_files:
                        try:
                            summary = ingest_file(
                                uploaded.getvalue(),
                                thread_id=thread_key,
                                filename=uploaded.name,
                            )
                            thread_docs[uploaded.name] = summary
                            indexed_any = True
                        except Exception as exc:
                            st.error(f"{uploaded.name}: {exc}")
                    if indexed_any:
                        st.rerun()

    with tab_url:
        url_input = st.text_input(
            "Web URL",
            placeholder="https://example.com",
            key=f"url-input-{thread_key}",
        )
        if st.button("Add URL", key=f"index-url-{thread_key}", use_container_width=True):
            if not url_input.strip():
                st.warning("Enter a URL first.")
            else:
                with st.spinner("Indexing URL…"):
                    try:
                        summary = ingest_url(url_input, thread_id=thread_key)
                        thread_docs[summary["filename"]] = summary
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Error: {exc}")

    with tab_notes:
        note_title = st.text_input(
            "Title",
            value="Notes",
            key=f"note-title-{thread_key}",
        )
        note_text = st.text_area(
            "Text",
            height=100,
            key=f"note-text-{thread_key}",
        )
        if st.button("Add Notes", key=f"index-text-{thread_key}", use_container_width=True):
            try:
                summary = ingest_text(note_text, thread_id=thread_key, title=note_title)
                thread_docs[summary["filename"]] = summary
                st.rerun()
            except Exception as exc:
                st.error(f"Error: {exc}")

    st.sidebar.subheader("Chats")
    threads = list_threads()
    selected_thread: Optional[str] = None
    deleted_thread: Optional[str] = None

    if not threads:
        st.sidebar.caption("No chats yet.")
    else:
        for item in threads:
            tid = item["thread_id"]
            title = item.get("title") or f"Chat {tid[:8]}"
            is_active = tid == thread_key
            col_open, col_del = st.sidebar.columns([5, 1])
            with col_open:
                if st.button(
                    title,
                    key=f"side-thread-{tid}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    selected_thread = tid
            with col_del:
                if st.button(
                    "✕",
                    key=f"delete-thread-{tid}",
                    help="Delete chat",
                    use_container_width=True,
                ):
                    deleted_thread = tid

    return selected_thread, deleted_thread
