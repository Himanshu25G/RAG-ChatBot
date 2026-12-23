"""Main Streamlit chat application entrypoint."""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import streamlit as st

from backend.rag_chat import chatbot, thread_document_metadata, upsert_thread
from frontend.sidebar import render_sidebar
from frontend.state import (
    _extract_text,
    init_session_state,
    remove_thread,
    switch_thread,
)

st.set_page_config(page_title="RAG-ChatBot", page_icon="💬")

init_session_state()
thread_key = str(st.session_state["thread_id"])

selected_thread, deleted_thread = render_sidebar(thread_key)

if deleted_thread:
    remove_thread(deleted_thread)
    st.rerun()

if selected_thread:
    switch_thread(selected_thread)
    st.rerun()

# ============================ Main Chat ===========================
st.title("RAG-ChatBot")

doc_meta = thread_document_metadata(thread_key)
if doc_meta:
    st.caption(f"Sources: {doc_meta.get('filename')}")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask anything…")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    upsert_thread(thread_key, title=user_input)

    with st.chat_message("user"):
        st.markdown(user_input)

    config = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, AIMessage):
                    tool_calls = getattr(message_chunk, "tool_calls", None) or []
                    tool_chunks = getattr(message_chunk, "tool_call_chunks", None) or []
                    active_names = [
                        tc.get("name")
                        for tc in (*tool_calls, *tool_chunks)
                        if isinstance(tc, dict) and tc.get("name")
                    ]
                    if active_names:
                        label = f"Using {active_names[0]}…"
                        if status_holder["box"] is None:
                            status_holder["box"] = st.status(label, expanded=False)
                        else:
                            status_holder["box"].update(label=label, state="running")

                    text_chunk = _extract_text(message_chunk.content)
                    if text_chunk:
                        yield text_chunk

                elif isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    label = f"Used {tool_name}"
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(label, expanded=False)
                    else:
                        status_holder["box"].update(label=label, state="running")

        try:
            ai_message = st.write_stream(ai_only_stream())
            if status_holder["box"] is not None:
                status_holder["box"].update(label="Done", state="complete", expanded=False)
            if ai_message:
                st.session_state["message_history"].append(
                    {"role": "assistant", "content": ai_message}
                )
        except Exception as exc:
            if status_holder["box"] is not None:
                status_holder["box"].update(label="Error", state="error")
            st.error(f"Error: {exc}")
