"""FAISS retriever creation and per-thread caching."""

from typing import Any, Dict, Optional

from langchain_community.vectorstores import FAISS

from backend.config import RETRIEVER_FETCH_K, RETRIEVER_K
from backend.rag.vector_store import delete_thread_store, get_store

_THREAD_RETRIEVERS: Dict[str, Any] = {}


def build_retriever(vector_store: FAISS):
    """Build an MMR retriever over the given FAISS store."""
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": RETRIEVER_K,
            "fetch_k": RETRIEVER_FETCH_K,
        },
    )


def register_retriever(thread_id: str, vector_store: FAISS):
    """Rebuild and cache the retriever for a thread."""
    tid = str(thread_id)
    retriever = build_retriever(vector_store)
    _THREAD_RETRIEVERS[tid] = retriever
    return retriever


def get_retriever(thread_id: Optional[str]):
    """Fetch the FAISS retriever for a thread from cache or disk."""
    if not thread_id:
        return None
    tid = str(thread_id)
    if tid in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[tid]
    store = get_store(tid)
    if store is not None:
        return register_retriever(tid, store)
    return None


def delete_thread_documents(thread_id: str) -> None:
    """Remove cached retriever and persisted vector store for a thread."""
    tid = str(thread_id)
    _THREAD_RETRIEVERS.pop(tid, None)
    delete_thread_store(tid)
