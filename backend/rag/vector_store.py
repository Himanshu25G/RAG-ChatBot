"""Persistent per-thread FAISS vector store and metadata storage."""

import json
from pathlib import Path
import re
import shutil
from typing import Dict, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from backend.config import VECTOR_STORE_DIR
import backend.rag.embedding_model as embeddings_module

_THREAD_STORES: Dict[str, FAISS] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _safe_thread_dirname(thread_id: str) -> str:
    """Sanitize thread_id into a safe single directory segment."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(thread_id))
    return cleaned or "default"


def thread_dir(thread_id: str) -> Path:
    """Return the filesystem directory holding a thread's FAISS index."""
    return VECTOR_STORE_DIR / _safe_thread_dirname(thread_id)


def load_store_from_disk(thread_id: str) -> Optional[FAISS]:
    """Load persisted FAISS index and metadata for a thread if present on disk."""
    tid = str(thread_id)
    folder = thread_dir(tid)
    index_file = folder / "index.faiss"
    meta_file = folder / "meta.json"

    if not index_file.exists():
        return None

    vector_store = FAISS.load_local(
        str(folder),
        embeddings_module.embeddings,
        allow_dangerous_deserialization=True,
    )
    _THREAD_STORES[tid] = vector_store

    if meta_file.exists():
        try:
            _THREAD_METADATA[tid] = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    return vector_store


def get_store(thread_id: str) -> Optional[FAISS]:
    """Return an active or disk-persisted FAISS store for a thread."""
    tid = str(thread_id)
    return _THREAD_STORES.get(tid) or load_store_from_disk(tid)


def save_or_merge_chunks(
    chunks: list[Document],
    thread_id: str,
    source_name: str,
    doc_count: int,
) -> tuple[FAISS, dict]:
    """Embed chunks, merge into any existing thread FAISS store, and persist to disk."""
    tid = str(thread_id)
    new_store = FAISS.from_documents(chunks, embeddings_module.embeddings)
    existing_store = get_store(tid)

    if existing_store is not None:
        existing_store.merge_from(new_store)
        vector_store = existing_store
    else:
        vector_store = new_store

    folder = thread_dir(tid)
    folder.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(folder))

    prev_meta = _THREAD_METADATA.get(tid, {})
    files = list(prev_meta.get("files", []))
    if source_name not in files:
        files.append(source_name)

    metadata = {
        "filename": ", ".join(files),
        "files": files,
        "documents": prev_meta.get("documents", 0) + doc_count,
        "chunks": prev_meta.get("chunks", 0) + len(chunks),
    }
    (folder / "meta.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    _THREAD_STORES[tid] = vector_store
    _THREAD_METADATA[tid] = metadata

    summary = {
        "filename": source_name,
        "documents": doc_count,
        "chunks": len(chunks),
        "total_files": len(files),
    }
    return vector_store, summary


def thread_has_document(thread_id: str) -> bool:
    """Return True if the thread has indexed documents in memory or on disk."""
    if not thread_id:
        return False
    tid = str(thread_id)
    return tid in _THREAD_STORES or (thread_dir(tid) / "index.faiss").exists()


def thread_document_metadata(thread_id: str) -> dict:
    """Return indexed document metadata for a thread, loading from disk if needed."""
    if not thread_id:
        return {}
    tid = str(thread_id)
    if tid not in _THREAD_METADATA:
        meta_file = thread_dir(tid) / "meta.json"
        if meta_file.exists():
            try:
                _THREAD_METADATA[tid] = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
    return _THREAD_METADATA.get(tid, {})


def delete_thread_store(thread_id: str) -> None:
    """Remove in-memory and on-disk FAISS stores and metadata for a thread."""
    tid = str(thread_id)
    _THREAD_STORES.pop(tid, None)
    _THREAD_METADATA.pop(tid, None)
    folder = thread_dir(tid)
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
