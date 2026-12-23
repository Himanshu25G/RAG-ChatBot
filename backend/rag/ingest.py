"""Document chunking and ingestion workflows for files, URLs, and pasted text."""

from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE
from backend.rag.loaders import (
    load_documents_from_bytes,
    load_documents_from_text,
    load_documents_from_url,
)
from backend.rag.retriever import register_retriever
from backend.rag.vector_store import save_or_merge_chunks


def split_documents(docs: list[Document]) -> list[Document]:
    """Split Documents into overlapping non-empty text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return [chunk for chunk in splitter.split_documents(docs) if chunk.page_content.strip()]


def index_documents(docs: list[Document], thread_id: str, source_name: str) -> dict:
    """Chunk, embed, persist, and register Documents for a thread."""
    chunks = split_documents(docs)
    if not chunks:
        raise ValueError(
            f"No readable text found in '{source_name}' (it may be empty or image-only)."
        )

    vector_store, summary = save_or_merge_chunks(
        chunks=chunks,
        thread_id=thread_id,
        source_name=source_name,
        doc_count=len(docs),
    )
    register_retriever(thread_id, vector_store)
    return summary


def ingest_file(file_bytes: bytes, thread_id: str, filename: str) -> dict:
    """Ingest any supported file (PDF, DOCX, XLSX, CSV, TXT, MD, JSON, HTML, etc.)."""
    docs = load_documents_from_bytes(file_bytes, filename)
    return index_documents(docs, thread_id=thread_id, source_name=filename)


def ingest_pdf(
    file_bytes: bytes,
    thread_id: str,
    filename: Optional[str] = None,
) -> dict:
    """Backward-compatible helper to ingest a PDF file for the given thread."""
    return ingest_file(file_bytes, thread_id=thread_id, filename=filename or "uploaded.pdf")


def ingest_url(url: str, thread_id: str) -> dict:
    """Fetch and index a web page, JSON endpoint, text, or PDF URL into the thread."""
    source_name, docs = load_documents_from_url(url)
    return index_documents(docs, thread_id=thread_id, source_name=source_name)


def ingest_text(text: str, thread_id: str, title: Optional[str] = None) -> dict:
    """Index raw pasted text or notes into the thread."""
    source_name, docs = load_documents_from_text(text, title=title or "Pasted Notes")
    return index_documents(docs, thread_id=thread_id, source_name=source_name)
