"""Backward-compatible facade re-exporting RAG storage, retrieval, and ingestion helpers."""

from backend.rag.embedding_model import embeddings
from backend.rag.ingest import ingest_file, ingest_pdf, ingest_text, ingest_url
from backend.rag.loaders import SUPPORTED_EXTENSIONS
from backend.rag.retriever import delete_thread_documents, get_retriever
from backend.rag.vector_store import thread_document_metadata, thread_has_document

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "embeddings",
    "ingest_file",
    "ingest_pdf",
    "ingest_url",
    "ingest_text",
    "get_retriever",
    "thread_has_document",
    "thread_document_metadata",
    "delete_thread_documents",
]
