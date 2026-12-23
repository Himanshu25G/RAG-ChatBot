"""Unified loader registry for multi-format files, web URLs, and raw text."""

from pathlib import Path
from typing import Callable

from langchain_core.documents import Document

from backend.rag.loaders.markup import MARKUP_EXTENSIONS, load_markup_bytes
from backend.rag.loaders.office import (
    OFFICE_EXTENSIONS,
    load_docx_bytes,
    load_xlsx_bytes,
)
from backend.rag.loaders.pdf import load_pdf_bytes
from backend.rag.loaders.structured import STRUCTURED_EXTENSIONS, load_structured_bytes
from backend.rag.loaders.tabular import TABULAR_EXTENSIONS, load_tabular_bytes
from backend.rag.loaders.text import (
    TEXT_EXTENSIONS,
    load_documents_from_text,
    load_text_bytes,
)
from backend.rag.loaders.web import load_documents_from_url

SUPPORTED_EXTENSIONS = (
    {"pdf"}
    | TEXT_EXTENSIONS
    | TABULAR_EXTENSIONS
    | STRUCTURED_EXTENSIONS
    | MARKUP_EXTENSIONS
    | OFFICE_EXTENSIONS
)

_EXTENSION_LOADERS: dict[str, Callable[[bytes, str], list[Document]]] = {
    "pdf": load_pdf_bytes,
    "docx": load_docx_bytes,
    "xlsx": load_xlsx_bytes,
    **{ext: load_text_bytes for ext in TEXT_EXTENSIONS},
    **{ext: load_tabular_bytes for ext in TABULAR_EXTENSIONS},
    **{ext: load_structured_bytes for ext in STRUCTURED_EXTENSIONS},
    **{ext: load_markup_bytes for ext in MARKUP_EXTENSIONS},
}


def load_documents_from_bytes(file_bytes: bytes, filename: str) -> list[Document]:
    """Parse uploaded file bytes into LangChain Document objects by file extension."""
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    ext = Path(filename).suffix.lower().lstrip(".")
    loader_fn = _EXTENSION_LOADERS.get(ext)
    if loader_fn is None:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '.{ext or 'unknown'}'. Supported types: {supported}"
        )

    docs = loader_fn(file_bytes, filename)
    if not docs:
        raise ValueError(f"Could not extract any content from '{filename}'.")
    return docs


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "load_documents_from_bytes",
    "load_documents_from_url",
    "load_documents_from_text",
]
