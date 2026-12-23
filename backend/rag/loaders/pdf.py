"""PDF document loader."""

import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf_bytes(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract per-page Documents from PDF bytes via PyPDFLoader."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_filename"] = filename
        return docs
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass
