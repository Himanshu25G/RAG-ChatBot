"""Plain text, markdown, code, and pasted-note loaders."""

from charset_normalizer import from_bytes
from langchain_core.documents import Document

TEXT_EXTENSIONS = {
    "txt",
    "md",
    "markdown",
    "py",
    "js",
    "ts",
    "sql",
    "log",
}


def decode_bytes(data: bytes) -> str:
    """Decode arbitrary bytes to text using UTF-8 first, then charset detection."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        best = from_bytes(data).best()
        if best is not None:
            return str(best)
        return data.decode("utf-8", errors="replace")


def load_text_bytes(file_bytes: bytes, filename: str) -> list[Document]:
    """Load plain text, markdown, or source code bytes into a Document."""
    text = decode_bytes(file_bytes)
    return [Document(page_content=text, metadata={"source_filename": filename})]


def load_documents_from_text(
    text: str,
    title: str = "Pasted Notes",
) -> tuple[str, list[Document]]:
    """Wrap raw pasted text into a Document ready for chunking and indexing."""
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Pasted text cannot be empty.")
    clean_title = title.strip() or "Pasted Notes"
    return clean_title, [
        Document(page_content=clean_text, metadata={"source_filename": clean_title})
    ]
