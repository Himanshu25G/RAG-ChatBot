"""HTTP/HTTPS web URL loader."""

from urllib.parse import urlparse

from langchain_core.documents import Document
import requests

from backend.rag.loaders.markup import load_markup_bytes
from backend.rag.loaders.pdf import load_pdf_bytes
from backend.rag.loaders.structured import load_structured_bytes


def load_documents_from_url(url: str) -> tuple[str, list[Document]]:
    """Fetch a web URL (HTML, text, JSON, or PDF) and convert it to Documents."""
    clean_url = url.strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Please enter a valid http:// or https:// URL.")

    response = requests.get(
        clean_url,
        timeout=15,
        headers={"User-Agent": "RAG-ChatBot/1.0"},
    )
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if "application/pdf" in content_type or parsed.path.lower().endswith(".pdf"):
        return clean_url, load_pdf_bytes(response.content, clean_url)

    if "application/json" in content_type:
        return clean_url, load_structured_bytes(response.content, f"{parsed.netloc}.json")

    if "text/html" in content_type or "<html" in response.text[:500].lower():
        docs = load_markup_bytes(response.content, f"{parsed.netloc}.html")
        for doc in docs:
            doc.metadata["source_filename"] = clean_url
        return clean_url, docs

    return clean_url, [
        Document(page_content=response.text, metadata={"source_filename": clean_url})
    ]
