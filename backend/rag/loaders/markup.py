"""HTML and XML markup loaders."""

from pathlib import Path

from langchain_core.documents import Document
from lxml import etree, html as lxml_html

from backend.rag.loaders.text import decode_bytes

MARKUP_EXTENSIONS = {"html", "htm", "xml"}


def load_markup_bytes(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract clean visible text from HTML or XML bytes."""
    ext = Path(filename).suffix.lower().lstrip(".")
    raw = decode_bytes(file_bytes)

    if ext in {"html", "htm"}:
        doc = lxml_html.fromstring(raw)
        for bad in doc.xpath("//script|//style|//noscript"):
            parent = bad.getparent()
            if parent is not None:
                parent.remove(bad)
        title = "".join(doc.xpath("//title/text()")).strip()
        lines = [line.strip() for line in doc.text_content().splitlines() if line.strip()]
        content = "\n".join(lines)
        if title:
            content = f"Title: {title}\n\n{content}"
        return [
            Document(
                page_content=content,
                metadata={"source_filename": filename, "title": title or filename},
            )
        ]

    root = etree.fromstring(raw.encode("utf-8"))
    lines = [text.strip() for text in root.itertext() if text.strip()]
    return [
        Document(
            page_content="\n".join(lines),
            metadata={"source_filename": filename},
        )
    ]
