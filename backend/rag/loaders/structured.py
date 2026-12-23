"""Structured JSON, JSONL, and YAML loaders."""

import json
from pathlib import Path

from langchain_core.documents import Document
import yaml

from backend.rag.loaders.text import decode_bytes

STRUCTURED_EXTENSIONS = {"json", "jsonl", "yaml", "yml"}


def load_structured_bytes(file_bytes: bytes, filename: str) -> list[Document]:
    """Normalize JSON, JSONL, or YAML bytes into readable Documents."""
    ext = Path(filename).suffix.lower().lstrip(".")
    raw = decode_bytes(file_bytes)

    if ext == "json":
        parsed = json.loads(raw)
        formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
    elif ext == "jsonl":
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        formatted = "\n\n".join(
            json.dumps(rec, indent=2, ensure_ascii=False) for rec in records
        )
    else:
        parsed = yaml.safe_load(raw)
        formatted = yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True)

    return [Document(page_content=formatted, metadata={"source_filename": filename})]
