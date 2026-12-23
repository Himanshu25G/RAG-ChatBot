"""Tabular CSV and TSV loaders."""

import io
from pathlib import Path

from langchain_core.documents import Document
import pandas as pd

from backend.rag.loaders.text import decode_bytes

TABULAR_EXTENSIONS = {"csv", "tsv"}


def load_tabular_bytes(file_bytes: bytes, filename: str) -> list[Document]:
    """Load CSV/TSV bytes into row-batched Documents preserving column headers."""
    ext = Path(filename).suffix.lower().lstrip(".")
    sep = "\t" if ext == "tsv" else ","
    text = decode_bytes(file_bytes)
    df = pd.read_csv(io.StringIO(text), sep=sep)
    if df.empty:
        return []

    rows_per_doc = 25
    docs: list[Document] = []
    columns = list(df.columns)
    for start in range(0, len(df), rows_per_doc):
        batch = df.iloc[start : start + rows_per_doc]
        lines = [f"File: {filename} | Columns: {', '.join(map(str, columns))}"]
        for idx, row in batch.iterrows():
            row_str = " | ".join(f"{col}: {row[col]}" for col in columns)
            lines.append(f"Row {idx + 1}: {row_str}")
        docs.append(
            Document(
                page_content="\n".join(lines),
                metadata={
                    "source_filename": filename,
                    "row_start": start + 1,
                    "row_end": start + len(batch),
                },
            )
        )
    return docs
