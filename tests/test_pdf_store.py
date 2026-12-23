"""Unit tests for persistent RAG vector store, retriever, and ingestion modules."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import backend.rag.embedding_model as embeddings_module
import backend.rag.loaders.pdf as pdf_loader_module
import backend.rag.retriever as retriever_module
import backend.rag.vector_store as vector_store_module
from backend.rag import (
    delete_thread_documents,
    get_retriever,
    ingest_file,
    ingest_pdf,
    ingest_text,
    thread_document_metadata,
    thread_has_document,
)


class _FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float((len(t) % 7) + 1), 0.5, 0.25, 0.125] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float((len(text) % 7) + 1), 0.5, 0.25, 0.125]


class _FakeLoader:
    def __init__(self, docs):
        self._docs = docs

    def load(self):
        return self._docs


class TestPdfStore(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.store_dir = Path(self.tmp_dir.name)
        vector_store_module._THREAD_STORES.clear()
        vector_store_module._THREAD_METADATA.clear()
        retriever_module._THREAD_RETRIEVERS.clear()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_ingest_persist_merge_and_delete(self):
        tid = "thread-test-1"
        fake_emb = _FakeEmbeddings()

        with patch.object(vector_store_module, "VECTOR_STORE_DIR", self.store_dir), \
             patch.object(embeddings_module, "embeddings", fake_emb):

            # Empty/scanned PDF rejected cleanly
            with patch.object(
                pdf_loader_module,
                "PyPDFLoader",
                return_value=_FakeLoader([Document(page_content="   ", metadata={"page": 0})]),
            ):
                with self.assertRaises(ValueError):
                    ingest_pdf(b"%PDF-1.4 dummy", tid, filename="scan.pdf")

            # First PDF ingested and persisted
            with patch.object(
                pdf_loader_module,
                "PyPDFLoader",
                return_value=_FakeLoader(
                    [Document(page_content="Alpha project roadmap details.", metadata={"page": 0})]
                ),
            ):
                summary1 = ingest_pdf(b"%PDF-1.4 dummy", tid, filename="doc1.pdf")
                self.assertEqual(summary1["filename"], "doc1.pdf")
                self.assertEqual(summary1["total_files"], 1)

            # Second source (CSV) + raw text merged into same thread
            summary2 = ingest_file(b"task,owner\nLaunch,Alice\n", tid, filename="tasks.csv")
            self.assertEqual(summary2["total_files"], 2)

            summary3 = ingest_text("Budget approved for Q4.", tid, title="Q4 Notes")
            self.assertEqual(summary3["total_files"], 3)

            # Clear in-memory caches to verify disk reload works after restart
            vector_store_module._THREAD_STORES.clear()
            vector_store_module._THREAD_METADATA.clear()
            retriever_module._THREAD_RETRIEVERS.clear()

            self.assertTrue(thread_has_document(tid))
            meta = thread_document_metadata(tid)
            self.assertEqual(meta["files"], ["doc1.pdf", "tasks.csv", "Q4 Notes"])
            retriever = get_retriever(tid)
            self.assertIsNotNone(retriever)
            hits = retriever.invoke("roadmap")
            self.assertGreaterEqual(len(hits), 1)

            # Deletion cleans both memory and disk
            delete_thread_documents(tid)
            self.assertFalse(thread_has_document(tid))
            self.assertIsNone(get_retriever(tid))


if __name__ == "__main__":
    unittest.main()
