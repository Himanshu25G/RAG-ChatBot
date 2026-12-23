"""Embedding model configuration for the RAG pipeline."""

from langchain_ollama import OllamaEmbeddings

from backend.config import EMBEDDING_MODEL, OLLAMA_LOCAL_URL

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_LOCAL_URL,
)
