"""Centralized configuration and environment settings for RAG-ChatBot."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# LLM & Embedding configuration
OLLAMA_CLOUD_URL = os.getenv("OLLAMA_CLOUD_URL", "https://ollama.com")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:cloud")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

OLLAMA_LOCAL_URL = os.getenv("OLLAMA_LOCAL_URL", "http://127.0.0.1:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")

# Persistence paths
CHATBOT_DB_PATH = Path(os.getenv("CHATBOT_DB_PATH", BASE_DIR / "chatbot.db"))
VECTOR_STORE_DIR = Path(os.getenv("VECTOR_STORE_DIR", BASE_DIR / "vector_stores"))

# RAG chunking & retrieval parameters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "5"))
RETRIEVER_FETCH_K = int(os.getenv("RETRIEVER_FETCH_K", "20"))

# External API / MCP credentials
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY")
GITHUB_PAT = os.getenv("GITHUB_PAT")
GITHUB_MCP_URL = os.getenv("GITHUB_MCP_URL", "https://api.githubcopilot.com/mcp/")
