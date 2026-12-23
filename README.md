# RAG-ChatBot — Multi-Utility RAG Chatbot

A conversational AI assistant that combines **persistent PDF-based Retrieval-Augmented Generation (RAG)** with **agentic tools** (calculator, live stock prices, weather, web search, date/time, and optional GitHub MCP tools), built on **LangGraph**, **LangChain**, and **Streamlit**.

Upload one or more PDFs into any chat thread and the bot will answer questions grounded in those documents with page citations — or fall back to its tools for anything else, all while persisting conversation history and vector stores across restarts.

---

## ✨ Features

- **Persistent Multi-Format RAG** — Upload multiple files per chat thread (`.pdf`, `.docx`, `.xlsx`, `.csv`, `.tsv`, `.txt`, `.md`, `.json`, `.jsonl`, `.yaml`, `.yml`, `.html`, `.xml`, code/logs), index **Web URLs**, or paste **raw text/notes** directly. Everything is chunked, embedded in FAISS, and persisted under `vector_stores/<thread_id>/` across restarts.
- **Tool-using agent** — A LangGraph agent that decides when to call tools vs. answer directly:
  - 🧮 Calculator (`add`, `sub`, `mul`, `div`)
  - 📈 Live stock quotes via Alpha Vantage
  - 🌦️ Current weather via wttr.in (HTTPS, concise metrics)
  - 🔎 Web search via DuckDuckGo
  - 🕒 Current date & time
  - 📄 Thread-aware PDF retrieval (`rag_tool`)
  - 🐙 Optional GitHub MCP tools (when `GITHUB_PAT` is set)
- **Persistent multi-thread chat** — Conversation checkpoints and thread titles/timestamps are persisted to SQLite (`chatbot.db`), with sidebar thread switching and deletion.
- **Streaming Streamlit UI** — Markdown-formatted responses stream token-by-token, with live status updates showing which tool is running.

---

## 🏗️ How it works

```mermaid
flowchart LR
    Start([START]) --> Chat["chat_node<br/>(LLM bound to tools)"]
    Chat -- tool call requested --> Tools["tools node<br/>(ToolNode)"]
    Tools --> Chat
    Chat -- final answer --> End([END])
    Chat -.checkpointed by.-> DB[(SQLite<br/>chatbot.db)]
    Tools -.queries.-> VS[(FAISS<br/>vector_stores/)]
```

---

## 📁 Project Structure

```
RAG-ChatBot/
├── backend/
│   ├── __init__.py
│   ├── config.py              # Environment config, model & RAG parameters
│   ├── db.py                  # SQLite connection, thread metadata & LangGraph SqliteSaver
│   ├── agent.py               # ChatState, dynamic system prompt, compiled LangGraph graph
│   ├── rag_chat.py            # Public backend facade
│   ├── rag/
│   │   ├── __init__.py        # Public RAG API exports
│   │   ├── embedding_model.py # OllamaEmbeddings setup
│   │   ├── vector_store.py    # Persistent per-thread FAISS store & metadata
│   │   ├── retriever.py       # MMR retriever builder & cache
│   │   ├── ingest.py          # Splitting & ingestion workflows (file/URL/text)
│   │   ├── pdf_store.py       # Backward-compatible RAG facade
│   │   └── loaders/
│   │       ├── __init__.py    # Extension registry & unified loader entrypoint
│   │       ├── text.py        # Text, markdown, code & pasted-notes loaders
│   │       ├── pdf.py         # PDF loader (PyPDFLoader)
│   │       ├── tabular.py     # CSV / TSV row-batched loaders
│   │       ├── structured.py  # JSON / JSONL / YAML loaders
│   │       ├── markup.py      # HTML / XML loaders
│   │       ├── office.py      # DOCX / XLSX archive loaders
│   │       └── web.py         # HTTP/HTTPS web URL loader
│   └── tools/
│       ├── __init__.py        # Combined tool registry
│       ├── local_tools.py     # Calculator, stock, weather, search, date/time, rag_tool
│       └── mcp_client.py      # Resilient async-to-sync GitHub MCP tool loader
├── frontend/
│   ├── __init__.py
│   ├── state.py               # Streamlit session state, history filtering, thread helpers
│   ├── sidebar.py             # Sidebar UI: New Chat, tabbed data inputs, thread list & delete
│   └── rag_stream.py          # Main Streamlit chat entrypoint
├── tests/
│   ├── __init__.py
│   ├── test_loaders.py        # Multi-format file, URL & pasted-text loader unit tests
│   ├── test_tools.py          # Tool & MCP wrapper unit tests
│   ├── test_pdf_store.py      # Persistent FAISS ingestion/merge/delete tests
│   └── test_frontend.py       # Streamlit AppTest UI & thread-switching tests
├── .env.example
├── requirements.txt
├── LICENSE                    # Apache-2.0
└── .gitignore
```

---

## ✅ Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed locally with the embedding model pulled:
  ```bash
  ollama pull qwen3-embedding:0.6b
  ```
- An Ollama Cloud account signed in locally (`ollama signin`) for `gemma4:cloud`
- A free [Alpha Vantage](https://www.alphavantage.co/support/#api-key) API key (for stock quotes)
- Optional: A GitHub Personal Access Token (`GITHUB_PAT`) for GitHub MCP tools

---

## 🚀 Installation & Running

1. **Create & activate a virtual environment, then install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables**
   Copy `.env.example` to `.env` and fill in your keys:
   ```bash
   cp .env.example .env
   ```

3. **Run the app** (from the project root)
   ```bash
   streamlit run frontend/rag_stream.py
   ```

4. **Run the test suite**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## 📄 License

Licensed under the **Apache License 2.0** — see [LICENSE](./LICENSE) for details.
