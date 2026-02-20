# 📚 RAG PDF Q&A — CLOUDSUFI Case Study

A production-quality, minimal **Retrieval-Augmented Generation (RAG)** application that
answers questions from uploaded PDFs with inline citations.

| Component       | Technology                                  |
|-----------------|---------------------------------------------|
| LLM             | Groq API — `openai/gpt-oss-120b`            |
| Vector DB       | ChromaDB (ephemeral / in-memory)            |
| Embeddings      | `BAAI/bge-small-en-v1.5` via fastembed (ONNX) |
| UI              | Streamlit                                   |
| Language        | Python 3.10+                                |

---

## 🏗️ Architecture Overview

```
┌──────────────┐      ┌──────────────┐      ┌────────────────┐
│  Streamlit   │─────▶│  Ingestion   │─────▶│   ChromaDB     │
│  Frontend    │      │  Pipeline    │      │  (in-memory)   │
│              │      │  ingest.py   │      │  ephemeral     │
└──────┬───────┘      └──────────────┘      └───────┬────────┘
       │                                            │
       │  question                                  │ top-k chunks
       ▼                                            │
┌──────────────┐      ┌──────────────┐              │
│  RAG Pipeline│─────▶│  Groq LLM    │◀─────────────┘
│ rag_pipeline │      │  llm.py      │
└──────────────┘      └──────────────┘
```

### Module Breakdown

| File               | Responsibility                                   |
|--------------------|--------------------------------------------------|
| `streamlit_app.py` | UI: upload, ingest, question, answer display     |
| `ingest.py`        | PDF loading, chunking, embedding, ChromaDB upsert|
| `rag_pipeline.py`  | Query embedding, retrieval, prompt, LLM call     |
| `embeddings.py`    | Embedding layer using fastembed (ONNX, ~1s load) |
| `llm.py`           | Groq chat completions client with retry          |
| `utils.py`         | Hashing, logging, helpers                        |

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone <repo-url>
cd CLOUDSUFI_Case_Study

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate    # macOS / Linux
# .venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your Groq API key
```

| Variable         | Default      | Description                         |
|------------------|--------------|-------------------------------------|
| `GROQ_API_KEY`   | *(required)* | Your Groq API key                   |
| `EMBED_PROVIDER` | `local`      | Embedding provider (currently `local`) |

### 3. Run

```bash
python -m streamlit run streamlit_app.py
```

The app opens at **http://localhost:8501**.

---

## 📋 Example Workflow

1. **Upload** — drag 1–3 PDFs into the sidebar uploader.
2. **Ingest** — click **🚀 Ingest Documents**. Progress messages appear in the sidebar.
3. **Ask** — type a question in the main panel and click **🔎 Ask**.
4. **Read** — the answer appears with inline citations. Expand any citation for the full chunk text.
5. **Clear** — click **🗑️ Clear All & Start Fresh** to reset and upload new documents.

> **Note:** Storage is ephemeral (in-memory). Each new browser session starts fresh — upload your PDFs again to begin a new conversation.

### Deduplication

If you click **Ingest Documents** again with the same PDF, it will be **automatically skipped** (SHA-256 content hash check). Only genuinely new/different files are re-ingested.

### Test question (using the included CLOUDSUFI case study PDF):

> **"What is the objective of this case study?"**

Expected: a correctly cited answer mentioning the case study's goals, with at least one `[CLOUDSUFI-Case Study.pdf | page X]` citation.

---

## 🐳 Docker

### Build & Run

```bash
docker compose up --build
```

The app is available at **http://localhost:8501**.

### Manual Docker Build

```bash
docker build -t rag-pdf-qa .
docker run -p 8501:8501 --env-file .env rag-pdf-qa
```

---

## ⚡ Performance

| Operation              | Time      | Notes                              |
|------------------------|-----------|------------------------------------|
| App startup            | ~2–3s     | fastembed ONNX model loads in ~1s  |
| Ingest 2-page PDF      | ~1s       | Extract + chunk + embed + store    |
| Query + answer         | ~2–3s     | Embed query + retrieve + Groq LLM |

The embedding layer uses **fastembed** (ONNX Runtime) instead of sentence-transformers (PyTorch), reducing the model load time from ~90 seconds to ~1 second.

---


## 🔮 Future Improvements

- **Reranker** — add a cross-encoder reranker for better precision
- **Semantic chunking** — use sentence-boundary or semantic-similarity based splitting
- **OCR support** — integrate Tesseract for scanned PDFs
- **Hybrid search** — combine dense vectors with BM25 keyword search
- **Source filtering** — filter retrieval by specific document
- **Streaming answers** — stream Groq responses token-by-token in the UI
- **Persistent storage** — optional ChromaDB persistence for long-running deployments

---

## 📄 License

MIT — see `LICENSE` for details.
