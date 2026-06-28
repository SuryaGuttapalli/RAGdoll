# 🧸 RAGdoll

> A complete, local Retrieval-Augmented Generation system with FastAPI, Chainlit, and Docker.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🤔 What is RAG?

**Retrieval-Augmented Generation (RAG)** is a technique that makes Large Language Models (LLMs) smarter by giving them access to your own documents.

Instead of relying on what the LLM memorised during training (which may be outdated or incomplete), RAG:

1. **Retrieves** the most relevant passages from your uploaded documents.
2. **Augments** the LLM's prompt with those passages.
3. **Generates** an answer grounded in real evidence.

Think of it like giving the LLM an open-book exam instead of a closed-book one.

---

## 🏗️ How RAGdoll Works

```
User Question
     │
     ▼
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│  Embed   │────▶│  FAISS   │────▶│ Reranker │────▶│  Ollama  │
│  Query   │     │ Retrieve │     │ (Cross-  │     │   LLM    │
│          │     │  Top-K   │     │ Encoder) │     │ Generate │
└──────────┘     └──────────┘     └──────────┘     └──────────┘
                                                         │
                                                         ▼
                                                   Final Answer
                                                   + Sources
```

### The Pipeline

| Step | Module | What it does |
|------|--------|-------------|
| 1 | `file_loader.py` | Extracts text from PDF / TXT files |
| 2 | `chunker.py` | Splits text into overlapping chunks (500 chars, 100 overlap) |
| 3 | `embedder.py` | Converts chunks to 384-dim vectors via sentence-transformers |
| 4 | `vector_store.py` | Stores/searches vectors with FAISS (cosine similarity) |
| 5 | `retriever.py` | Embeds the query and retrieves top-K similar chunks |
| 6 | `reranker.py` | Re-scores candidates with a cross-encoder for higher precision |
| 7 | `llm.py` | Sends context + question to Ollama and returns the answer |

---

## 🚀 Quick Start (Docker — Recommended)

### Prerequisites

- [Docker Desktop](https://docs.docker.com/get-docker/) installed and running
- At least **8 GB RAM** (for Ollama + Qwen 4B)
- ~4 GB disk space (Docker images + Qwen model weights)

### One command to start everything:

```bash
docker compose up --build
```

This automatically:
1. ✅ Starts **Ollama** and pulls the **Qwen 4B** model
2. ✅ Starts the **FastAPI backend** on `http://localhost:8000`
3. ✅ Starts the **Chainlit chat UI** on `http://localhost:8501`

### Access the services:

| Service | URL |
|---------|-----|
| 💬 Chat UI (Chainlit) | [http://localhost:8501](http://localhost:8501) |
| 📡 API Docs (Swagger) | [http://localhost:8000/docs](http://localhost:8000/docs) |
| 🔍 API Health Check | [http://localhost:8000/health](http://localhost:8000/health) |
| 🤖 Ollama | [http://localhost:11434](http://localhost:11434) |

### Stop everything:

```bash
docker compose down        # Stop containers
docker compose down -v     # Stop + delete volumes (reset data)
```

---

## 🖥️ Running Locally (Without Docker)

### 1. Install dependencies

```bash
cd RAGdoll
pip install -r requirements.txt
```

### 2. Install and start Ollama

```bash
# Download from https://ollama.ai
ollama serve                   # Start the server
ollama pull fredrezones55/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b            # Download the model
```

### 3. Start the backend

```bash
# Set Ollama URL for local development
export RAGDOLL_OLLAMA_BASE_URL=http://localhost:11434
export RAGDOLL_API_URL=http://localhost:8000

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Start the Chainlit UI

```bash
# In a new terminal
export RAGDOLL_API_URL=http://localhost:8000
chainlit run ui/app.py --port 8501
```

---

## 📖 Usage

### Via the Chat UI

1. Open [http://localhost:8501](http://localhost:8501)
2. Click the 📎 attachment button and upload a PDF or TXT file
3. Wait for the "ingested successfully" confirmation
4. Ask questions about your document!

### Via the API

#### Ingest a document:

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@my_document.pdf"
```

#### Ask a question:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic of the document?"}'
```

#### Check health:

```bash
curl http://localhost:8000/health
```

---

## 📂 Project Structure

```
RAGdoll/
├── app/
│   ├── main.py              # FastAPI entrypoint
│   ├── core/
│   │   └── config.py        # ALL configuration (one source of truth)
│   ├── routes/
│   │   ├── ingest.py        # POST /ingest — upload & index documents
│   │   └── query.py         # POST /query  — ask questions
│   ├── services/
│   │   ├── chunker.py       # Text splitting with overlap
│   │   ├── embedder.py      # sentence-transformers embeddings
│   │   ├── vector_store.py  # FAISS index management
│   │   ├── retriever.py     # Query → top-K chunk retrieval
│   │   ├── reranker.py      # Cross-encoder reranking
│   │   └── llm.py           # Ollama LLM integration
│   ├── models/
│   │   └── schemas.py       # Pydantic request/response models
│   └── utils/
│       └── file_loader.py   # PDF & TXT text extraction
├── ui/
│   └── app.py               # Chainlit chat interface
├── data/                     # Uploaded documents (persistent volume)
├── index/                    # FAISS index files (persistent volume)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## ⚙️ Configuration

All settings are in `app/core/config.py`. Override any setting via environment variables with the `RAGDOLL_` prefix:

```bash
# Examples
RAGDOLL_CHUNK_SIZE=800
RAGDOLL_TOP_K=10
RAGDOLL_OLLAMA_MODEL=llama3
RAGDOLL_LLM_TEMPERATURE=0.2
```

| Setting | Default | Description |
|---------|---------|-------------|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model for embeddings |
| `CHUNK_SIZE` | `500` | Max characters per text chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Number of chunks to retrieve from FAISS |
| `RERANK_TOP_K` | `3` | Number of chunks after reranking |
| `RERANKER_ENABLED` | `true` | Enable/disable cross-encoder reranking |
| `OLLAMA_MODEL` | `fredrezones55/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b` | Ollama LLM model for generation |
| `LLM_TEMPERATURE` | `0.1` | Generation randomness (0=deterministic) |

---

## 🧪 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ingest` | Upload and index a document (PDF/TXT) |
| `POST` | `/query` | Ask a question over ingested documents |
| `GET` | `/health` | Health check + index stats |
| `POST` | `/reload-index` | Force-reload FAISS index from disk |

Full interactive docs at: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `Could not connect to Ollama` | Make sure Ollama is running. In Docker: check `docker compose logs ollama` |
| First request is slow | The embedding model downloads on first use (~80 MB). Subsequent requests are fast. |
| `No documents ingested yet` | Upload a file via the chat UI or `/ingest` endpoint first |
| Out of memory | Qwen 4B needs ~4 GB RAM. Try a smaller model: `RAGDOLL_OLLAMA_MODEL=gemma:2b` |
| FAISS index corrupted | Delete the `index/` directory and re-ingest your documents |

---

## 📝 License

Apache Licence 2.0 — Make sure to keep a copy of it
