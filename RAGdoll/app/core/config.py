"""
=====================================================================
RAGdoll — Central Configuration
=====================================================================
Every tuneable knob in the entire RAG pipeline lives HERE and only
here.  Import `from app.core.config import cfg` anywhere else.

Design rationale
────────────────
Centralising configuration into a single Pydantic Settings object
gives us:
  1. **One source of truth** — no magic strings scattered across files.
  2. **Validation at startup** — typos / bad types are caught before a
     single request is served.
  3. **Environment-variable overrides** — every field can be set via an
     env var prefixed with `RAGDOLL_` (e.g. `RAGDOLL_CHUNK_SIZE=800`).
  4. **Documentation** — each field carries its own docstring / comment
     so newcomers understand not just *what* a setting is but *why* it
     matters and *how* changing it affects the system.
=====================================================================
"""

from pydantic_settings import BaseSettings
from pathlib import Path
import os


class Settings(BaseSettings):
    """
    All RAGdoll settings, loaded once at import time.
    Override any value by setting an environment variable with the
    RAGDOLL_ prefix, e.g. RAGDOLL_CHUNK_SIZE=800.
    """

    # ── Embedding Model ─────────────────────────────────────────────
    # Which sentence-transformer model to use for converting text into
    # dense vector representations.
    #
    # "all-MiniLM-L6-v2" is a great default: it is small (~80 MB),
    # fast, and produces 384-dimensional embeddings that work well for
    # semantic search.  If you need higher accuracy at the cost of
    # speed, try "all-mpnet-base-v2" (768-dim).
    #
    # Changing this INVALIDATES any existing FAISS index because the
    # dimensionality / semantic space will differ.
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # ── Chunk Size ──────────────────────────────────────────────────
    # Maximum number of *characters* in a single text chunk.
    #
    # Why it matters:
    #   • Too small → chunks lose context and retrieval quality drops.
    #   • Too large → chunks contain irrelevant text, diluting the
    #     signal and wasting LLM context window.
    #   • 500 chars ≈ 100-120 tokens — a good balance for most docs.
    CHUNK_SIZE: int = 500

    # ── Chunk Overlap ───────────────────────────────────────────────
    # Number of characters that consecutive chunks share.
    #
    # Overlap ensures that a sentence sitting on the boundary between
    # two chunks is not "lost".  100 chars of overlap means the last
    # 100 chars of chunk N are the first 100 chars of chunk N+1.
    #
    # Trade-off: higher overlap → more chunks → larger index, but
    # better boundary coverage.
    CHUNK_OVERLAP: int = 100

    # ── Top K (Retrieval) ───────────────────────────────────────────
    # How many candidate chunks to pull from FAISS during the initial
    # (fast) vector-similarity search.
    #
    # A higher K casts a wider net but adds latency and noise.
    # These candidates are later narrowed by the reranker.
    TOP_K: int = 5

    # ── Rerank Top K ────────────────────────────────────────────────
    # After the reranker scores each candidate chunk, keep only the
    # top RERANK_TOP_K results to send to the LLM.
    #
    # This focuses the LLM on the most relevant passages, improving
    # answer quality and reducing token usage.
    RERANK_TOP_K: int = 3

    # ── Reranker Enabled ────────────────────────────────────────────
    # Whether to use the cross-encoder reranker step.
    #
    # When disabled, the raw FAISS retrieval order is used.  Disabling
    # speeds up inference but may reduce answer quality because FAISS
    # uses dot-product similarity which can miss nuanced relevance.
    RERANKER_ENABLED: bool = True

    # ── Reranker Model ──────────────────────────────────────────────
    # Cross-encoder model for reranking.  "cross-encoder/ms-marco-
    # MiniLM-L-6-v2" is small and fast.  For higher quality, try
    # "BAAI/bge-reranker-base" (larger, slower, more accurate).
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Data and Index Paths ────────────────────────────────────────
    # DATA_DIR  — where uploaded documents are saved on disk.
    # INDEX_DIR — where the FAISS index and chunk metadata are stored.
    #
    # In Docker these are mounted as volumes so data persists across
    # container restarts.
    DATA_DIR: str = "./data"
    INDEX_DIR: str = "./index"
    INDEX_FILE: str = "faiss.index"
    METADATA_FILE: str = "metadata.json"

    # ── Ollama settings ─────────────────────────────────────────────
    # OLLAMA_BASE_URL — the HTTP endpoint of your Ollama server.
    # OLLAMA_MODEL    — which model to call for generation.
    #
    # The model used for generation. You can swap it for "mistral",
    # "llama3", "phi3", "gemma", etc.
    OLLAMA_BASE_URL: str = "http://ollama:11434"
    OLLAMA_MODEL: str = "fredrezones55/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b"

    # ── LLM generation parameters ──────────────────────────────────
    # Temperature controls randomness: 0 = deterministic, 1 = creative.
    # For factual RAG answers, keep it low (0.1-0.3).
    LLM_TEMPERATURE: float = 0.1

    # Maximum tokens in the LLM response.
    LLM_MAX_TOKENS: int = 1024

    # ── FastAPI ─────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # ── Chainlit ────────────────────────────────────────────────────
    # The URL that the Chainlit UI uses to reach the FastAPI backend.
    # Inside Docker Compose this is the service name; outside Docker
    # use http://localhost:8000.
    API_URL: str = "http://backend:8000"

    # ── Logging ─────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"

    class Config:
        env_prefix = "RAGDOLL_"
        case_sensitive = False


# ── Singleton instance ──────────────────────────────────────────────
# Import this everywhere:  `from app.core.config import cfg`
cfg = Settings()

# Ensure data and index directories exist at import time so
# downstream code never has to worry about it.
os.makedirs(cfg.DATA_DIR, exist_ok=True)
os.makedirs(cfg.INDEX_DIR, exist_ok=True)
