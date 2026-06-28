"""
=====================================================================
RAGdoll — FastAPI Application Entry Point
=====================================================================
This is the main file that bootstraps the FastAPI application.

  • Registers all route modules.
  • Configures CORS (so Chainlit can call the API from a different
    origin in development).
  • Adds a health-check endpoint.
  • Sets up structured logging.
  • Pre-loads the FAISS index and embedding model at startup.

To run locally (outside Docker):
    cd RAGdoll
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
=====================================================================
"""

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import cfg
from app.routes import ingest, query
from app.models.schemas import HealthResponse
from app.services.vector_store import create_or_load_index, get_index_stats
from app.services.embedder import get_embedding_dimension

# ── Logging setup ───────────────────────────────────────────────────
logging.basicConfig(
    level=cfg.LOG_LEVEL,
    format="%(asctime)s │ %(name)-28s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)

logger = logging.getLogger("ragdoll.main")


# ── Lifespan (startup / shutdown) ───────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when the app starts and once when it shuts down.

    On startup:
      • Load the embedding model (downloads on first run).
      • Load or create the FAISS index.

    This eliminates cold-start latency on the first request.
    """
    logger.info("═" * 60)
    logger.info("  RAGdoll — starting up")
    logger.info("═" * 60)

    # Pre-load the embedding model so the first request isn't slow.
    dim = get_embedding_dimension()
    logger.info(f"Embedding dimension: {dim}")

    # Load existing FAISS index (if any).
    create_or_load_index(dim)

    stats = get_index_stats()
    logger.info(f"FAISS index: {stats['num_vectors']} vectors loaded.")
    logger.info("RAGdoll ready to serve requests.\n")

    yield  # ← app runs here

    logger.info("RAGdoll shutting down.")


# ── App instance ────────────────────────────────────────────────────

app = FastAPI(
    title="RAGdoll",
    version="1.0.0",
    description=(
        "A local Retrieval-Augmented Generation system.  "
        "Ingest documents, ask questions, get grounded answers."
    ),
    lifespan=lifespan,
)

# ── CORS ────────────────────────────────────────────────────────────
# Allow all origins in dev.  In production, restrict to your domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register routers ───────────────────────────────────────────────
app.include_router(ingest.router)
app.include_router(query.router)


# ── Health check ────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Check API health and index status",
)
async def health():
    stats = get_index_stats()
    return HealthResponse(
        status="ok",
        index_loaded=stats["loaded"],
        num_vectors=stats["num_vectors"],
    )


@app.post(
    "/reload-index",
    tags=["Admin"],
    summary="Force-reload the FAISS index from disk",
)
async def reload_index():
    """
    Useful after manually modifying the index files or after
    ingesting from another process.
    """
    from app.services.vector_store import reload_index as _reload
    _reload()
    stats = get_index_stats()
    return {"status": "reloaded", "num_vectors": stats["num_vectors"]}
