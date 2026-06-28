"""
=====================================================================
RAGdoll — /ingest Route
=====================================================================
Handles document upload → text extraction → chunking → embedding →
FAISS indexing in a single endpoint.

Flow:
  1. Client sends a multipart file upload (PDF or TXT).
  2. We save it to DATA_DIR.
  3. Extract text (file_loader).
  4. Chunk the text (chunker).
  5. Embed all chunks (embedder).
  6. Add embeddings to FAISS (vector_store).
  7. Return stats about what was ingested.
=====================================================================
"""

import logging
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.core.config import cfg
from app.models.schemas import IngestResponse
from app.utils.file_loader import load_file
from app.services.chunker import chunk_text
from app.services.embedder import embed_texts, get_embedding_dimension
from app.services.vector_store import add_vectors, create_or_load_index

logger = logging.getLogger("ragdoll.routes.ingest")

router = APIRouter(tags=["Ingestion"])


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest a document into the vector store",
    description=(
        "Upload a PDF or TXT file. The system will extract text, split "
        "it into chunks, embed them, and store in FAISS for retrieval."
    ),
)
async def ingest_document(file: UploadFile = File(...)):
    """
    Ingest a single document.

    Accepts: .pdf, .txt
    """
    # ── Validate file type ──────────────────────────────────────────
    filename = file.filename or "unknown"
    suffix = Path(filename).suffix.lower()

    if suffix not in (".pdf", ".txt"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: '{suffix}'. Use .pdf or .txt.",
        )

    # ── Save file to disk ──────────────────────────────────────────
    save_path = Path(cfg.DATA_DIR) / filename
    logger.info(f"Saving uploaded file to {save_path}")

    content = await file.read()
    save_path.write_bytes(content)

    # ── Extract text ────────────────────────────────────────────────
    text = load_file(save_path)
    if not text or not text.strip():
        raise HTTPException(
            status_code=400,
            detail=f"Could not extract any text from '{filename}'.",
        )

    logger.info(f"Extracted {len(text)} characters from '{filename}'")

    # ── Chunk ───────────────────────────────────────────────────────
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="Chunking produced zero chunks — file may be empty.",
        )

    # ── Embed ───────────────────────────────────────────────────────
    embeddings = embed_texts(chunks)

    # ── Store in FAISS ──────────────────────────────────────────────
    # Ensure the index is initialised with the correct dimension.
    create_or_load_index(get_embedding_dimension())
    total = add_vectors(embeddings, chunks, source_file=filename)

    msg = (
        f"Successfully ingested '{filename}': "
        f"{len(chunks)} chunks created, {total} total vectors in index."
    )
    logger.info(msg)

    return IngestResponse(
        status="success",
        filename=filename,
        num_chunks=len(chunks),
        message=msg,
    )
