"""
=====================================================================
RAGdoll — /query Route
=====================================================================
Handles the full RAG query pipeline:

  1. Receive the user's question.
  2. Retrieve top-K relevant chunks from FAISS.
  3. Rerank the candidates (if enabled).
  4. Send the context + question to the LLM.
  5. Return the answer and the supporting source chunks.

This is the core value proposition of RAG: *grounded* generation.
The LLM only sees curated context, dramatically reducing
hallucination compared to asking a vanilla LLM.
=====================================================================
"""

import logging

from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse, SourceChunk
from app.services.retriever import retrieve
from app.services.reranker import rerank
from app.services.llm import generate_answer
from app.services.vector_store import get_index_stats

logger = logging.getLogger("ragdoll.routes.query")

router = APIRouter(tags=["Query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question over your ingested documents",
    description=(
        "Sends a natural-language question through the full RAG pipeline: "
        "embedding → retrieval → reranking → LLM generation."
    ),
)
async def query_documents(req: QueryRequest):
    """
    Full RAG query pipeline.
    """
    # ── Pre-check: is the index populated? ──────────────────────────
    stats = get_index_stats()
    if not stats["loaded"] or stats["num_vectors"] == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "No documents have been ingested yet. "
                "Upload a file via /ingest first."
            ),
        )

    logger.info(f"Query received: '{req.query}'")

    # ── Step 1 + 2: Embed query & retrieve ──────────────────────────
    candidates = retrieve(req.query)

    if not candidates:
        return QueryResponse(
            answer="No relevant documents found. Please ingest some documents first.",
            sources=[],
        )

    # ── Step 3: Rerank ──────────────────────────────────────────────
    top_chunks = rerank(req.query, candidates)

    # ── Step 4 + 5: Build prompt & generate answer ──────────────────
    answer = await generate_answer(req.query, top_chunks)

    # ── Step 6: Build response ──────────────────────────────────────
    sources = [
        SourceChunk(text=text, score=score, source_file=src)
        for text, score, src in top_chunks
    ]

    logger.info(f"Returning answer ({len(answer)} chars) with {len(sources)} sources.")

    return QueryResponse(answer=answer, sources=sources)
