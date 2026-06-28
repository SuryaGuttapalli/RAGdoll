"""
=====================================================================
RAGdoll — Pydantic Request / Response Schemas
=====================================================================
These models define the *contract* between the API and its clients.
Using Pydantic means:
  • Automatic request validation (bad payloads → clear 422 errors).
  • Auto-generated OpenAPI / Swagger docs.
  • Type hints that IDEs and linters understand.

Every field carries a `description` so that the Swagger UI is self-
documenting — no separate wiki required.
=====================================================================
"""

from pydantic import BaseModel, Field
from typing import List, Optional


# ── Query ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Payload sent by the client when asking a question.

    `query`  — the natural-language question the user wants answered.
    """
    query: str = Field(
        ...,
        min_length=1,
        description="The question to answer using ingested documents.",
        json_schema_extra={"example": "What is retrieval-augmented generation?"},
    )


class SourceChunk(BaseModel):
    """
    A single chunk that was used as evidence for the answer.

    Returning sources makes the system *transparent* — users can verify
    the LLM did not hallucinate.
    """
    text: str = Field(..., description="The chunk text that was retrieved.")
    score: float = Field(
        ...,
        description="Relevance score (higher = more relevant). "
                    "After reranking this is the cross-encoder score; "
                    "before reranking it is cosine similarity.",
    )
    source_file: Optional[str] = Field(
        None,
        description="Original filename the chunk came from.",
    )


class QueryResponse(BaseModel):
    """
    What the API returns after processing a /query request.
    """
    answer: str = Field(..., description="The generated answer from the LLM.")
    sources: List[SourceChunk] = Field(
        default_factory=list,
        description="The top-K chunks that informed the answer.",
    )


# ── Ingest ──────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    """
    Returned after a document has been ingested into the vector store.
    """
    status: str = Field(..., description="'success' or 'error'.")
    filename: str = Field(..., description="Name of the uploaded file.")
    num_chunks: int = Field(
        ...,
        description="How many text chunks were created and indexed.",
    )
    message: str = Field(
        ...,
        description="Human-readable summary of what happened.",
    )


# ── Health ──────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Simple liveness / readiness check."""
    status: str = "ok"
    index_loaded: bool = False
    num_vectors: int = 0
