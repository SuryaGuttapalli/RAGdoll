"""
=====================================================================
RAGdoll — Reranker
=====================================================================
Re-scores and re-orders retrieved chunks using a cross-encoder model.

Retrieval vs Reranking — what's the difference?
────────────────────────────────────────────────

**Retrieval** (embedder + FAISS):
  • Uses a *bi-encoder*: query and document are embedded independently.
  • Very fast (milliseconds over millions of docs) because it's just
    a dot-product search.
  • But: the query and document never "see" each other during encoding,
    so nuanced relevance can be missed.

**Reranking** (cross-encoder):
  • Feeds (query, document) as a *pair* into a single transformer.
  • The model attends over both simultaneously, capturing fine-grained
    interactions (negation, paraphrase, entailment).
  • Much more accurate, but ~100× slower per pair.

The two-stage pipeline
──────────────────────
  Stage 1: Retrieve top-K candidates quickly with bi-encoder + FAISS.
  Stage 2: Re-score those K candidates with the cross-encoder.
           Keep only the best RERANK_TOP_K.

This gives us the *speed* of vector search plus the *accuracy* of
cross-attention, at a fraction of the cost of running the cross-
encoder over the entire corpus.

Fallback behaviour
──────────────────
If the reranker model can't be loaded (missing dependency, OOM, etc.)
or if reranking is disabled in config, we gracefully fall back to
the raw FAISS ordering.  The system never crashes.
=====================================================================
"""

import logging
from typing import List, Tuple

from app.core.config import cfg

logger = logging.getLogger("ragdoll.reranker")

# ── Lazy singleton ──────────────────────────────────────────────────
_reranker = None
_reranker_available = None  # None = not yet checked


def _load_reranker():
    """
    Attempt to load the cross-encoder reranker model.
    Returns the model or None on failure.
    """
    global _reranker, _reranker_available

    if _reranker_available is not None:
        return _reranker  # already checked

    try:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading reranker model: {cfg.RERANKER_MODEL}")
        _reranker = CrossEncoder(cfg.RERANKER_MODEL)
        _reranker_available = True
        logger.info("Reranker model loaded successfully.")
    except Exception as e:
        logger.warning(
            f"Could not load reranker ({e}). "
            "Falling back to raw retrieval order."
        )
        _reranker = None
        _reranker_available = False

    return _reranker


def rerank(
    query: str,
    candidates: List[Tuple[str, float, str]],
    top_k: int | None = None,
) -> List[Tuple[str, float, str]]:
    """
    Re-score and re-order candidate chunks.

    Parameters
    ----------
    query : str
        The user's question.
    candidates : List[Tuple[str, float, str]]
        (chunk_text, orig_score, source_file) from the retriever.
    top_k : int, optional
        How many to keep after reranking.  Defaults to cfg.RERANK_TOP_K.

    Returns
    -------
    List[Tuple[str, float, str]]
        Reranked and truncated list.
    """
    k = top_k or cfg.RERANK_TOP_K

    # If reranking is disabled in config, just slice and return.
    if not cfg.RERANKER_ENABLED:
        logger.info("Reranking disabled — using raw retrieval order.")
        return candidates[:k]

    model = _load_reranker()

    if model is None:
        logger.info("Reranker unavailable — using raw retrieval order.")
        return candidates[:k]

    # Build (query, chunk_text) pairs for the cross-encoder.
    pairs = [(query, text) for text, _, _ in candidates]

    logger.info(f"Reranking {len(pairs)} candidates…")
    scores = model.predict(pairs)

    # Combine new scores with original metadata.
    reranked = [
        (text, float(new_score), src)
        for (text, _, src), new_score in zip(candidates, scores)
    ]

    # Sort descending by cross-encoder score.
    reranked.sort(key=lambda x: x[1], reverse=True)

    logger.info(
        f"Reranking complete. Top score: {reranked[0][1]:.4f}, "
        f"returning top {k}."
    )
    return reranked[:k]
