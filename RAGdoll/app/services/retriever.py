"""
=====================================================================
RAGdoll — Retriever
=====================================================================
The retriever is the bridge between a user's natural-language question
and the stored document chunks.

Pipeline
────────
  1. Embed the query into the same vector space as the documents.
  2. Use FAISS to find the top-K most similar chunks.
  3. Return them as a structured list so the reranker or LLM can
     consume them.

Why a separate retriever module?
────────────────────────────────
It decouples the *search strategy* from the *storage engine*.  If you
later swap FAISS for Pinecone, Qdrant, or Weaviate, only this module
(and vector_store.py) needs to change — the rest of the pipeline is
untouched.
=====================================================================
"""

import logging
from typing import List, Tuple

from app.services.embedder import embed_query
from app.services.vector_store import search
from app.core.config import cfg

logger = logging.getLogger("ragdoll.retriever")


def retrieve(
    query: str,
    top_k: int | None = None,
) -> List[Tuple[str, float, str]]:
    """
    Retrieve the most relevant document chunks for a query.

    Parameters
    ----------
    query : str
        The user's question.
    top_k : int, optional
        How many chunks to return.  Defaults to cfg.TOP_K.

    Returns
    -------
    List[Tuple[str, float, str]]
        Each tuple is (chunk_text, similarity_score, source_file).
        Sorted by descending similarity.
    """
    logger.info(f"Retrieving chunks for query: '{query[:80]}…'")

    # Step 1: Embed the query
    query_vec = embed_query(query)

    # Step 2: FAISS similarity search
    results = search(query_vec, top_k=top_k or cfg.TOP_K)

    logger.info(f"Retrieved {len(results)} chunks")
    return results
