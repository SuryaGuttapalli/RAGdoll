"""
=====================================================================
RAGdoll — Text Chunker
=====================================================================
Splits a large document into smaller, overlapping text chunks.

Why chunking matters
────────────────────
LLMs have limited context windows.  Even with very long contexts, the
model's attention is diluted over thousands of tokens.  By splitting
documents into focused chunks (500 chars ≈ 100–120 tokens) we can:

  1. **Retrieve** only the most relevant passages.
  2. **Fit** several passages into the prompt without exceeding limits.
  3. **Improve precision** — the LLM sees concentrated, relevant text
     rather than an entire 200-page PDF.

Why overlap?
────────────
Imagine a sentence that starts at character 490 and ends at 520.
Without overlap, a chunk boundary at 500 would split the sentence and
neither chunk would contain the full thought.  By copying the last
`CHUNK_OVERLAP` characters of chunk N into chunk N+1, we guarantee
that boundary sentences appear *intact* in at least one chunk.

Trade-offs
──────────
  • Larger CHUNK_SIZE  → fewer chunks, but each is less focused.
  • Larger CHUNK_OVERLAP → better boundary coverage, but more chunks
    (= bigger FAISS index and more embedding compute).
=====================================================================
"""

import logging
from typing import List
from app.core.config import cfg

logger = logging.getLogger("ragdoll.chunker")


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[str]:
    """
    Split `text` into overlapping chunks.

    Parameters
    ----------
    text : str
        The full document text.
    chunk_size : int, optional
        Maximum characters per chunk.  Falls back to cfg.CHUNK_SIZE.
    chunk_overlap : int, optional
        Number of overlapping characters between consecutive chunks.
        Falls back to cfg.CHUNK_OVERLAP.

    Returns
    -------
    List[str]
        The list of text chunks.
    """
    size = chunk_size or cfg.CHUNK_SIZE
    overlap = chunk_overlap or cfg.CHUNK_OVERLAP

    # Guard: overlap must be smaller than size, otherwise we loop forever.
    if overlap >= size:
        logger.warning(
            f"Overlap ({overlap}) >= chunk size ({size}). "
            "Setting overlap to size // 4."
        )
        overlap = size // 4

    # Guard: empty or whitespace-only text.
    text = text.strip()
    if not text:
        logger.warning("Received empty text — returning no chunks.")
        return []

    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # Advance by (size - overlap) to create the overlap window.
        start += size - overlap

    logger.info(
        f"Chunked {len(text)} chars → {len(chunks)} chunks "
        f"(size={size}, overlap={overlap})"
    )
    return chunks
