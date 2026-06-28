"""
=====================================================================
RAGdoll — Embedding Service
=====================================================================
Converts text strings into dense numerical vectors (embeddings) using
a sentence-transformer model.

What is an embedding?
─────────────────────
An embedding is a fixed-length vector (e.g. 384 floats) that captures
the *meaning* of a piece of text.  Two semantically similar sentences
produce vectors that are close in cosine/dot-product space, even if
they share no words.

Example:
  "The cat sat on the mat"  →  [0.12, -0.97, …, 0.44]  (384-dim)
  "A feline rested on a rug" → [0.11, -0.95, …, 0.45]  (very close!)

Why batch embedding?
────────────────────
sentence-transformers can process many strings at once, leveraging GPU
parallelism.  Embedding 100 chunks in one `model.encode(batch)` call
is *much* faster than looping one at a time.

Model choice
────────────
The default "all-MiniLM-L6-v2" is:
  • Small (~80 MB)       — fits in RAM easily
  • Fast                 — ~14K sentences/sec on CPU
  • 384-dimensional      — compact index
  • Good quality         — top-tier on MTEB for its size

If you need better quality and can afford the slowdown, switch to
"all-mpnet-base-v2" (768-dim, ~420 MB).
=====================================================================
"""

import logging
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
from app.core.config import cfg

logger = logging.getLogger("ragdoll.embedder")

# ── Lazy singleton ──────────────────────────────────────────────────
# The model is loaded once on first call.  Subsequent calls reuse it.
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Load the sentence-transformer model (lazy, singleton)."""
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {cfg.EMBEDDING_MODEL}")
        _model = SentenceTransformer(cfg.EMBEDDING_MODEL)
        logger.info(
            f"Model loaded — embedding dimension: "
            f"{_model.get_sentence_embedding_dimension()}"
        )
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Embed a list of text strings into a 2-D numpy array.

    Parameters
    ----------
    texts : List[str]
        The strings to embed.

    Returns
    -------
    np.ndarray
        Shape (len(texts), embedding_dim).  dtype=float32 because
        FAISS requires float32 vectors.
    """
    model = _get_model()
    logger.info(f"Embedding {len(texts)} text(s)…")
    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalise so dot-product == cosine sim
    )
    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string.

    Returns a 2-D array of shape (1, embedding_dim) so it can be
    passed directly to FAISS `search()`.
    """
    return embed_texts([query])


def get_embedding_dimension() -> int:
    """Return the dimensionality of the current embedding model."""
    return _get_model().get_sentence_embedding_dimension()
