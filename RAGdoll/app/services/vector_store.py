"""
=====================================================================
RAGdoll — FAISS Vector Store
=====================================================================
Manages a FAISS index for dense-vector similarity search, plus a
parallel metadata store that maps each vector ID back to its text
and source file.

What is FAISS?
──────────────
FAISS (Facebook AI Similarity Search) is a library for efficient
nearest-neighbour search in high-dimensional spaces.  Given a query
vector, FAISS can find the K most similar vectors in an index of
millions in milliseconds.

How it works (simplified)
─────────────────────────
  1. We build a **flat index** (IndexFlatIP) — it stores every vector
     and computes exact inner-product (dot-product) similarity.
  2. Because we L2-normalise embeddings in `embedder.py`, inner-product
     is equivalent to **cosine similarity**.
  3. At query time we call `index.search(query_vector, top_k)` and get
     back the K nearest vector IDs + their similarity scores.

Persistence
───────────
FAISS indexes are pure binary blobs.  We save / load them alongside a
JSON metadata file that maps vector IDs → (text, source_file).

Why a flat index?
─────────────────
For small-to-medium document collections (< 1M chunks), a flat index
is perfectly fast and gives **exact** results.  If you scale to
millions of vectors, consider `IndexIVFFlat` or `IndexHNSWFlat` for
approximate-but-faster search.
=====================================================================
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from app.core.config import cfg

logger = logging.getLogger("ragdoll.vector_store")

# ── Module-level state ──────────────────────────────────────────────
_index: Optional[faiss.Index] = None
_metadata: List[Dict[str, str]] = []  # [{text, source_file}, …]


def _index_path() -> Path:
    return Path(cfg.INDEX_DIR) / cfg.INDEX_FILE


def _metadata_path() -> Path:
    return Path(cfg.INDEX_DIR) / cfg.METADATA_FILE


# ── Public API ──────────────────────────────────────────────────────

def create_or_load_index(dimension: int) -> faiss.Index:
    """
    Load a persisted FAISS index from disk, or create a fresh one.

    Parameters
    ----------
    dimension : int
        Embedding dimensionality (must match the embedding model).

    Returns
    -------
    faiss.Index
    """
    global _index, _metadata

    idx_path = _index_path()
    meta_path = _metadata_path()

    if idx_path.exists():
        logger.info(f"Loading existing FAISS index from {idx_path}")
        _index = faiss.read_index(str(idx_path))
        if meta_path.exists():
            _metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        logger.info(f"Index loaded — {_index.ntotal} vectors, {len(_metadata)} metadata entries")
    else:
        logger.info(f"Creating new FAISS IndexFlatIP (dim={dimension})")
        # IndexFlatIP = inner-product (cosine sim when vectors are normalised)
        _index = faiss.IndexFlatIP(dimension)
        _metadata = []

    return _index


def add_vectors(
    embeddings: np.ndarray,
    texts: List[str],
    source_file: str = "unknown",
) -> int:
    """
    Add embeddings and their metadata to the index, then persist.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, dim), float32.
    texts : List[str]
        The original text chunks (same order as embeddings).
    source_file : str
        Filename the chunks came from (for provenance tracking).

    Returns
    -------
    int
        Total number of vectors now in the index.
    """
    global _index, _metadata

    if _index is None:
        from app.services.embedder import get_embedding_dimension
        create_or_load_index(get_embedding_dimension())

    logger.info(f"Adding {len(texts)} vectors from '{source_file}'")
    _index.add(embeddings)

    for text in texts:
        _metadata.append({"text": text, "source_file": source_file})

    # Persist to disk
    _save()
    logger.info(f"Index now contains {_index.ntotal} vectors")
    return _index.ntotal


def search(
    query_embedding: np.ndarray,
    top_k: int | None = None,
) -> List[Tuple[str, float, str]]:
    """
    Search the FAISS index for the top-K most similar chunks.

    Parameters
    ----------
    query_embedding : np.ndarray
        Shape (1, dim), float32.
    top_k : int, optional
        Number of results.  Falls back to cfg.TOP_K.

    Returns
    -------
    List[Tuple[str, float, str]]
        Each tuple is (chunk_text, similarity_score, source_file).
    """
    global _index, _metadata

    if _index is None or _index.ntotal == 0:
        logger.warning("Index is empty — returning no results.")
        return []

    k = min(top_k or cfg.TOP_K, _index.ntotal)
    logger.info(f"Searching FAISS index for top {k} results")

    scores, ids = _index.search(query_embedding, k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue  # FAISS returns -1 when there aren't enough results
        meta = _metadata[idx] if idx < len(_metadata) else {"text": "", "source_file": "unknown"}
        results.append((meta["text"], float(score), meta["source_file"]))

    return results


def get_index_stats() -> dict:
    """Return basic statistics about the current index."""
    global _index
    if _index is None:
        return {"loaded": False, "num_vectors": 0}
    return {"loaded": True, "num_vectors": _index.ntotal}


def reload_index() -> None:
    """Force-reload the index from disk (e.g. after external changes)."""
    global _index, _metadata
    _index = None
    _metadata = []
    from app.services.embedder import get_embedding_dimension
    create_or_load_index(get_embedding_dimension())


# ── Internal helpers ────────────────────────────────────────────────

def _save() -> None:
    """Persist the FAISS index and metadata to disk."""
    faiss.write_index(_index, str(_index_path()))
    _metadata_path().write_text(
        json.dumps(_metadata, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.debug("Index and metadata saved to disk.")
