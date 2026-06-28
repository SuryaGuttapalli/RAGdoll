"""
=====================================================================
RAGdoll — File Loader Utility
=====================================================================
Responsible for extracting raw text from uploaded files.

Supported formats:
  • .txt  — read as UTF-8 text
  • .pdf  — extract text page-by-page using PyPDF2

Why a separate module?
──────────────────────
Isolating file I/O makes it easy to add new formats (DOCX, HTML, …)
without touching the ingestion endpoint or the chunking logic.
=====================================================================
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger("ragdoll.file_loader")


def load_text_file(file_path: Path) -> str:
    """
    Read a plain-text file and return its contents.

    We explicitly specify UTF-8 and use `errors='replace'` so that
    a single bad byte doesn't crash the entire ingestion pipeline.
    """
    logger.info(f"Loading text file: {file_path.name}")
    return file_path.read_text(encoding="utf-8", errors="replace")


def load_pdf_file(file_path: Path) -> str:
    """
    Extract text from a PDF using PyPDF2.

    Each page's text is joined with double-newlines so downstream
    chunking can treat page boundaries as natural break points.
    """
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        logger.error("PyPDF2 is not installed — cannot read PDFs.")
        raise ImportError(
            "Install PyPDF2 to support PDF ingestion: pip install PyPDF2"
        )

    logger.info(f"Loading PDF file: {file_path.name}")
    reader = PdfReader(str(file_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append(text)
        else:
            logger.warning(f"Page {i + 1} of {file_path.name} yielded no text.")
    return "\n\n".join(pages)


def load_file(file_path: str | Path) -> Optional[str]:
    """
    Dispatch to the correct loader based on file extension.

    Returns the extracted text or None if the format is unsupported.
    """
    path = Path(file_path)

    if not path.exists():
        logger.error(f"File not found: {path}")
        return None

    suffix = path.suffix.lower()

    if suffix == ".txt":
        return load_text_file(path)
    elif suffix == ".pdf":
        return load_pdf_file(path)
    else:
        logger.warning(f"Unsupported file type: {suffix}")
        return None
