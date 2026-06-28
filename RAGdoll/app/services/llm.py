"""
=====================================================================
RAGdoll — LLM Service (Ollama)
=====================================================================
Generates answers by calling a local LLM through Ollama's REST API.

Why Ollama?
───────────
Ollama wraps open-weight models (Mistral, Llama 3, Phi-3, Gemma …) in
a simple HTTP API that feels like calling OpenAI — but everything runs
locally.  No API keys, no cloud bills, no data leaving your machine.

Prompt design
─────────────
The RAG prompt follows a strict template:

  1. **System instruction** — tells the model its role and constraints.
  2. **Context**            — the retrieved & reranked chunks.
  3. **Question**           — the user's query.
  4. **Answer rules**       — "only use context", "say I don't know".

Why these rules?
  • "Answer ONLY from the provided context" prevents hallucination.
  • "If the context does not contain the answer, say I don't know"
    avoids fabrication and builds user trust.
  • "Be concise" respects the user's time and token budget.

Temperature
───────────
For RAG/factual tasks, keep temperature low (0.0–0.3).  Higher values
introduce creativity/randomness, which is the opposite of what you
want when the model should be faithfully summarising retrieved text.
=====================================================================
"""

import logging
from typing import List, Tuple

import httpx

from app.core.config import cfg

logger = logging.getLogger("ragdoll.llm")

# ── Prompt template ─────────────────────────────────────────────────
# We use a simple but effective RAG prompt.  The `{context}` and
# `{question}` placeholders are filled at runtime.

SYSTEM_PROMPT = """You are a helpful, accurate assistant. 
Answer the user's question ONLY using the provided context.
If the context does not contain enough information, say "I don't have enough information to answer that question."
Be concise and cite specific parts of the context when possible."""

RAG_PROMPT_TEMPLATE = """Context:
---
{context}
---

Question:
{question}

Instructions:
- Answer ONLY from the context above.
- If the context does not contain the answer, say "I don't know based on the provided documents."
- Keep your answer concise and well-structured.
- Reference which parts of the context support your answer.

Answer:"""


def build_prompt(query: str, chunks: List[Tuple[str, float, str]]) -> str:
    """
    Assemble the RAG prompt from the query and retrieved chunks.

    Each chunk is numbered and tagged with its source file so the LLM
    (and the user) can trace back to the original document.
    """
    context_parts = []
    for i, (text, score, source) in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}: {source}] (relevance: {score:.3f})\n{text}"
        )

    context = "\n\n".join(context_parts)
    return RAG_PROMPT_TEMPLATE.format(context=context, question=query)


async def generate_answer(
    query: str,
    chunks: List[Tuple[str, float, str]],
) -> str:
    """
    Send the RAG prompt to Ollama and return the generated text.

    Parameters
    ----------
    query : str
        The user's question.
    chunks : List[Tuple[str, float, str]]
        (text, score, source_file) tuples from the retriever/reranker.

    Returns
    -------
    str
        The LLM's answer.
    """
    prompt = build_prompt(query, chunks)

    logger.info(
        f"Calling Ollama ({cfg.OLLAMA_MODEL}) with "
        f"{len(chunks)} context chunks…"
    )

    payload = {
        "model": cfg.OLLAMA_MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": cfg.LLM_TEMPERATURE,
            "num_predict": cfg.LLM_MAX_TOKENS,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(
                f"{cfg.OLLAMA_BASE_URL}/api/generate",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        answer = data.get("response", "").strip()
        logger.info(f"LLM responded with {len(answer)} chars.")
        return answer

    except httpx.ConnectError:
        error_msg = (
            "Could not connect to Ollama. "
            f"Make sure Ollama is running at {cfg.OLLAMA_BASE_URL} "
            f"and the '{cfg.OLLAMA_MODEL}' model is pulled."
        )
        logger.error(error_msg)
        return f"⚠️ {error_msg}"

    except httpx.HTTPStatusError as e:
        error_msg = f"Ollama returned an error: {e.response.status_code} — {e.response.text}"
        logger.error(error_msg)
        return f"⚠️ {error_msg}"

    except Exception as e:
        error_msg = f"Unexpected error calling LLM: {e}"
        logger.error(error_msg)
        return f"⚠️ {error_msg}"
