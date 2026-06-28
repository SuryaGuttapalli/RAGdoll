"""
=====================================================================
RAGdoll — Chainlit Chat UI
=====================================================================
A conversational frontend that connects to the FastAPI backend.

Features:
  • File upload → calls /ingest
  • Chat messages → calls /query
  • Displays retrieved source chunks
  • Maintains chat history within the session
  • Loading indicators during API calls

Running:
  chainlit run ui/app.py --port 8501
=====================================================================
"""

import os
import chainlit as cl
import httpx

# ── Configuration ───────────────────────────────────────────────────
# The API URL defaults to the Docker Compose service name.
# Override with the RAGDOLL_API_URL environment variable.
API_URL = os.getenv("RAGDOLL_API_URL", "http://backend:8000")

# Timeout for API calls (seconds) — LLM generation can be slow.
API_TIMEOUT = 120.0


# ── Startup message ────────────────────────────────────────────────

@cl.on_chat_start
async def on_chat_start():
    """
    Called once when a new chat session begins.
    Sends a welcome message and sets up session state.
    """
    # Store chat history in the session
    cl.user_session.set("history", [])

    welcome = (
        "# 🧸 RAGdoll\n\n"
        "Welcome to RAGdoll — your local Retrieval-Augmented Generation assistant.\n\n"
        "**How to use:**\n"
        "1. 📎 **Upload a document** (PDF or TXT) using the attachment button below.\n"
        "2. 💬 **Ask a question** about the uploaded document(s).\n\n"
        "I'll retrieve the most relevant passages and generate a grounded answer.\n\n"
        "---\n"
        "*Powered by sentence-transformers, FAISS, and Ollama.*"
    )
    await cl.Message(content=welcome).send()

    # Check backend health
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{API_URL}/health")
            data = resp.json()
            vectors = data.get("num_vectors", 0)
            if vectors > 0:
                await cl.Message(
                    content=f"✅ Backend connected. **{vectors}** vectors in index."
                ).send()
            else:
                await cl.Message(
                    content="✅ Backend connected. No documents ingested yet — upload one to get started!"
                ).send()
    except Exception:
        await cl.Message(
            content="⚠️ Could not reach the backend API. Make sure it's running."
        ).send()


# ── File upload handling ────────────────────────────────────────────

@cl.on_message
async def on_message(message: cl.Message):
    """
    Handle incoming messages.

    If files are attached, ingest them first, then process the text
    query (if any).
    """
    history = cl.user_session.get("history", [])

    # ── Handle file uploads ─────────────────────────────────────────
    if message.elements:
        for element in message.elements:
            if hasattr(element, "path") and element.path:
                await _ingest_file(element)

    # ── Handle text query ───────────────────────────────────────────
    query_text = message.content.strip()
    if not query_text:
        return  # File-only message, no question

    # Add to history
    history.append({"role": "user", "content": query_text})

    # Show thinking indicator
    msg = cl.Message(content="")
    await msg.send()

    try:
        async with httpx.AsyncClient(timeout=API_TIMEOUT) as client:
            resp = await client.post(
                f"{API_URL}/query",
                json={"query": query_text},
            )

            if resp.status_code != 200:
                error_detail = resp.json().get("detail", resp.text)
                msg.content = f"⚠️ **Error:** {error_detail}"
                await msg.update()
                return

            data = resp.json()

        answer = data.get("answer", "No answer received.")
        sources = data.get("sources", [])

        # ── Format the response ─────────────────────────────────────
        response_parts = [answer]

        if sources:
            response_parts.append("\n\n---\n### 📚 Sources")
            for i, src in enumerate(sources, 1):
                source_file = src.get("source_file", "unknown")
                score = src.get("score", 0)
                text_preview = src.get("text", "")[:200]
                response_parts.append(
                    f"\n**[{i}] {source_file}** (score: {score:.3f})\n"
                    f"> {text_preview}…"
                )

        msg.content = "\n".join(response_parts)
        await msg.update()

        # Add to history
        history.append({"role": "assistant", "content": answer})
        cl.user_session.set("history", history)

    except httpx.ConnectError:
        msg.content = (
            "⚠️ Could not connect to the RAGdoll backend.\n\n"
            f"Tried: `{API_URL}/query`\n\n"
            "Make sure the backend is running."
        )
        await msg.update()
    except Exception as e:
        msg.content = f"⚠️ An unexpected error occurred: `{e}`"
        await msg.update()


# ── Ingest helper ───────────────────────────────────────────────────

async def _ingest_file(element):
    """Upload a file to the /ingest endpoint."""
    filename = getattr(element, "name", "uploaded_file")
    file_path = element.path

    status_msg = cl.Message(content=f"📤 Uploading **{filename}**…")
    await status_msg.send()

    try:
        async with httpx.AsyncClient(timeout=API_TIMEOUT) as client:
            with open(file_path, "rb") as f:
                resp = await client.post(
                    f"{API_URL}/ingest",
                    files={"file": (filename, f)},
                )

            if resp.status_code == 200:
                data = resp.json()
                status_msg.content = (
                    f"✅ **{filename}** ingested successfully!\n"
                    f"- Chunks created: **{data.get('num_chunks', '?')}**\n"
                    f"- {data.get('message', '')}"
                )
            else:
                error = resp.json().get("detail", resp.text)
                status_msg.content = f"❌ Failed to ingest **{filename}**: {error}"

    except Exception as e:
        status_msg.content = f"❌ Error uploading **{filename}**: `{e}`"

    await status_msg.update()
