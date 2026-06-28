# =====================================================================
# RAGdoll — Dockerfile (multi-stage, CPU-only)
# =====================================================================
# This single Dockerfile is used for BOTH the backend (FastAPI) and
# the frontend (Chainlit).  The CMD is overridden in docker-compose.yml
# to start the appropriate process.
#
# Why multi-service in one image?
# ───────────────────────────────
# Both services share the exact same Python dependencies (sentence-
# transformers, FAISS, etc.).  Building one image avoids downloading
# ~2 GB of ML libraries twice.
# =====================================================================

FROM python:3.11-slim

# ── System deps ─────────────────────────────────────────────────────
# build-essential is needed for some Python packages with C extensions.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ───────────────────────────────────────────────
WORKDIR /ragdoll

# ── Install Python deps first (layer caching) ──────────────────────
# By copying only requirements.txt first, Docker can cache this layer
# as long as dependencies don't change — even if source code does.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application code ──────────────────────────────────────────
COPY . .

# ── Create data and index directories ──────────────────────────────
RUN mkdir -p /ragdoll/data /ragdoll/index

# ── Expose ports ────────────────────────────────────────────────────
# 8000 = FastAPI, 8501 = Chainlit
EXPOSE 8000 8501

# ── Default command (overridden by docker-compose) ──────────────────
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
