# Northstar support assistant: FastAPI service + web UI.
#
#   docker build -t northstar-assistant .
#   docker run --rm -p 8000:8000 northstar-assistant
#   docker run --rm -p 8000:8000 --env-file .env northstar-assistant   # LLM mode
#
# Then open http://localhost:8000.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache \
    PIP_NO_CACHE_DIR=1

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies from the lock file, but with CPU-only PyTorch: the lock pins the
# CUDA build for Linux, which would add several GB of GPU libraries that this
# CPU-only service never uses.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project \
      | grep -vE '^(torch|triton|nvidia-|cuda-)' > /tmp/requirements.txt \
 && uv pip install --system --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 \
 && uv pip install --system -r /tmp/requirements.txt

COPY src ./src
COPY data/knowledge_base ./data/knowledge_base

# Download the pinned embedding model at build time so the container starts
# without network access to Hugging Face.
RUN python -c "from src.config import Settings; from src.index import SentenceTransformerEmbedder as E; s = Settings.from_env(); E(s.embedding_model, s.embedding_revision)"

RUN useradd --create-home appuser && mkdir -p /app/storage && chown appuser /app/storage
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

# The index is built from data/knowledge_base on first start (a few seconds).
CMD ["python", "-m", "src.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
