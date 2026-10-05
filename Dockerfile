FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.11 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Baked into the image so ingestion and retrieval never download at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY src ./src
COPY scripts ./scripts
COPY dashboard ./dashboard
COPY data ./data
COPY models.yaml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev
