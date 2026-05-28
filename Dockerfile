# Virtual Referee Assistant — runtime image.
#
# Slim, non-root, uv-managed. Installs the `cloud` + `hitl` extras only:
#   - cloud  → Vertex (Gemini reasoning + embeddings), Pub/Sub, Storage, opencv
#   - hitl   → FastAPI ref console
# Deliberately NOT installed: `rag` (we use Vertex embeddings, so no torch),
# `local` (MLX is Apple-only), and Falcon (wired in a later, GPU-aware image).
#
# third_party/ is excluded via .dockerignore — the shippable artifact must
# contain none of the unlicensed fork glue.

FROM python:3.12-slim AS build
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app

# Dependency layer (cached unless pyproject/lock change).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra cloud --extra hitl

# Application layer.
COPY vra ./vra
RUN uv sync --frozen --no-dev --extra cloud --extra hitl


FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    VRA_RUNTIME=vertex \
    VRA_EMBEDDING_BACKEND=vertex
# libglib2.0-0 is the one shared lib opencv-python-headless needs at import.
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=build --chown=app:app /app /app
USER app

EXPOSE 8080
# Cloud Run injects $PORT; default to 8080 locally. Serves the HITL ref console.
CMD ["sh", "-c", "uvicorn vra.hitl.server:app --host 0.0.0.0 --port ${PORT:-8080}"]
