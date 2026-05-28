.PHONY: help install install-local install-cloud lint fmt test ingest-rules spike hitl clean

help:
	@echo "Virtual Referee Assistant — make targets"
	@echo "  install        Base deps + dev tooling (uv)"
	@echo "  install-local  + Apple-Silicon runtime (MLX, Falcon)"
	@echo "  install-cloud  + GCP (Vertex, Pub/Sub, Storage)"
	@echo "  lint / fmt     ruff check / ruff format"
	@echo "  test           pytest"
	@echo "  ingest-rules   Build the IBJJF rule index for RAG"
	@echo "  spike          Phase 0 perception go/no-go (needs a clip in data/clips/)"
	@echo "  hitl           Run the ref-tablet HITL server"

install:
	uv sync --extra dev --extra rag --extra hitl

install-local:
	uv sync --extra dev --extra rag --extra hitl --extra local

# Falcon Perception is kept out of the lockfile (upstream pins a CUDA-only torch).
# Run this on the Apple Silicon inference box, after `install-local`.
install-falcon:
	uv pip install "falcon-perception[mlx] @ git+https://github.com/tiiuae/falcon-perception.git"

install-cloud:
	uv sync --extra dev --extra rag --extra hitl --extra cloud

lint:
	uv run ruff check .

fmt:
	uv run ruff format .

test:
	uv run pytest

ingest-rules:
	uv run python scripts/ingest_rules.py

spike:
	uv run python spikes/spike_perception.py

hitl:
	uv run uvicorn vra.hitl.server:app --reload --port 8080

clean:
	rm -rf outputs/ step_outputs/ .pytest_cache/ .coverage htmlcov/
