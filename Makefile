.PHONY: help install install-local install-cloud lint fmt test ingest-rules spike hitl clean image tf-init tf-plan tf-apply tf-destroy deploy

# Override per account: make image PROJECT=other-project REGION=us-central1
PROJECT ?= data-driven-eng-dev
REGION  ?= us-central1
REPO    ?= vra

help:
	@echo "Virtual Referee Assistant — make targets"
	@echo "  install        Base deps + dev tooling (uv)"
	@echo "  install-local  + Apple-Silicon runtime (MLX, Falcon)"
	@echo "  install-cloud  + GCP (Vertex, Pub/Sub, Storage)"
	@echo "  lint / fmt     ruff check / ruff format"
	@echo "  test           pytest"
	@echo "  ingest-rules   Build the IBJJF rule index for RAG"
	@echo "  spike          Phase 0 perception go/no-go (needs a clip in data/clips/)"
	@echo "  hitl           Run the ref-tablet HITL server locally"
	@echo "  --- deploy ---"
	@echo "  image          Cloud Build the image -> Artifact Registry"
	@echo "  tf-init/plan/apply/destroy   Terraform infra in infra/"
	@echo "  deploy         tf-apply with the freshly built image (HITL on Cloud Run)"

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

# --- Deploy / IaC ---

image:
	gcloud builds submit --project $(PROJECT) --config cloudbuild.yaml \
		--substitutions=_REGION=$(REGION),_REPO=$(REPO),_IMAGE=vra,_DOCKERFILE=Dockerfile,_TAG=latest .

pipeline-image:
	gcloud builds submit --project $(PROJECT) --config cloudbuild.yaml \
		--substitutions=_REGION=$(REGION),_REPO=$(REPO),_IMAGE=vra-pipeline,_DOCKERFILE=Dockerfile.pipeline,_TAG=latest .

tf-init:
	cd infra && terraform init

tf-plan:
	cd infra && terraform plan -var project_id=$(PROJECT) -var region=$(REGION)

tf-apply:
	cd infra && terraform apply -var project_id=$(PROJECT) -var region=$(REGION)

tf-destroy:
	cd infra && terraform destroy -var project_id=$(PROJECT) -var region=$(REGION)

deploy:
	cd infra && terraform apply -auto-approve \
		-var project_id=$(PROJECT) -var region=$(REGION) \
		-var deploy_cloud_run=true \
		-var image=$(REGION)-docker.pkg.dev/$(PROJECT)/$(REPO)/vra:latest
