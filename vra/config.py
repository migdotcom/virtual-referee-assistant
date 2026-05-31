"""Single source of truth for runtime configuration.

All knobs are env-driven (prefix ``VRA_``) and read from a local ``.env`` via
pydantic-settings. Importing this module is side-effect free beyond reading env.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Runtime(str, Enum):
    """Which model backends the pipeline talks to.

    LOCAL → MLX Falcon + MLX Gemma (Apple Silicon only; dev on a Mac).
    CLOUD → torch Falcon in-container + Gemini via Vertex (the deployable product).
    """

    LOCAL = "local"
    CLOUD = "cloud"


class EmbeddingBackend(str, Enum):
    LOCAL = "local"  # sentence-transformers
    VERTEX = "vertex"  # Vertex text-embedding


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="VRA_", extra="ignore", case_sensitive=False
    )

    # --- runtime seam ---
    runtime: Runtime = Runtime.LOCAL

    # --- GCP (already provisioned; do not create new infra) ---
    gcp_project: str = "data-driven-eng-dev"
    gcp_region: str = "us-central1"

    # --- models ---
    falcon_model_id: str = "tiiuae/Falcon-Perception"
    # Reasoning: managed Gemini via Vertex (CLOUD runtime). Pro + thinking is what
    # actually resolves foul geometry (e.g. reaping's "foot beyond the body midline");
    # flash-without-thinking confidently clears real fouls. See ROADMAP.
    gemini_model: str = "gemini-2.5-pro"
    # Dynamic thinking (-1) lets the model reason about limb geometry before the
    # verdict; 0 disables it. The earlier truncation bug was a token-budget issue
    # (thinking shared a 512 cap), not a reason to disable thinking — so we keep it
    # on and give the output room below.
    gemini_thinking_budget: int = -1
    gemini_max_output_tokens: int = 4096
    # Reasoning: MLX Gemma (LOCAL runtime only).
    gemma_model_id: str = "mlx-community/gemma-4-e4b-it-8bit"
    # Falcon torch execution (CLOUD runtime). CPU-first; bump to "cuda"/"bfloat16"
    # + compile=True when Falcon is promoted to a GPU host.
    falcon_device: str = "cpu"
    falcon_dtype: str = "float32"
    falcon_compile: bool = False

    # --- distribution / storage ---
    pubsub_topic: str = "vra-validated-calls"
    gcs_bucket: str = "data-driven-eng-dev-vra"

    # --- RAG ---
    embedding_backend: EmbeddingBackend = EmbeddingBackend.LOCAL
    vertex_embedding_model: str = "text-embedding-005"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- paths ---
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    rules_dir: Path = Field(default=PROJECT_ROOT / "data" / "rules")
    clips_dir: Path = Field(default=PROJECT_ROOT / "data" / "clips")
    index_dir: Path = Field(default=PROJECT_ROOT / "data" / "rule_index")
    outputs_dir: Path = Field(default=PROJECT_ROOT / "outputs")


settings = Settings()
"""Process-wide settings singleton. Import this, don't re-instantiate."""
