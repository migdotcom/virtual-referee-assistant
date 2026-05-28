"""Cloud Gemma backend (GCP Vertex AI). Phase 5 — stubbed; interface fixed."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vra.reasoning.base import ReasoningClient

if TYPE_CHECKING:
    from PIL.Image import Image


class VertexReasoningClient(ReasoningClient):
    def __init__(self, endpoint: str | None = None) -> None:
        self.endpoint = endpoint

    def reason(self, image: Image, prompt: str, max_tokens: int = 512) -> str:
        raise NotImplementedError(
            "Vertex reasoning is Phase 5. Run with VRA_RUNTIME=local for now."
        )
