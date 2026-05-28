"""Reasoning layer (Gemma). Use ``get_reasoning_client()`` — the factory reads
VRA_RUNTIME so the pipeline never names a concrete backend."""

from __future__ import annotations

from vra.config import Runtime, settings
from vra.reasoning.base import ReasoningClient


def get_reasoning_client() -> ReasoningClient:
    if settings.runtime is Runtime.VERTEX:
        from vra.reasoning.vertex_client import VertexReasoningClient

        return VertexReasoningClient(endpoint=settings.vertex_gemma_endpoint)
    from vra.reasoning.mlx_client import MLXReasoningClient

    return MLXReasoningClient()


__all__ = ["ReasoningClient", "get_reasoning_client"]
