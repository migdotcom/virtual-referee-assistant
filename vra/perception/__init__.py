"""Perception layer (Falcon). Use ``get_perception_client()`` — never import a
concrete backend directly. The factory reads VRA_RUNTIME so the pipeline stays
backend-agnostic."""

from __future__ import annotations

from vra.config import Runtime, settings
from vra.perception.base import PerceptionClient


def get_perception_client() -> PerceptionClient:
    if settings.runtime is Runtime.VERTEX:
        from vra.perception.vertex_client import VertexPerceptionClient

        return VertexPerceptionClient(endpoint=settings.vertex_gemma_endpoint)
    from vra.perception.mlx_client import MLXPerceptionClient

    return MLXPerceptionClient()


__all__ = ["PerceptionClient", "get_perception_client"]
