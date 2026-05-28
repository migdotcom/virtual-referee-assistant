"""Perception layer (Falcon). Use ``get_perception_client()`` — never import a
concrete backend directly. The factory reads VRA_RUNTIME so the pipeline stays
backend-agnostic. CLOUD → torch Falcon (in-container); LOCAL → MLX Falcon."""

from __future__ import annotations

from vra.config import Runtime, settings
from vra.perception.base import PerceptionClient


def get_perception_client() -> PerceptionClient:
    if settings.runtime is Runtime.CLOUD:
        from vra.perception.torch_client import TorchPerceptionClient

        return TorchPerceptionClient()
    from vra.perception.mlx_client import MLXPerceptionClient

    return MLXPerceptionClient()


__all__ = ["PerceptionClient", "get_perception_client"]
