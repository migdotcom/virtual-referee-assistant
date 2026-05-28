"""Perception interface. The pipeline depends only on this ABC, never on a
concrete backend — that's the runtime seam (local MLX ↔ Vertex)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid importing Pillow at type-check only sites
    from PIL.Image import Image

from vra.report.schema import Detection


class PerceptionClient(ABC):
    """Open-vocabulary detection/segmentation over a single frame."""

    @abstractmethod
    def detect(self, image: Image, query: str, task: str = "segmentation") -> list[Detection]:
        """Return detections matching ``query`` (e.g. "person", "leg").

        ``task`` is "segmentation" (masks) or "detection" (boxes only).
        """
        raise NotImplementedError
