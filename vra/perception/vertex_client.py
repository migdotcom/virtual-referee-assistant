"""Cloud Falcon Perception backend (GCP Vertex AI).

Phase 5. Stubbed deliberately: we don't stand up a Vertex endpoint until the
local thread is proven (KISS — don't build the part before it's needed). The
interface is fixed, so wiring this later does not touch the pipeline.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vra.perception.base import PerceptionClient
from vra.report.schema import Detection

if TYPE_CHECKING:
    from PIL.Image import Image


class VertexPerceptionClient(PerceptionClient):
    def __init__(self, endpoint: str | None = None) -> None:
        self.endpoint = endpoint

    def detect(self, image: Image, query: str, task: str = "segmentation") -> list[Detection]:
        raise NotImplementedError(
            "Vertex perception is Phase 5. Run with VRA_RUNTIME=local for now."
        )
