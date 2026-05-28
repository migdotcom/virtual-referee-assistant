"""Foul-detector interface.

The split is deliberate (SpaceX "best part is no part" applied to compute):
- ``trigger()`` is a CHEAP geometric heuristic over perception output. It runs on
  every frame and only flags *candidates* — it must be permissive (high recall).
- The expensive multimodal reasoning + RAG confirmation runs ONLY on candidates,
  in the pipeline. So we never pay for Gemma on frames that can't possibly foul.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from vra.report.schema import Detection, FoulType


@dataclass
class FoulCandidate:
    """A cheap, pre-reasoning hint that a foul *might* be present in a frame."""

    foul_type: FoulType
    frame_index: int
    timestamp_s: float
    offender_track_id: int | None
    # What perception query the reasoning step should zoom in on.
    focus_query: str
    note: str = ""


class FoulDetector(ABC):
    foul_label: str = ""
    foul_type: FoulType
    # The perception query this detector needs run on each frame.
    perception_query: str = "person"

    @abstractmethod
    def trigger(
        self, detections: list[Detection], frame_index: int, timestamp_s: float
    ) -> FoulCandidate | None:
        """Return a candidate if the cheap heuristic fires, else None."""
        raise NotImplementedError
