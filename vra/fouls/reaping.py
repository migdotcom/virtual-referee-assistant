"""Reaping (knee reaping / illegal leg entanglement) — the flagship foul.

⚠️ GATED BY THE PHASE 0 SPIKE. Reaping is about the angle of the heel/knee
relative to the opponent's hip and the centre line — joint geometry that Falcon's
segmentation may NOT expose. The trigger here is intentionally permissive: it
fires whenever legs are densely entangled (overlapping leg detections), handing
off to the reasoning layer to make the actual judgement. If the spike shows Gemma
can't resolve the geometry from masks+frame, we add a pose model upstream of this
detector (and only then).
"""

from __future__ import annotations

from vra.fouls.base import FoulCandidate, FoulDetector
from vra.perception.tracking import iou
from vra.report.schema import Detection, FoulType


class ReapingDetector(FoulDetector):
    foul_label = "reaping"
    foul_type = FoulType.REAPING
    perception_query = "leg"

    def __init__(self, overlap_threshold: float = 0.15) -> None:
        # How much two athletes' leg boxes must overlap to count as "entangled".
        self.overlap_threshold = overlap_threshold

    def trigger(
        self, detections: list[Detection], frame_index: int, timestamp_s: float
    ) -> FoulCandidate | None:
        legs = [d for d in detections if "leg" in d.label.lower()]
        # Look for legs from two different athletes overlapping.
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                a, b = legs[i], legs[j]
                if a.track_id is not None and a.track_id == b.track_id:
                    continue  # same athlete's own legs
                if iou(a.bbox, b.bbox) >= self.overlap_threshold:
                    return FoulCandidate(
                        foul_type=self.foul_type,
                        frame_index=frame_index,
                        timestamp_s=timestamp_s,
                        offender_track_id=a.track_id,
                        focus_query="entangled legs and knee position",
                        note="leg entanglement detected — needs geometry confirmation",
                    )
        return None
