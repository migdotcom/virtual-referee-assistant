"""Out-of-bounds / fleeing the mat — the safe fallback foul.

Fully perceivable from segmentation alone (no pose needed): if an athlete's
bounding box centre crosses the mat boundary, flag it. This is our guaranteed-
shippable v1 target if the reaping perception spike comes back no-go.
"""

from __future__ import annotations

from vra.fouls.base import FoulCandidate, FoulDetector
from vra.report.schema import Detection, FoulType


class OutOfBoundsDetector(FoulDetector):
    foul_label = "out_of_bounds"
    foul_type = FoulType.OUT_OF_BOUNDS
    perception_query = "person"

    def __init__(self, mat_bounds: tuple[float, float, float, float] | None = None) -> None:
        # Normalized [x1, y1, x2, y2] of the legal mat area within the frame.
        # Defaults to a centred 90% box; calibrate per camera in real use.
        self.mat_bounds = mat_bounds or (0.05, 0.05, 0.95, 0.95)

    def trigger(
        self, detections: list[Detection], frame_index: int, timestamp_s: float
    ) -> FoulCandidate | None:
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            # Centre in normalized coords requires frame size; here bbox is pixel
            # space, so callers pass normalized detections or we compare ratios.
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            bx1, by1, bx2, by2 = self.mat_bounds
            if not (bx1 <= _frac(cx) <= bx2 and by1 <= _frac(cy) <= by2):
                return FoulCandidate(
                    foul_type=self.foul_type,
                    frame_index=frame_index,
                    timestamp_s=timestamp_s,
                    offender_track_id=det.track_id,
                    focus_query="person near the mat edge",
                    note="athlete centre crossed the mat boundary",
                )
        return None


def _frac(v: float) -> float:
    """Best-effort: if already 0-1 leave it; if pixel-space, this is a no-op the
    caller should have normalized. Kept explicit so the assumption is visible."""
    return v
