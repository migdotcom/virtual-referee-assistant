"""Cross-frame identity: assign stable ``track_id``s so the agent can refer to
"Person A" vs "Person B" through entanglement and occlusion.

Greedy IoU matching (adapted from the vendored ``SimpleTracker``). Pure Python +
stdlib — import-safe, unit-testable without any model.
"""

from __future__ import annotations

from vra.report.schema import Detection, TrackedFrame


def iou(a: list[float], b: list[float]) -> float:
    """Intersection-over-union of two [x1,y1,x2,y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class Tracker:
    """Greedy IoU tracker. Tuned for the 2-athlete grappling case but general."""

    def __init__(self, iou_threshold: float = 0.3, max_lost: int = 5) -> None:
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self._tracks: dict[int, dict] = {}  # id -> {bbox, lost}
        self._next_id = 0

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Assign ``track_id`` to each detection (mutates + returns them)."""
        unmatched = list(range(len(detections)))
        # Match existing tracks to detections by best IoU, greedily.
        for tid in sorted(self._tracks):
            best_j, best_iou = -1, self.iou_threshold
            for j in unmatched:
                score = iou(self._tracks[tid]["bbox"], detections[j].bbox)
                if score >= best_iou:
                    best_j, best_iou = j, score
            if best_j >= 0:
                detections[best_j].track_id = tid
                self._tracks[tid] = {"bbox": detections[best_j].bbox, "lost": 0}
                unmatched.remove(best_j)
            else:
                self._tracks[tid]["lost"] += 1

        # New tracks for leftovers.
        for j in unmatched:
            detections[j].track_id = self._next_id
            self._tracks[self._next_id] = {"bbox": detections[j].bbox, "lost": 0}
            self._next_id += 1

        # Retire stale tracks.
        self._tracks = {tid: t for tid, t in self._tracks.items() if t["lost"] <= self.max_lost}
        return detections


def track_frames(frames: list[TrackedFrame], iou_threshold: float = 0.3) -> list[TrackedFrame]:
    """Run a fresh tracker over a sequence of frames in place."""
    tracker = Tracker(iou_threshold=iou_threshold)
    for frame in frames:
        tracker.update(frame.detections)
    return frames
