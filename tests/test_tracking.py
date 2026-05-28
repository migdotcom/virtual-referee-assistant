"""IoU tracker — stable identities are the basis for 'Person A vs B'."""

from __future__ import annotations

from vra.perception.tracking import Tracker, iou
from vra.report.schema import Detection


def test_iou_basic():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert 0 < iou([0, 0, 10, 10], [5, 5, 15, 15]) < 1


def test_identity_is_stable_across_frames():
    tracker = Tracker(iou_threshold=0.3)
    # Two athletes; each drifts slightly between frames.
    f1 = [
        Detection(label="person", bbox=[0, 0, 10, 20]),
        Detection(label="person", bbox=[50, 0, 60, 20]),
    ]
    tracker.update(f1)
    a_id, b_id = f1[0].track_id, f1[1].track_id
    assert a_id != b_id

    f2 = [
        Detection(label="person", bbox=[1, 1, 11, 21]),
        Detection(label="person", bbox=[51, 1, 61, 21]),
    ]
    tracker.update(f2)
    assert f2[0].track_id == a_id  # athlete A kept identity
    assert f2[1].track_id == b_id  # athlete B kept identity


def test_new_track_for_unmatched():
    tracker = Tracker()
    f1 = [Detection(label="person", bbox=[0, 0, 10, 10])]
    tracker.update(f1)
    f2 = [Detection(label="person", bbox=[100, 100, 110, 110])]  # far away → new id
    tracker.update(f2)
    assert f2[0].track_id != f1[0].track_id
