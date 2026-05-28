"""Foul triggers are cheap heuristics — verify recall behavior precisely."""

from __future__ import annotations

from vra.fouls.out_of_bounds import OutOfBoundsDetector
from vra.fouls.reaping import ReapingDetector
from vra.report.schema import Detection, FoulType


def test_reaping_fires_on_cross_athlete_leg_overlap():
    det = ReapingDetector(overlap_threshold=0.1)
    legs = [
        Detection(label="leg", bbox=[0.0, 0.0, 0.5, 0.5], track_id=0),
        Detection(label="leg", bbox=[0.2, 0.2, 0.7, 0.7], track_id=1),  # overlaps athlete 0
    ]
    cand = det.trigger(legs, frame_index=5, timestamp_s=2.0)
    assert cand is not None
    assert cand.foul_type is FoulType.REAPING
    assert cand.frame_index == 5


def test_reaping_ignores_same_athlete_legs():
    det = ReapingDetector(overlap_threshold=0.1)
    legs = [
        Detection(label="leg", bbox=[0.0, 0.0, 0.5, 0.5], track_id=0),
        Detection(label="leg", bbox=[0.2, 0.2, 0.7, 0.7], track_id=0),  # same athlete
    ]
    assert det.trigger(legs, 0, 0.0) is None


def test_out_of_bounds_fires_outside_mat():
    det = OutOfBoundsDetector(mat_bounds=(0.1, 0.1, 0.9, 0.9))
    outside = [Detection(label="person", bbox=[0.0, 0.0, 0.04, 0.04], track_id=1)]
    cand = det.trigger(outside, 1, 0.5)
    assert cand is not None
    assert cand.foul_type is FoulType.OUT_OF_BOUNDS


def test_out_of_bounds_quiet_inside_mat():
    det = OutOfBoundsDetector(mat_bounds=(0.1, 0.1, 0.9, 0.9))
    inside = [Detection(label="person", bbox=[0.4, 0.4, 0.6, 0.6], track_id=1)]
    assert det.trigger(inside, 0, 0.0) is None
