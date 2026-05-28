"""Foul detectors. A detector turns perception output into a cheap *candidate*
trigger; the reasoning layer then confirms it against the rules."""

from __future__ import annotations

from vra.fouls.base import FoulCandidate, FoulDetector
from vra.fouls.out_of_bounds import OutOfBoundsDetector
from vra.fouls.reaping import ReapingDetector

# Registry so the pipeline / config can select detectors by name.
DETECTORS: dict[str, type[FoulDetector]] = {
    ReapingDetector.foul_label: ReapingDetector,
    OutOfBoundsDetector.foul_label: OutOfBoundsDetector,
}

__all__ = ["FoulCandidate", "FoulDetector", "DETECTORS"]
