"""Schema is the wire contract — pin its behavior."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vra.report.schema import (
    Detection,
    FoulDraft,
    FoulType,
    ValidatedCall,
    Verdict,
)


def _draft() -> FoulDraft:
    return FoulDraft(
        foul_type=FoulType.REAPING,
        frame_index=10,
        timestamp_s=3.3,
        offender_track_id=0,
        limb_state="Left heel turned inward across the hip line",
        rationale="Heel crosses the centre line; matches reaping definition.",
        confidence=0.82,
        detections=[Detection(label="leg", bbox=[1, 2, 3, 4])],
    )


def test_confidence_must_be_unit_interval():
    with pytest.raises(ValidationError):
        FoulDraft(
            foul_type=FoulType.REAPING,
            frame_index=0,
            timestamp_s=0.0,
            limb_state="",
            rationale="",
            confidence=1.5,
        )


def test_bbox_requires_four_values():
    with pytest.raises(ValidationError):
        Detection(label="leg", bbox=[1, 2, 3])


def test_validated_call_actionability():
    draft = _draft()
    approved = ValidatedCall(draft=draft, verdict=Verdict.APPROVED, ref_id="r1", ref_signature="MD")
    rejected = ValidatedCall(draft=draft, verdict=Verdict.REJECTED, ref_id="r1", ref_signature="MD")
    amended = ValidatedCall(draft=draft, verdict=Verdict.AMENDED, ref_id="r1", ref_signature="MD")
    assert approved.is_actionable
    assert amended.is_actionable
    assert not rejected.is_actionable


def test_round_trips_through_json():
    """Pub/Sub serializes via JSON — must survive a round trip."""
    call = ValidatedCall(draft=_draft(), verdict=Verdict.APPROVED, ref_id="r1", ref_signature="MD")
    restored = ValidatedCall.model_validate_json(call.model_dump_json())
    assert restored.draft.foul_type is FoulType.REAPING
    assert restored.draft.confidence == pytest.approx(0.82)
