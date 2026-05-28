"""Domain model for the whole pipeline.

These types are the contract between every layer:
  perception -> Detection / TrackedFrame
  knowledge  -> RuleCitation
  reasoning  -> FoulDraft
  HITL       -> ValidatedCall  (what gets distributed)

Pydantic gives us validation + JSON (de)serialization for free, which is exactly
the wire format for Pub/Sub and the HITL API.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


class FoulType(str, Enum):
    REAPING = "reaping"  # flagship; gated by the Phase 0 perception spike
    OUT_OF_BOUNDS = "out_of_bounds"  # safe fallback foul


# ── Perception ────────────────────────────────────────────────────────────────


class Detection(BaseModel):
    """One Falcon detection. Bbox is pixel-space [x1, y1, x2, y2]."""

    label: str
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    # Mask carried out-of-band (numpy arrays don't belong in the wire schema);
    # we keep an optional RLE string for serializable persistence.
    mask_rle: str | None = None
    track_id: int | None = None  # stable identity across frames ("Person A"/"B")


class TrackedFrame(BaseModel):
    """A single analysed frame with stable identities."""

    index: int
    timestamp_s: float
    detections: list[Detection] = Field(default_factory=list)


# ── Knowledge / RAG ─────────────────────────────────────────────────────────


class RuleCitation(BaseModel):
    """A retrieved rulebook passage backing a call."""

    rule_id: str  # e.g. "6.2" or "5.3" — best-effort parsed from the text
    title: str
    text: str  # the quoted passage
    source: str  # which PDF it came from
    score: float = Field(ge=0.0, le=1.0)  # retrieval similarity


# ── Reasoning output ──────────────────────────────────────────────────────────


class FoulDraft(BaseModel):
    """The AI's drafted call BEFORE a human signs off (Phase B output)."""

    foul_type: FoulType
    frame_index: int
    timestamp_s: float
    offender_track_id: int | None = None  # who committed it (Person A/B)
    limb_state: str  # precise text, e.g. "Left heel turned inward across the hip line"
    rationale: str  # Gemma's reasoning, grounded in the citations
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[RuleCitation] = Field(default_factory=list)
    annotated_image_path: str | None = None  # the evidence snapshot on disk
    detections: list[Detection] = Field(default_factory=list)


# ── HITL output (the distributed artifact) ────────────────────────────────────


class Verdict(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    AMENDED = "amended"  # ref kept the call but corrected details


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ValidatedCall(BaseModel):
    """Post-HITL artifact — the ONLY thing that hits the event bus (Phase C)."""

    draft: FoulDraft
    verdict: Verdict
    ref_id: str
    ref_signature: str  # digital stamp of the approving official
    ref_note: str | None = None  # optional text/voice correction
    validated_at: datetime = Field(default_factory=_utcnow)

    @property
    def is_actionable(self) -> bool:
        """Only approved/amended calls should be distributed downstream."""
        return self.verdict in (Verdict.APPROVED, Verdict.AMENDED)
