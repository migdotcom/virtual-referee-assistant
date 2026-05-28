"""Assemble the evidence package: parse the reasoning output + write the
annotated snapshot, producing a ``FoulDraft``."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from vra.config import settings
from vra.fouls.base import FoulCandidate
from vra.report.annotate import annotate
from vra.report.schema import Detection, FoulDraft, RuleCitation

if TYPE_CHECKING:
    from PIL.Image import Image

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_reasoning(raw: str) -> dict:
    """Pull the JSON envelope out of Gemma's response, tolerating stray prose."""
    m = _JSON_BLOCK.search(raw)
    if not m:
        return {"is_foul": False, "limb_state": "", "rationale": raw.strip(), "confidence": 0.0}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"is_foul": False, "limb_state": "", "rationale": raw.strip(), "confidence": 0.0}


def build_draft(
    *,
    image: Image,
    candidate: FoulCandidate,
    detections: list[Detection],
    reasoning_raw: str,
    citations: list[RuleCitation],
    outputs_dir: Path | None = None,
) -> FoulDraft:
    """Turn raw reasoning + perception into the structured draft artifact."""
    parsed = parse_reasoning(reasoning_raw)
    outputs_dir = outputs_dir or settings.outputs_dir
    outputs_dir.mkdir(parents=True, exist_ok=True)

    caption = f"{candidate.foul_type.value} @ {candidate.timestamp_s:.1f}s"
    annotated = annotate(image, detections, candidate.offender_track_id, caption)
    img_path = outputs_dir / f"draft_f{candidate.frame_index}_{candidate.foul_type.value}.png"
    annotated.save(img_path)

    return FoulDraft(
        foul_type=candidate.foul_type,
        frame_index=candidate.frame_index,
        timestamp_s=candidate.timestamp_s,
        offender_track_id=candidate.offender_track_id,
        limb_state=parsed.get("limb_state", ""),
        rationale=parsed.get("rationale", ""),
        confidence=float(parsed.get("confidence", 0.0) or 0.0),
        citations=citations,
        annotated_image_path=str(img_path),
        detections=detections,
    )
