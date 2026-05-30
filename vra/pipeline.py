"""The agentic loop, end to end.

    clip → frames → perception (Falcon) → tracking (Person A/B)
         → cheap foul trigger → [only on a candidate:] RAG + reasoning (Gemma)
         → FoulDraft → push to HITL → (ref approves) → Pub/Sub → consumers

This module is the only place the layers meet. It speaks only to the interfaces
(``PerceptionClient`` / ``ReasoningClient``) and the foul registry, so the same
code runs local (MLX) or cloud (Vertex) by flipping VRA_RUNTIME.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from vra.config import settings
from vra.fouls import DETECTORS
from vra.fouls.base import FoulCandidate
from vra.perception import get_perception_client
from vra.perception.tracking import Tracker
from vra.reasoning import get_reasoning_client
from vra.reasoning.prompts import judge_foul_prompt
from vra.report.build import build_draft
from vra.report.schema import FoulDraft, RuleCitation

if TYPE_CHECKING:
    from PIL.Image import Image


def iter_frames(clip_path: Path, sample_fps: float = 2.0) -> Iterator[tuple[int, float, Image]]:
    """Yield (frame_index, timestamp_s, PIL.Image), sampled at ``sample_fps``.

    Lazy cv2 import (opencv lives in the local/cloud extras) keeps the package
    import-safe in CI.
    """
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open clip: {clip_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(native_fps / sample_fps)))
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield idx, idx / native_fps, Image.fromarray(rgb)
            idx += 1
    finally:
        cap.release()


def _retrieve_safe(foul_label: str, k: int = 3) -> list[RuleCitation]:
    """Retrieve rule citations; degrade gracefully if the index isn't built yet."""
    try:
        from vra.knowledge.retrieve import RuleRetriever

        return RuleRetriever().retrieve(f"{foul_label} foul rule", k=k)
    except (FileNotFoundError, ImportError) as exc:
        print(f"⚠️ RAG unavailable ({exc}); proceeding without citations. Run `make ingest-rules`.")
        return []


def analyze_clip(
    clip_path: Path,
    foul_label: str = "reaping",
    *,
    sample_fps: float = 2.0,
    min_confidence: float = 0.5,
    push_to_hitl: bool = True,
) -> list[FoulDraft]:
    """Run the full thread over one clip for one foul; return the drafted calls."""
    if foul_label not in DETECTORS:
        raise ValueError(f"unknown foul '{foul_label}'. Known: {list(DETECTORS)}")

    perception = get_perception_client()
    reasoning = get_reasoning_client()
    detector = DETECTORS[foul_label]()
    tracker = Tracker()
    citations = _retrieve_safe(foul_label)

    drafts: list[FoulDraft] = []
    for idx, ts, frame in iter_frames(clip_path, sample_fps=sample_fps):
        detections = tracker.update(perception.detect(frame, detector.perception_query))
        candidate = detector.trigger(detections, idx, ts)
        if candidate is None:
            continue  # cheap path: no expensive reasoning on non-candidate frames

        raw = reasoning.reason(frame, judge_foul_prompt(foul_label, citations))
        draft = build_draft(
            image=frame,
            candidate=candidate,
            detections=detections,
            reasoning_raw=raw,
            citations=citations,
        )
        if draft.confidence < min_confidence:
            continue

        drafts.append(draft)
        if push_to_hitl:
            from vra.hitl.server import register_draft

            register_draft(f"{clip_path.stem}-{idx}", draft)
            print(f"📋 drafted {foul_label} @ {ts:.1f}s ({draft.confidence:.0%}) → HITL")
    return drafts


def analyze_image(
    image_path: Path,
    foul_label: str = "reaping",
    *,
    reasoning_max_tokens: int = 768,
) -> FoulDraft:
    """Run perception + reasoning on a SINGLE still image — no video, no trigger.

    The simplest proof of the core loop: Falcon segments, Gemini judges against the
    rules, we get one annotated `FoulDraft`. Always returns a draft (we *want* the
    verdict on this still, whatever the confidence).
    """
    from PIL import Image

    if foul_label not in DETECTORS:
        raise ValueError(f"unknown foul '{foul_label}'. Known: {list(DETECTORS)}")

    perception = get_perception_client()
    reasoning = get_reasoning_client()
    detector = DETECTORS[foul_label]()
    citations = _retrieve_safe(foul_label)

    img = Image.open(image_path).convert("RGB")
    detections = perception.detect(img, detector.perception_query)
    candidate = FoulCandidate(
        foul_type=detector.foul_type,
        frame_index=0,
        timestamp_s=0.0,
        offender_track_id=detections[0].track_id if detections else None,
        focus_query=detector.perception_query,
        note="single-image analysis",
    )
    raw = reasoning.reason(
        img, judge_foul_prompt(foul_label, citations), max_tokens=reasoning_max_tokens
    )
    return build_draft(
        image=img,
        candidate=candidate,
        detections=detections,
        reasoning_raw=raw,
        citations=citations,
    )


def main() -> None:  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description="Analyze a clip for a foul.")
    parser.add_argument("clip", type=Path, help="path to a video clip")
    parser.add_argument("--foul", default="reaping", choices=list(DETECTORS))
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    args = parser.parse_args()

    drafts = analyze_clip(
        args.clip, args.foul, sample_fps=args.fps, min_confidence=args.min_confidence
    )
    print(f"\n{len(drafts)} draft(s). Review at the HITL console: `make hitl`")
    _ = settings  # ensure config loaded


if __name__ == "__main__":  # pragma: no cover
    main()
