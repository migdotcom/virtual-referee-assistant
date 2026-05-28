"""PHASE 0 — the go/no-go gate.

Question: can Falcon's segmentation + the raw frame give Gemma enough to reason
about the foul's limb geometry, WITHOUT a dedicated 3D-pose model?

This script runs the cheapest possible end-to-end probe on a single clip:
  1. sample frames
  2. Falcon-detect legs/people  (perception)
  3. ask Gemma to describe the limb state precisely  (reasoning)
  4. print Gemma's structured answer + whether it admits it "cannot determine"

If Gemma reliably describes the geometry → GO (build reaping).
If it keeps saying it can't tell from the frame → NO-GO (add a pose model, or
ship out-of-bounds first). Either way we learn it in minutes, not weeks.

Run: `make spike` (needs a clip in data/clips/ and VRA_RUNTIME=local).
"""

from __future__ import annotations

import sys
from pathlib import Path

from vra.config import settings
from vra.perception import get_perception_client
from vra.reasoning import get_reasoning_client
from vra.reasoning.prompts import describe_limb_state_prompt
from vra.report.build import parse_reasoning


def pick_clip() -> Path:
    clips = sorted(settings.clips_dir.glob("*.mp4")) + sorted(settings.clips_dir.glob("*.mov"))
    if not clips:
        sys.exit(f"No clips in {settings.clips_dir}. Drop a .mp4/.mov there first.")
    return clips[0]


def main(foul_label: str = "reaping", max_frames: int = 6, sample_fps: float = 1.0) -> None:
    from vra.pipeline import iter_frames  # lazy: needs opencv (local extra)

    clip = pick_clip()
    print(f"🔬 Spike on {clip.name} — foul='{foul_label}', runtime={settings.runtime.value}\n")

    perception = get_perception_client()
    reasoning = get_reasoning_client()
    prompt = describe_limb_state_prompt(foul_label)

    seen = could_judge = 0
    for idx, ts, frame in iter_frames(clip, sample_fps=sample_fps):
        if seen >= max_frames:
            break
        seen += 1
        dets = perception.detect(frame, "leg")
        raw = reasoning.reason(frame, prompt)
        parsed = parse_reasoning(raw)
        admits_blind = "cannot" in parsed.get("limb_state", "").lower()
        if not admits_blind and parsed.get("confidence", 0) >= 0.4:
            could_judge += 1
        print(
            f"frame {idx:>4} @ {ts:>5.1f}s | legs={len(dets)} | "
            f"conf={parsed.get('confidence', 0):.2f} | {parsed.get('limb_state', '')[:90]}"
        )

    verdict = (
        "GO ✅"
        if could_judge >= max(1, seen // 2)
        else "NO-GO ⚠️ (consider pose model / fallback foul)"
    )
    print(f"\nFrames where Gemma resolved geometry: {could_judge}/{seen}  →  {verdict}")


if __name__ == "__main__":
    main()
