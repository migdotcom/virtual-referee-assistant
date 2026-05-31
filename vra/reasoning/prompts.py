"""Prompt templates for position→ruleset mapping.

Kept in one place so the reasoning logic is auditable and tunable without touching
pipeline code. Each builder returns a plain string; the reasoning client pairs it
with the frame image.
"""

from __future__ import annotations

from vra.report.schema import RuleCitation

# The model must answer in a strict JSON envelope so the pipeline can parse a
# confidence + structured verdict rather than scraping prose.
_JSON_CONTRACT = (
    "Respond with ONLY a JSON object: "
    '{"is_foul": bool, "limb_state": str, "rationale": str, "confidence": number}. '
    "confidence is 0.0-1.0. No prose outside the JSON."
)


def describe_limb_state_prompt(foul_label: str) -> str:
    """Ask Gemma to describe the relevant limb geometry it can actually see.

    Used by the Phase 0 spike to test whether segmentation + frame is enough to
    judge the foul without a dedicated pose model.
    """
    return (
        f"You are a jiu-jitsu officiating assistant evaluating a possible {foul_label}.\n"
        "Look ONLY at this frame. Describe precisely the position of the relevant "
        "limbs (e.g. which heel/knee, and its angle relative to the opponent's hip "
        "and the centre line). If you cannot determine the geometry from this frame, "
        "say so explicitly.\n" + _JSON_CONTRACT
    )


def judge_foul_prompt(foul_label: str, citations: list[RuleCitation]) -> str:
    """Full reasoning prompt: judge the candidate foul against retrieved rules."""
    rules_block = (
        "\n\n".join(f"[{c.rule_id}] {c.title}\n{c.text}" for c in citations)
        or "(no rule text retrieved)"
    )
    return (
        f"You are a jiu-jitsu referee assistant judging a possible {foul_label}.\n\n"
        "Relevant rules:\n"
        f"{rules_block}\n\n"
        "Examine the frame, compare the athletes' positions to the rules above, and "
        "decide whether the foul occurred. Ground your rationale in the rule text and "
        "describe the limb state precisely.\n"
        "Method: first identify the geometric reference the rule turns on (e.g. the "
        "opponent's vertical body midline / body limit for reaping, or the joint and "
        "its natural range for joint locks) and reconstruct it mentally on the image; "
        "then determine which side of it the relevant limb is on. Reason through the "
        "geometry step by step before the verdict. If the deciding region is too small, "
        "occluded, or the camera angle hides it, do NOT clear the foul — return low "
        "confidence so it escalates to a human.\n" + _JSON_CONTRACT
    )
