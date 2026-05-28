"""Gemma returns a JSON envelope — the parser must be robust to stray prose."""

from __future__ import annotations

from vra.report.build import parse_reasoning


def test_parses_clean_json():
    raw = '{"is_foul": true, "limb_state": "heel inward", "rationale": "x", "confidence": 0.7}'
    out = parse_reasoning(raw)
    assert out["is_foul"] is True
    assert out["confidence"] == 0.7


def test_extracts_json_amid_prose():
    raw = (
        "Sure! Here is my analysis:\n"
        '{"is_foul": false, "limb_state": "", "rationale": "ok", "confidence": 0.2}\n'
        "Hope that helps."
    )
    out = parse_reasoning(raw)
    assert out["is_foul"] is False
    assert out["confidence"] == 0.2


def test_degrades_on_garbage():
    out = parse_reasoning("the model rambled with no json at all")
    assert out["confidence"] == 0.0
    assert out["is_foul"] is False
