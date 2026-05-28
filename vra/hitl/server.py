"""Ref-tablet HITL server (FastAPI).

The pipeline registers a ``FoulDraft`` as pending; the mat-side ref opens the page,
reviews the annotated snapshot + rule citation + confidence, and approves / rejects
/ amends with a signature. On an actionable verdict the resulting ``ValidatedCall``
is published to the event bus.

Deps live in the ``hitl`` extra; everything here is lazy/optional so importing
``vra`` never requires FastAPI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vra.report.schema import FoulDraft, ValidatedCall, Verdict

# In-memory pending queue. KISS for v1 (single mat, single tablet); swap for
# Firestore/Redis when we go multi-mat.
_PENDING: dict[str, FoulDraft] = {}


def register_draft(draft_id: str, draft: FoulDraft) -> None:
    _PENDING[draft_id] = draft


def get_pending() -> dict[str, FoulDraft]:
    return dict(_PENDING)


def _build_app() -> Any:
    from fastapi import FastAPI, Form, HTTPException
    from fastapi.responses import HTMLResponse

    app = FastAPI(title="VRA — Referee Console")
    web_dir = Path(__file__).parent / "web"

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (web_dir / "index.html").read_text()

    @app.get("/api/pending")
    def pending() -> dict[str, dict]:
        return {k: v.model_dump(mode="json") for k, v in _PENDING.items()}

    @app.post("/api/validate")
    def validate(
        draft_id: str = Form(...),
        verdict: str = Form(...),
        ref_id: str = Form(...),
        ref_signature: str = Form(...),
        ref_note: str | None = Form(None),
    ) -> dict:
        draft = _PENDING.pop(draft_id, None)
        if draft is None:
            raise HTTPException(404, "unknown or already-validated draft")
        call = ValidatedCall(
            draft=draft,
            verdict=Verdict(verdict),
            ref_id=ref_id,
            ref_signature=ref_signature,
            ref_note=ref_note,
        )
        if call.is_actionable:
            from vra.events.publisher import publish_call

            publish_call(call)
        return {"status": "ok", "actionable": call.is_actionable}

    return app


# Uvicorn entrypoint: `uvicorn vra.hitl.server:app`
def __getattr__(name: str) -> Any:  # lazy app construction
    if name == "app":
        return _build_app()
    raise AttributeError(name)
