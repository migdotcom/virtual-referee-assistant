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

from vra.report.schema import ValidatedCall, Verdict


def _build_app() -> Any:
    from fastapi import FastAPI, Form, HTTPException
    from fastapi.responses import HTMLResponse, Response

    from vra.hitl import store

    app = FastAPI(title="VRA — Referee Console")
    web_dir = Path(__file__).parent / "web"

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (web_dir / "index.html").read_text()

    @app.get("/api/pending")
    def pending() -> dict[str, dict]:
        out = {}
        for draft_id, draft in store.list_pending().items():
            d = draft.model_dump(mode="json")
            d["image_url"] = f"/api/image?id={draft_id}"
            out[draft_id] = d
        return out

    @app.get("/api/image")
    def image(id: str) -> Response:
        data = store.load_image(id)
        if data is None:
            raise HTTPException(404, "no image for draft")
        return Response(content=data, media_type="image/png")

    @app.post("/api/validate")
    def validate(
        draft_id: str = Form(...),
        verdict: str = Form(...),
        ref_id: str = Form(...),
        ref_signature: str = Form(...),
        ref_note: str | None = Form(None),
    ) -> dict:
        draft = store.load_draft(draft_id)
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
        store.mark_validated(draft_id, call)
        return {"status": "ok", "actionable": call.is_actionable}

    return app


# Uvicorn entrypoint: `uvicorn vra.hitl.server:app`
def __getattr__(name: str) -> Any:  # lazy app construction
    if name == "app":
        return _build_app()
    raise AttributeError(name)
