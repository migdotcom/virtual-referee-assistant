"""GCS-backed draft store for HITL.

The pipeline Job and the HITL console are separate processes/containers, so they
can't share an in-memory queue (D11). The Job writes each draft as
``drafts/<id>.json`` (+ ``.png``) in the bucket; the console lists/reads them here.
On validation the draft moves to ``validated/<id>.json`` so it leaves the queue.

google-cloud-storage is lazy-imported (it's in the `cloud` extra), so importing
``vra`` stays light.
"""

from __future__ import annotations

from vra.config import settings
from vra.report.schema import FoulDraft, ValidatedCall

DRAFTS_PREFIX = "drafts/"
VALIDATED_PREFIX = "validated/"


def _bucket():
    from google.cloud import storage

    return storage.Client(project=settings.gcp_project).bucket(settings.gcs_bucket)


def _id_from_blob(name: str) -> str:
    return name[len(DRAFTS_PREFIX) : -len(".json")]


def list_pending() -> dict[str, FoulDraft]:
    """All un-validated drafts, keyed by id (e.g. ``test1/f0_reaping``)."""
    out: dict[str, FoulDraft] = {}
    for blob in _bucket().list_blobs(prefix=DRAFTS_PREFIX):
        if blob.name.endswith(".json"):
            out[_id_from_blob(blob.name)] = FoulDraft.model_validate_json(blob.download_as_text())
    return out


def load_draft(draft_id: str) -> FoulDraft | None:
    blob = _bucket().blob(f"{DRAFTS_PREFIX}{draft_id}.json")
    return FoulDraft.model_validate_json(blob.download_as_text()) if blob.exists() else None


def load_image(draft_id: str) -> bytes | None:
    blob = _bucket().blob(f"{DRAFTS_PREFIX}{draft_id}.png")
    return blob.download_as_bytes() if blob.exists() else None


def mark_validated(draft_id: str, call: ValidatedCall) -> None:
    """Persist the validated call and remove the draft from the pending queue."""
    bucket = _bucket()
    bucket.blob(f"{VALIDATED_PREFIX}{draft_id}.json").upload_from_string(
        call.model_dump_json(), content_type="application/json"
    )
    for ext in (".json", ".png"):
        blob = bucket.blob(f"{DRAFTS_PREFIX}{draft_id}{ext}")
        if blob.exists():
            blob.delete()
