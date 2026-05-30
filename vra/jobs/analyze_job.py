"""Cloud Run Job: analyse one clip end-to-end.

    gs://clip.mp4 → download → analyze_clip (Falcon torch + Gemini + RAG)
                  → upload each FoulDraft (JSON + annotated PNG) to GCS

This is where Falcon actually runs: in-process, in this job's container, CPU-first.
Drafts land in `gs://<bucket>/drafts/<clip>/` for the HITL console to pick up
(GCS-backed pending queue — survives the job exiting; no shared memory needed).

Run locally:  python -m vra.jobs.analyze_job --clip data/clips/x.mp4 --foul reaping
On Cloud Run: gcloud run jobs execute vra-pipeline --args=--clip=gs://.../x.mp4
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from vra.config import settings
from vra.pipeline import analyze_clip, analyze_image
from vra.report.schema import FoulDraft


def _gcs():
    from google.cloud import storage

    return storage.Client(project=settings.gcp_project)


def _download(gs_uri: str, dest_dir: Path) -> Path:
    """Download a gs://bucket/obj clip to a local path."""
    assert gs_uri.startswith("gs://"), gs_uri
    bucket_name, _, blob_name = gs_uri[len("gs://") :].partition("/")
    local = dest_dir / Path(blob_name).name
    _gcs().bucket(bucket_name).blob(blob_name).download_to_filename(str(local))
    return local


def _publish_draft(draft: FoulDraft, clip_stem: str) -> str:
    """Upload a draft's JSON + annotated image to the bucket; return the gs:// prefix."""
    bucket = _gcs().bucket(settings.gcs_bucket)
    prefix = f"drafts/{clip_stem}/f{draft.frame_index}_{draft.foul_type.value}"
    bucket.blob(f"{prefix}.json").upload_from_string(
        draft.model_dump_json(), content_type="application/json"
    )
    if draft.annotated_image_path and Path(draft.annotated_image_path).exists():
        bucket.blob(f"{prefix}.png").upload_from_filename(draft.annotated_image_path)
    return f"gs://{settings.gcs_bucket}/{prefix}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse a clip or photo for a foul.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", help="gs://… or local path to a video clip")
    src.add_argument("--image", help="gs://… or local path to a single photo")
    parser.add_argument("--foul", default="reaping")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        src_uri = args.image or args.clip
        media = _download(src_uri, Path(td)) if src_uri.startswith("gs://") else Path(src_uri)
        print(f"▶ analysing {media.name} for '{args.foul}' (runtime={settings.runtime.value})")

        if args.image:
            drafts = [analyze_image(media, args.foul)]
        else:
            drafts = analyze_clip(
                media,
                args.foul,
                sample_fps=args.fps,
                min_confidence=args.min_confidence,
                push_to_hitl=False,  # cross-process: persist to GCS instead of in-memory
            )

        for d in drafts:
            dest = _publish_draft(d, media.stem)
            print(f"  ↳ draft @ {d.timestamp_s:.1f}s ({d.confidence:.0%}) → {dest}")
    print(f"✓ done — {len(drafts)} draft(s) in gs://{settings.gcs_bucket}/drafts/{media.stem}/")


if __name__ == "__main__":
    main()
