"""Local Falcon Perception backend (Apple Silicon / MLX).

Adapted faithfully from the vendored reference glue
(``third_party/gemma4_visual_agent/agent.py::tool_detect``) but reshaped to our
``Detection`` schema and kept import-light: all MLX/Falcon imports are lazy, so
``import vra`` works in CI without Apple Silicon.
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING

from vra.config import settings
from vra.perception.base import PerceptionClient
from vra.report.schema import Detection

if TYPE_CHECKING:
    from PIL.Image import Image


class MLXPerceptionClient(PerceptionClient):
    """Falcon Perception via mlx. Models load once, lazily, on first detect()."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or settings.falcon_model_id
        self._model = None
        self._tokenizer = None
        self._args = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from falcon_perception import load_from_hf_export_mlx

        self._model, self._tokenizer, self._args = load_from_hf_export_mlx(
            hf_model_id=self.model_id, dtype="float16"
        )

    def detect(self, image: Image, query: str, task: str = "segmentation") -> list[Detection]:
        self._ensure_loaded()
        from falcon_perception import build_prompt_for_task
        from falcon_perception.mlx.batch_inference import (
            BatchInferenceEngine,
            process_batch_and_generate,
        )

        prompt = build_prompt_for_task(query, task)
        with tempfile.TemporaryDirectory() as td:
            frame_path = os.path.join(td, "frame.png")
            image.save(frame_path)
            batch = process_batch_and_generate(
                self._tokenizer,
                [(frame_path, prompt)],
                max_length=self._args.max_seq_len,
                min_dimension=256,
                max_dimension=1024,
                patch_size=self._args.spatial_patch_size,
            )
            engine = BatchInferenceEngine(self._model, self._tokenizer)
            _, aux = engine.generate(
                tokens=batch["tokens"],
                pos_t=batch["pos_t"],
                pos_hw=batch["pos_hw"],
                pixel_values=batch["pixel_values"],
                pixel_mask=batch["pixel_mask"],
                max_new_tokens=100,
                temperature=0.0,
                task=task,
            )

        return _parse_detections(aux[0], image.size, query, task)


def _parse_detections(aux, image_size, query, task) -> list[Detection]:
    """Translate Falcon's raw (cx,cy,h,w) tokens + RLE masks into pixel-space
    ``Detection`` objects. Mirrors the bbox assembly in the vendored glue."""
    w, h = image_size
    bboxes = aux.bboxes_raw
    masks_rle = getattr(aux, "masks_rle", []) or []
    out: list[Detection] = []
    i = mi = 0
    while i < len(bboxes):
        cx = cy = bh = bw = None
        if "x" in bboxes[i]:
            cx, cy = bboxes[i]["x"], bboxes[i]["y"]
            i += 1
        if i < len(bboxes) and "h" in bboxes[i]:
            bh, bw = bboxes[i]["h"], bboxes[i]["w"]
            i += 1
        else:
            i += 1
        if cx is not None and bh is not None:
            cxp, cyp, bhp, bwp = cx * w, cy * h, bh * h, bw * w
            bbox = [
                max(0.0, cxp - bwp / 2),
                max(0.0, cyp - bhp / 2),
                min(float(w), cxp + bwp / 2),
                min(float(h), cyp + bhp / 2),
            ]
            mask_rle = None
            if task == "segmentation" and mi < len(masks_rle):
                rle = masks_rle[mi]
                counts = rle["counts"]
                mask_rle = counts.decode() if isinstance(counts, bytes) else str(counts)
            out.append(Detection(label=query, bbox=bbox, mask_rle=mask_rle))
        mi += 1
    return out
