"""Shared Falcon output parser.

Falcon (both MLX and torch backends) emits an ``AuxOutput`` with ``bboxes_raw``
(interleaved center x,y then h,w token dicts) and ``masks_rle``. This translates
that into pixel-space ``Detection`` objects. Pure/stdlib — import-safe, testable.
"""

from __future__ import annotations

from vra.report.schema import Detection


def parse_detections(aux, image_size: tuple[int, int], query: str, task: str) -> list[Detection]:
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
                counts = masks_rle[mi]["counts"]
                mask_rle = counts.decode() if isinstance(counts, bytes) else str(counts)
            out.append(Detection(label=query, bbox=bbox, mask_rle=mask_rle))
        mi += 1
    return out
