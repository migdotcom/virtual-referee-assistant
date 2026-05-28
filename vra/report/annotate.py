"""Draw the visual evidence: boxes + a highlight circle/arrow on the offender.

Pillow only (a base dep) so this is import-safe and testable without models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vra.report.schema import Detection

if TYPE_CHECKING:
    from PIL.Image import Image

_PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48)]
_HIGHLIGHT = (255, 0, 0)


def annotate(
    image: Image,
    detections: list[Detection],
    offender_track_id: int | None = None,
    caption: str | None = None,
) -> Image:
    """Return a copy with detection boxes + an emphasis ring on the offender."""
    from PIL import ImageDraw

    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)

    for idx, det in enumerate(detections):
        color = _PALETTE[idx % len(_PALETTE)]
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        tag = det.label + (f" #{det.track_id}" if det.track_id is not None else "")
        draw.text((x1 + 3, y1 + 3), tag, fill=color)

        if offender_track_id is not None and det.track_id == offender_track_id:
            # Emphasis ring around the flagged athlete.
            pad = 8
            draw.ellipse([x1 - pad, y1 - pad, x2 + pad, y2 + pad], outline=_HIGHLIGHT, width=5)

    if caption:
        draw.rectangle([0, 0, out.width, 22], fill=(0, 0, 0))
        draw.text((5, 5), caption[: out.width // 7], fill=(255, 255, 255))
    return out
