"""Local Gemma backend (Apple Silicon / MLX via mlx_vlm).

Adapted from the vendored ``agent.py::tool_vlm``. Lazy imports keep the package
import-safe off Apple Silicon.
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING

from vra.config import settings
from vra.reasoning.base import ReasoningClient

if TYPE_CHECKING:
    from PIL.Image import Image


class MLXReasoningClient(ReasoningClient):
    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or settings.gemma_model_id
        self._model = None
        self._processor = None
        self._config = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        self._model, self._processor = load(self.model_id)
        self._config = load_config(self.model_id)

    def reason(self, image: Image, prompt: str, max_tokens: int | None = None) -> str:
        self._ensure_loaded()
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        with tempfile.TemporaryDirectory() as td:
            frame_path = os.path.join(td, "frame.png")
            image.save(frame_path)
            fmt = apply_chat_template(self._processor, self._config, prompt, num_images=1)
            res = generate(
                self._model,
                self._processor,
                fmt,
                [frame_path],
                verbose=False,
                max_tokens=max_tokens or 512,
                temperature=0.1,
            )
        return res.text if hasattr(res, "text") else str(res)
