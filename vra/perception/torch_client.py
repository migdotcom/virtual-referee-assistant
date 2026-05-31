"""Cloud perception backend: Falcon Perception via torch, in-process.

This is the CLOUD runtime's perception client. It runs Falcon inside our own
container (CPU-first; flip config to cuda/bfloat16 when promoted to a GPU host) —
there is no managed Falcon service, so the model runs where the pipeline runs.

Faithful to Falcon's own torch reference (demo/perception_single.py, "batch"
engine). All torch/falcon imports are lazy so ``import vra`` stays light in CI.
Models load once on first detect().
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vra.config import settings
from vra.perception._falcon_parse import parse_detections
from vra.perception.base import PerceptionClient
from vra.report.schema import Detection

if TYPE_CHECKING:
    from PIL.Image import Image


def _patch_falcon_mask_device(device) -> None:
    """Workaround for an upstream Falcon bug.

    Falcon's batch engine builds its FlexAttention mask via
    ``create_batch_attention_mask`` → ``create_attention_mask(mask_mod, B, None, S, S)``
    — with NO ``device`` arg, so PyTorch's ``create_block_mask`` defaults to CPU.
    On a CUDA model the mask's closure tensors are on GPU, so the block-mask build
    raises ``Tensor on device cpu is not on the expected device cuda:0``. (TII's own
    demo defaults to the *paged* engine, so they never hit it.)

    We inject the model's device into that call. Idempotent.
    """
    import falcon_perception.attention as fattn

    if getattr(fattn, "_vra_device_patched", False):
        return
    original = fattn.create_attention_mask

    def patched(*args, **kwargs):
        kwargs.setdefault("device", device)
        return original(*args, **kwargs)

    fattn.create_attention_mask = patched
    fattn._vra_device_patched = True


class TorchPerceptionClient(PerceptionClient):
    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or settings.falcon_model_id
        self._model = None
        self._tokenizer = None
        self._args = None
        self._stop_token_ids: list[int] | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from falcon_perception import load_and_prepare_model

        self._model, self._tokenizer, self._args = load_and_prepare_model(
            hf_model_id=self.model_id,
            device=settings.falcon_device,
            dtype=settings.falcon_dtype,
            compile=settings.falcon_compile,
        )
        self._stop_token_ids = [
            self._tokenizer.eos_token_id,
            self._tokenizer.end_of_query_token_id,
        ]
        _patch_falcon_mask_device(self._model.device)

    def detect(self, image: Image, query: str, task: str = "segmentation") -> list[Detection]:
        self._ensure_loaded()
        import torch
        from falcon_perception import build_prompt_for_task
        from falcon_perception.batch_inference import (
            BatchInferenceEngine,
            process_batch_and_generate,
        )

        prompt = build_prompt_for_task(query, task)
        engine = BatchInferenceEngine(self._model, self._tokenizer)
        # Torch path accepts the PIL image directly (no temp file needed).
        batch = process_batch_and_generate(
            self._tokenizer,
            [(image.convert("RGB"), prompt)],
            max_length=4096,
            min_dimension=256,
            max_dimension=1024,
        )
        device = self._model.device
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

        _, aux_out = engine.generate(
            **batch,
            max_new_tokens=2048,
            temperature=0.0,
            stop_token_ids=self._stop_token_ids,
            seed=42,
        )
        return parse_detections(aux_out[0], image.size, query, task)
