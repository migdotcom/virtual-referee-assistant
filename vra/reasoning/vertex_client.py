"""Cloud reasoning backend: Gemini via Vertex AI (the CLOUD runtime).

Uses the unified google-genai SDK in Vertex mode (ADC auth, no API key, no model
weights stored locally). We force a JSON response so ``build.parse_reasoning`` gets
a clean envelope. Lazy imports keep ``import vra`` free of the cloud SDK in CI.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from vra.config import settings
from vra.reasoning.base import ReasoningClient

if TYPE_CHECKING:
    from PIL.Image import Image


class VertexReasoningClient(ReasoningClient):
    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or settings.gemini_model
        self._client = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        from google import genai

        # Vertex mode → uses Application Default Credentials for the project.
        self._client = genai.Client(
            vertexai=True,
            project=settings.gcp_project,
            location=settings.gcp_region,
        )

    def reason(self, image: Image, prompt: str, max_tokens: int | None = None) -> str:
        self._ensure_client()
        from google.genai import types

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        image_part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")

        response = self._client.models.generate_content(
            model=self.model_id,
            contents=[prompt, image_part],
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=max_tokens or settings.gemini_max_output_tokens,
                # Our prompts define a JSON envelope; force the model to honor it.
                response_mime_type="application/json",
                # Keep 2.5 "thinking" ON — it's what lets the model construct the
                # foul geometry (e.g. the opponent's body midline) before deciding.
                # The output budget above is sized so thinking can't truncate the JSON.
                thinking_config=types.ThinkingConfig(
                    thinking_budget=settings.gemini_thinking_budget
                ),
            ),
        )
        return response.text or ""
