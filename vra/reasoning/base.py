"""Reasoning interface (Gemma). The pipeline depends only on this ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image


class ReasoningClient(ABC):
    """Multimodal reasoning over a frame + textual context."""

    @abstractmethod
    def reason(self, image: Image, prompt: str, max_tokens: int | None = None) -> str:
        """Return the model's free-text response to ``prompt`` about ``image``.

        ``max_tokens=None`` lets the backend choose its configured default.
        """
        raise NotImplementedError
