"""Reasoning interface (Gemma). The pipeline depends only on this ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image


class ReasoningClient(ABC):
    """Multimodal reasoning over a frame + textual context."""

    @abstractmethod
    def reason(self, image: Image, prompt: str, max_tokens: int = 512) -> str:
        """Return Gemma's free-text response to ``prompt`` about ``image``."""
        raise NotImplementedError
