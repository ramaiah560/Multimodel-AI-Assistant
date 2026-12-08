"""Provider-neutral multimodal message parts and LLM interface."""
from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass
class TextPart:
    text: str


@dataclass
class ImagePart:
    data: bytes
    mime: str = "image/png"

    @property
    def b64(self) -> str:
        return base64.b64encode(self.data).decode()


Part = TextPart | ImagePart


class LLM(ABC):
    """One user turn of interleaved text + images in, text (or a token stream) out."""

    @abstractmethod
    def complete(self, system: str, parts: list[Part], max_tokens: int = 1024,
                 temperature: float = 0.2) -> str: ...

    @abstractmethod
    def stream(self, system: str, parts: list[Part], max_tokens: int = 1024,
               temperature: float = 0.2) -> Iterator[str]: ...
