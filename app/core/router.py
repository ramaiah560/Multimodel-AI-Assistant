"""Modality router: decide type from magic bytes (not the client's Content-Type),
enforce size/safety limits, and name the processor that will handle the file."""
from __future__ import annotations

from dataclasses import dataclass

from app.core.schemas import Modality


class RejectedInput(ValueError):
    """Raised when an upload fails type, size or safety checks (HTTP 415/413)."""

    def __init__(self, reason: str, status_code: int = 415):
        super().__init__(reason)
        self.status_code = status_code


@dataclass(frozen=True)
class RouteDecision:
    modality: Modality
    mime: str
    processor: str


PROCESSOR_FOR = {
    Modality.TEXT: "text_splitter",
    Modality.PDF: "document_parser",   # Docling
    Modality.IMAGE: "vision_model",    # caption + CLIP
    Modality.AUDIO: "speech_to_text",  # faster-whisper
    Modality.VIDEO: "speech_to_text",  # ffmpeg -> audio -> faster-whisper
}

TEXT_EXTENSIONS = (".txt", ".md", ".csv", ".json", ".vtt", ".srt")


def sniff_mime(head: bytes, filename: str = "") -> str | None:
    """Identify a file from its first bytes. Returns None if unknown."""
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return "audio/mpeg"
    if head[:4] == b"OggS":
        return "audio/ogg"
    if head[:4] == b"fLaC":
        return "audio/flac"
    if head[4:8] == b"ftyp":
        return "audio/mp4" if head[8:12] in (b"M4A ", b"M4B ") else "video/mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    if b"\x00" not in head and _is_utf8_prefix(head):
        return "text/markdown" if filename.lower().endswith(".md") else "text/plain"
    return None


def _is_utf8_prefix(head: bytes) -> bool:
    try:
        head.decode("utf-8")
        return True
    except UnicodeDecodeError as e:  # a multi-byte char cut off at the end is fine
        return e.start >= len(head) - 3 and e.reason == "unexpected end of data"


def modality_for(mime: str) -> Modality:
    if mime == "application/pdf":
        return Modality.PDF
    major = mime.split("/", 1)[0]
    return {"image": Modality.IMAGE, "audio": Modality.AUDIO,
            "video": Modality.VIDEO, "text": Modality.TEXT}[major]


class ModalityRouter:
    def __init__(self, max_bytes: int, allowed: set[Modality] | None = None):
        self.max_bytes = max_bytes
        self.allowed = allowed or set(Modality)

    def route(self, head: bytes, size: int, filename: str = "") -> RouteDecision:
        if size <= 0:
            raise RejectedInput("empty file", 400)
        if size > self.max_bytes:
            raise RejectedInput(f"file is {size} bytes; limit is {self.max_bytes}", 413)
        mime = sniff_mime(head, filename)
        if mime is None:
            raise RejectedInput("unsupported or unrecognised file type")
        if mime.startswith("text/") and filename and "." in filename \
                and not filename.lower().endswith(TEXT_EXTENSIONS):
            raise RejectedInput(f"text upload with unexpected extension: {filename}")
        modality = modality_for(mime)
        if modality not in self.allowed:
            raise RejectedInput(f"{modality.value} uploads are disabled")
        return RouteDecision(modality=modality, mime=mime, processor=PROCESSOR_FOR[modality])
