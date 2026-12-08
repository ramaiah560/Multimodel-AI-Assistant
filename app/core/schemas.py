"""API and domain schemas shared across layers."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    PDF = "pdf"
    AUDIO = "audio"
    VIDEO = "video"


class ChunkKind(str, Enum):
    TEXT = "text"              # prose from text files / PDFs
    TABLE = "table"            # Markdown table from Docling
    TRANSCRIPT = "transcript"  # 30-60 s window of speech
    FIGURE = "figure"          # chart/figure cropped from a PDF (captioned)
    PAGE = "page"              # whole rendered PDF page / slide (captioned)
    IMAGE = "image"            # standalone uploaded image (captioned)


class SourceStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


# ---------- ingestion -------------------------------------------------------
@dataclass
class ChunkDraft:
    """What a modality processor emits before enrichment/embedding."""
    kind: ChunkKind
    text: str = ""
    page: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    image_bytes: bytes | None = None   # present => caption + CLIP-embed this
    meta: dict = field(default_factory=dict)


class IngestResponse(BaseModel):
    source_id: uuid.UUID
    modality: Modality
    status: SourceStatus
    duplicate: bool = False


class SourceOut(BaseModel):
    id: uuid.UUID
    filename: str
    modality: Modality
    status: SourceStatus
    error: str | None = None
    chunk_count: int = 0


class ChunkOut(BaseModel):
    id: uuid.UUID
    seq: int
    kind: ChunkKind
    text: str
    page: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    thumbnail_url: str | None = None
    image_url: str | None = None


# ---------- query -------------------------------------------------------------
@dataclass
class QueryInput:
    owner: str
    question: str | None = None
    audio_bytes: bytes | None = None
    image_bytes: bytes | None = None
    source_ids: list[str] | None = None


class Citation(BaseModel):
    label: str                    # "S2" or "I1", as written in the answer
    source_id: str
    filename: str
    kind: ChunkKind
    page: int | None = None
    timestamp: str | None = None  # "12:34" for audio/video
    t_start: float | None = None
    thumbnail_url: str | None = None
    snippet: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    timings_ms: dict[str, float]
    audio_b64_wav: str | None = None
