"""Pure chunking helpers (no model deps; unit-tested)."""
from __future__ import annotations

import re
from collections.abc import Iterable

from app.core.schemas import ChunkDraft, ChunkKind
from app.speech.stt import Segment

_UNIT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def split_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Pack sentences/paragraphs into ~max_chars chunks with a word-aligned overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    units: list[str] = []
    for u in _UNIT_SPLIT.split(text):
        u = u.strip()
        while len(u) > max_chars:  # a single giant "sentence" (e.g. OCR soup)
            cut = u.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            units.append(u[:cut].strip())
            u = u[cut:].strip()
        if u:
            units.append(u)

    chunks: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if tail and " " in tail:
                tail = tail[tail.index(" ") + 1:]
            cur = f"{tail} {u}".strip() if tail else u
        else:
            cur = f"{cur} {u}".strip() if cur else u
    if cur:
        chunks.append(cur)
    return chunks


def chunk_segments(segments: Iterable[Segment], min_s: float = 30.0, max_s: float = 60.0) -> list[ChunkDraft]:
    """Group Whisper segments into 30-60 s windows, preferring to break at sentence ends."""
    drafts: list[ChunkDraft] = []
    buf: list[Segment] = []

    def flush() -> None:
        if buf:
            text = " ".join(s.text.strip() for s in buf).strip()
            if text:
                drafts.append(ChunkDraft(kind=ChunkKind.TRANSCRIPT, text=text,
                                         t_start=buf[0].start, t_end=buf[-1].end))
            buf.clear()

    for seg in segments:
        if buf and seg.end - buf[0].start > max_s:
            flush()
        buf.append(seg)
        if buf[-1].end - buf[0].start >= min_s and seg.text.rstrip().endswith((".", "?", "!")):
            flush()
    flush()
    return drafts
