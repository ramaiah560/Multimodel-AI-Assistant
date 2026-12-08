"""Turn [S1] / [I2] / [S1, S3] markers in the model's answer into Citation objects
(page number, timestamp, or image thumbnail). Pure: unit-tested."""
from __future__ import annotations

import re
from collections.abc import Callable

from app.core.schemas import Citation, ChunkKind
from app.core.hits import Hit

_GROUP = re.compile(r"\[((?:[SI]\d+)(?:\s*,\s*[SI]\d+)*)\]")


def format_ts(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def locator(hit: Hit) -> str:
    """Human-readable location used both in the prompt and the UI."""
    if hit.t_start is not None:
        return f"{hit.filename} @ {format_ts(hit.t_start)}-{format_ts(hit.t_end)}"
    if hit.page is not None:
        return f"{hit.filename} p.{hit.page}"
    return hit.filename


def strip_markers(text: str) -> str:
    """Remove citation markers before text-to-speech."""
    return re.sub(r"\s*" + _GROUP.pattern, "", text)


def extract_citations(answer: str, text_refs: list[Hit], image_refs: list[Hit],
                      url_for: Callable[[str], str] | None = None) -> list[Citation]:
    out: list[Citation] = []
    seen: set[str] = set()
    for group in _GROUP.finditer(answer):
        for label in (x.strip() for x in group.group(1).split(",")):
            if label in seen:
                continue
            refs = text_refs if label[0] == "S" else image_refs
            idx = int(label[1:]) - 1
            if not 0 <= idx < len(refs):
                continue  # hallucinated marker: drop it
            seen.add(label)
            h = refs[idx]
            out.append(Citation(
                label=label, source_id=h.source_id, filename=h.filename, kind=ChunkKind(h.kind),
                page=h.page, timestamp=format_ts(h.t_start), t_start=h.t_start,
                thumbnail_url=(url_for(f"{h.object_key}.thumb.jpg") if h.object_key and url_for else None),
                snippet=h.text[:240] if h.text else None))
    return out
