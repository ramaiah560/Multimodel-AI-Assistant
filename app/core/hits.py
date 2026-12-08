"""Search hit shared by the vector store, retriever, prompts and citations."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Hit:
    chunk_id: str
    source_id: str
    filename: str
    kind: str
    text: str
    score: float
    page: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    object_key: str | None = None

    @classmethod
    def from_payload(cls, point_id, score: float, pl: dict) -> "Hit":
        return cls(chunk_id=str(point_id), source_id=pl["source_id"], filename=pl.get("filename", ""),
                   kind=pl["kind"], text=pl.get("text", ""), score=score, page=pl.get("page"),
                   t_start=pl.get("t_start"), t_end=pl.get("t_end"), object_key=pl.get("object_key"))
