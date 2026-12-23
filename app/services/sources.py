"""Source operations shared by the REST API, the MCP server and the chat agent."""
from __future__ import annotations

import uuid

from sqlalchemy import func, select

from app.core.schemas import Modality, SourceOut, SourceStatus
from app.index.qdrant_store import get_vector_store
from app.storage.db import Chunk, Source, session_scope
from app.storage.object_store import get_object_store


def as_uuid(value: str | uuid.UUID) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except ValueError as e:
        raise LookupError("source not found") from e


def list_sources(owner: str) -> list[SourceOut]:
    with session_scope() as db:
        rows = db.execute(
            select(Source, func.count(Chunk.id)).outerjoin(Chunk).where(Source.owner == owner)
            .group_by(Source.id).order_by(Source.created_at.desc())).all()
        return [SourceOut(id=s.id, filename=s.filename, modality=Modality(s.modality),
                          status=SourceStatus(s.status), error=s.error, chunk_count=n) for s, n in rows]


def get_filename(owner: str, source_id: str | uuid.UUID) -> str:
    with session_scope() as db:
        s = db.get(Source, as_uuid(source_id))
        if not s or s.owner != owner:
            raise LookupError("source not found")
        return s.filename


def read_source(owner: str, source_id: str | uuid.UUID, max_chars: int = 8000) -> str:
    sid = as_uuid(source_id)
    get_filename(owner, sid)
    with session_scope() as db:
        texts = db.scalars(select(Chunk.text).where(Chunk.source_id == sid).order_by(Chunk.seq)).all()
    return "\n\n".join(texts)[:max_chars]


def delete_source(owner: str, source_id: str | uuid.UUID) -> str:
    """Delete vectors, derived images, the raw file and rows. Returns the filename."""
    sid = as_uuid(source_id)
    with session_scope() as db:
        s = db.get(Source, sid)
        if not s or s.owner != owner:
            raise LookupError("source not found")
        get_vector_store().delete_source(str(sid))
        get_object_store().delete_prefix(f"derived/{sid}/")
        still_used = db.scalar(select(func.count(Source.id)).where(Source.object_key == s.object_key)) > 1
        if not still_used:
            get_object_store().delete_object(s.object_key)
        db.delete(s)
        return s.filename
