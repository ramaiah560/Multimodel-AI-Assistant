"""Upload / inspect / delete sources. Upload = route + hash + store raw + enqueue."""
from __future__ import annotations

import hashlib
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response, UploadFile
from sqlalchemy import func, select

from app.api.deps import current_owner, get_router
from app.config import get_settings
from app.core.router import RejectedInput
from app.core.schemas import ChunkKind, ChunkOut, IngestResponse, Modality, SourceOut, SourceStatus
from app.index.qdrant_store import get_vector_store
from app.storage.db import Chunk, Source, session_scope
from app.storage.object_store import get_object_store
from app.workers.queue import enqueue_ingest

router = APIRouter(prefix="/v1/sources", tags=["sources"])
assets_router = APIRouter(prefix="/v1", tags=["assets"])


def _sha256(fileobj) -> str:
    h = hashlib.sha256()
    fileobj.seek(0)
    while block := fileobj.read(1 << 20):
        h.update(block)
    fileobj.seek(0)
    return h.hexdigest()


def _dispatch_ingest(source_id: str, background: BackgroundTasks) -> None:
    if get_settings().ingest_inline:
        from app.workers.tasks import ingest_source
        background.add_task(ingest_source, source_id)
    else:
        enqueue_ingest(source_id)


@router.post("", response_model=IngestResponse, status_code=202)
def upload(file: UploadFile, background: BackgroundTasks, owner: str = Depends(current_owner)):
    f = file.file  # spooled temp file: never fully in memory
    head = f.read(64)
    f.seek(0, 2)
    size = f.tell()
    f.seek(0)
    try:
        decision = get_router().route(head, size, file.filename or "")
    except RejectedInput as e:
        raise HTTPException(e.status_code, str(e)) from e

    sha = _sha256(f)
    with session_scope() as db:
        existing = db.scalar(select(Source).where(Source.owner == owner, Source.sha256 == sha))
        if existing:
            return IngestResponse(source_id=existing.id, modality=Modality(existing.modality),
                                  status=SourceStatus(existing.status), duplicate=True)
        key = f"raw/{owner}/{sha[:2]}/{sha}"
        get_object_store().put_stream(key, f, decision.mime)
        src = Source(owner=owner, filename=file.filename or "upload", modality=decision.modality.value,
                     mime=decision.mime, sha256=sha, size_bytes=size, object_key=key,
                     meta={"processor": decision.processor})
        db.add(src)
        db.flush()
        source_id = src.id

    _dispatch_ingest(str(source_id), background)
    return IngestResponse(source_id=source_id, modality=decision.modality, status=SourceStatus.PENDING)


@router.get("", response_model=list[SourceOut])
def list_sources(owner: str = Depends(current_owner)):
    with session_scope() as db:
        rows = db.execute(
            select(Source, func.count(Chunk.id)).outerjoin(Chunk).where(Source.owner == owner)
            .group_by(Source.id).order_by(Source.created_at.desc())).all()
        return [SourceOut(id=s.id, filename=s.filename, modality=Modality(s.modality),
                          status=SourceStatus(s.status), error=s.error, chunk_count=n) for s, n in rows]


@router.get("/{source_id}", response_model=SourceOut)
def get_source(source_id: uuid.UUID, owner: str = Depends(current_owner)):
    with session_scope() as db:
        s = db.get(Source, source_id)
        if not s or s.owner != owner:
            raise HTTPException(404)
        n = db.scalar(select(func.count(Chunk.id)).where(Chunk.source_id == source_id)) or 0
        return SourceOut(id=s.id, filename=s.filename, modality=Modality(s.modality),
                         status=SourceStatus(s.status), error=s.error, chunk_count=n)


@router.get("/{source_id}/chunks", response_model=list[ChunkOut])
def list_chunks(source_id: uuid.UUID, owner: str = Depends(current_owner)):
    store = get_object_store()
    with session_scope() as db:
        s = db.get(Source, source_id)
        if not s or s.owner != owner:
            raise HTTPException(404)
        rows = db.scalars(
            select(Chunk).where(Chunk.source_id == source_id).order_by(Chunk.seq.asc())
        ).all()
        return [
            ChunkOut(
                id=c.id,
                seq=c.seq,
                kind=ChunkKind(c.kind),
                text=c.text,
                page=c.page,
                t_start=c.t_start,
                t_end=c.t_end,
                thumbnail_url=store.presigned_url(f"{c.object_key}.thumb.jpg") if c.object_key else None,
                image_url=store.presigned_url(c.object_key) if c.object_key else None,
            )
            for c in rows
        ]


@router.post("/{source_id}/reindex", status_code=202)
def reindex(source_id: uuid.UUID, background: BackgroundTasks, owner: str = Depends(current_owner)):
    with session_scope() as db:
        s = db.get(Source, source_id)
        if not s or s.owner != owner:
            raise HTTPException(404)
        s.status = SourceStatus.PENDING.value
        s.error = None
    _dispatch_ingest(str(source_id), background)
    return {"status": "queued"}


@router.delete("/{source_id}", status_code=204)
def delete_source(source_id: uuid.UUID, owner: str = Depends(current_owner)):
    with session_scope() as db:
        s = db.get(Source, source_id)
        if not s or s.owner != owner:
            raise HTTPException(404)
        get_vector_store().delete_source(str(source_id))
        get_object_store().delete_prefix(f"derived/{source_id}/")
        still_used = db.scalar(select(func.count(Source.id)).where(Source.object_key == s.object_key)) > 1
        if not still_used:
            get_object_store().delete_object(s.object_key)
        db.delete(s)


@assets_router.get("/assets/{key:path}")
def get_derived_asset(key: str):
    clean = key.lstrip("/")
    if not clean.startswith("derived/") or ".." in clean or not clean.endswith((".png", ".jpg", ".jpeg")):
        raise HTTPException(404)
    try:
        data = get_object_store().get_bytes(clean)
    except Exception as e:
        raise HTTPException(404) from e
    media_type = "image/png" if clean.endswith(".png") else "image/jpeg"
    return Response(content=data, media_type=media_type, headers={"Cache-Control": "public, max-age=3600"})
