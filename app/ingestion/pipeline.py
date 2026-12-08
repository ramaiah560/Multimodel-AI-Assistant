"""Ingestion pipeline (runs in the RQ worker):

  S3 raw file -> modality processor -> drafts
     -> images: store crop + thumbnail, vision caption, CLIP embed
     -> all text (prose, tables, transcripts, captions): text embed
     -> Postgres chunks + Qdrant (text_chunks, image_vectors) linked by source_id/chunk_id
"""
from __future__ import annotations

import logging
import tempfile
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import delete

from app.config import get_settings
from app.core import images
from app.core.schemas import ChunkDraft, Modality, SourceStatus
from app.embeddings.models import get_clip_embedder, get_text_embedder
from app.index.qdrant_store import get_vector_store
from app.ingestion.captioner import caption_image
from app.ingestion.processors import PROCESSORS
from app.storage.db import Chunk, Source, session_scope
from app.storage.object_store import get_object_store

log = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.store = get_object_store()
        self.vectors = get_vector_store()

    # ------------------------------------------------------------------------------
    def run(self, source_id: str) -> None:
        with session_scope() as db:
            src = db.get(Source, uuid.UUID(source_id))
            if src is None:
                raise LookupError(source_id)
            src.status, src.error = SourceStatus.PROCESSING.value, None
            info = {"owner": src.owner, "filename": src.filename, "modality": Modality(src.modality),
                    "object_key": src.object_key, "meta": dict(src.meta or {})}
        try:
            n = self._process(source_id, info)
            self._set_status(source_id, SourceStatus.READY, meta=info["meta"] | {"chunks": n})
            log.info("ingested %s (%s chunks)", source_id, n)
        except Exception as exc:  # surface the failure on the source row
            log.exception("ingestion failed for %s", source_id)
            self._set_status(source_id, SourceStatus.FAILED,
                             error=f"{exc}\n{traceback.format_exc(limit=3)}")
            raise

    # ------------------------------------------------------------------------------
    def _process(self, source_id: str, info: dict) -> int:
        self._reset(source_id)  # idempotent re-runs
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / (Path(info["filename"]).name or "upload")
            self.store.download_to(info["object_key"], str(local))
            drafts = PROCESSORS[info["modality"]](local, info["meta"])

        chunk_ids = [str(uuid.uuid4()) for _ in drafts]
        image_keys = self._enrich_images(source_id, drafts, chunk_ids)
        self._persist(source_id, drafts, chunk_ids, image_keys)
        self._index(source_id, info, drafts, chunk_ids, image_keys)
        return len(drafts)

    def _enrich_images(self, source_id: str, drafts: list[ChunkDraft], ids: list[str]) -> dict[int, str]:
        """Store crops/thumbnails and replace each image draft's text with a vision caption."""
        idx = [i for i, d in enumerate(drafts) if d.image_bytes]
        keys: dict[int, str] = {}
        for i in idx:
            key = f"derived/{source_id}/{ids[i]}.png"
            self.store.put_bytes(key, drafts[i].image_bytes, "image/png")
            self.store.put_bytes(f"{key}.thumb.jpg", images.thumbnail(drafts[i].image_bytes), "image/jpeg")
            keys[i] = key

        def caption(i: int) -> tuple[int, str]:
            d = drafts[i]
            return i, caption_image(d.image_bytes, d.kind, hint=d.text)

        with ThreadPoolExecutor(self.settings.caption_concurrency) as pool:
            for i, cap in pool.map(caption, idx):
                original = drafts[i].text.strip()
                drafts[i].meta["source_caption"] = original
                drafts[i].text = f"{original}\n\n{cap}".strip() if original and drafts[i].kind.value == "figure" else cap
        return keys

    def _persist(self, source_id: str, drafts, ids, image_keys) -> None:
        with session_scope() as db:
            for seq, (cid, d) in enumerate(zip(ids, drafts)):
                db.add(Chunk(id=uuid.UUID(cid), source_id=uuid.UUID(source_id), seq=seq, kind=d.kind.value,
                             text=d.text, page=d.page, t_start=d.t_start, t_end=d.t_end,
                             object_key=image_keys.get(seq), meta=d.meta))

    def _index(self, source_id: str, info: dict, drafts, ids, image_keys) -> None:
        text_emb, clip = get_text_embedder(), get_clip_embedder()
        self.vectors.ensure_collections(text_emb.dim, clip.dim)

        def payload(i: int, d: ChunkDraft, with_text: bool = True) -> dict:
            p = {"source_id": source_id, "owner": info["owner"], "filename": info["filename"],
                 "kind": d.kind.value, "page": d.page, "t_start": d.t_start, "t_end": d.t_end,
                 "object_key": image_keys.get(i)}
            if with_text:
                p["text"] = d.text
            return p

        text_idx = [i for i, d in enumerate(drafts) if d.text.strip()]
        self.vectors.upsert(self.settings.text_collection, [ids[i] for i in text_idx],
                            text_emb.embed_documents([drafts[i].text for i in text_idx]),
                            [payload(i, drafts[i]) for i in text_idx])

        img_idx = [i for i, d in enumerate(drafts) if d.image_bytes]
        for start in range(0, len(img_idx), 32):  # bounded memory for 300-slide decks
            batch = img_idx[start:start + 32]
            vecs = clip.embed_images([images.load(drafts[i].image_bytes) for i in batch])
            self.vectors.upsert(self.settings.image_collection, [ids[i] for i in batch], vecs,
                                [payload(i, drafts[i], with_text=False) | {"text": drafts[i].text[:1000]}
                                 for i in batch])

    # ------------------------------------------------------------------------------
    def _reset(self, source_id: str) -> None:
        self.vectors.delete_source(source_id)
        self.store.delete_prefix(f"derived/{source_id}/")
        with session_scope() as db:
            db.execute(delete(Chunk).where(Chunk.source_id == uuid.UUID(source_id)))

    @staticmethod
    def _set_status(source_id: str, status: SourceStatus, error: str | None = None, meta: dict | None = None):
        with session_scope() as db:
            src = db.get(Source, uuid.UUID(source_id))
            src.status, src.error = status.value, error
            if meta is not None:
                src.meta = meta
