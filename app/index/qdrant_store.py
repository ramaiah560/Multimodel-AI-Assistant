"""Two Qdrant collections linked by source_id / chunk_id:

  text_chunks    text embeddings of prose, tables, transcripts AND image captions
  image_vectors  CLIP/SigLIP embeddings of the pixels (figures, pages, photos)

A figure therefore lives in both: its caption is findable by meaning, its pixels by
visual similarity, and both point at the same chunk_id / object_key.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import get_settings
from app.core.hits import Hit


class VectorStore:
    def __init__(self) -> None:
        s = get_settings()
        url = (s.qdrant_url or "").strip()
        self._is_local = url == ":memory:" or url in ("local", "disk")
        if url == ":memory:":
            self.client = QdrantClient(location=":memory:")
        elif url in ("local", "disk"):
            Path(s.qdrant_path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=s.qdrant_path)
        else:
            self.client = QdrantClient(url=url, api_key=s.qdrant_api_key)
        self.text_col = s.text_collection
        self.image_col = s.image_collection

    def ensure_collections(self, text_dim: int, image_dim: int) -> None:
        for name, dim in ((self.text_col, text_dim), (self.image_col, image_dim)):
            if not self.client.collection_exists(name):
                self.client.create_collection(
                    name, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))
                if not self._is_local:
                    for field in ("owner", "source_id", "kind"):
                        self.client.create_payload_index(name, field, qm.PayloadSchemaType.KEYWORD)

    # ---- write -------------------------------------------------------------
    def upsert(self, collection: str, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        if not ids:
            return
        points = [qm.PointStruct(id=i, vector=v, payload=p) for i, v, p in zip(ids, vectors, payloads)]
        for start in range(0, len(points), 256):
            self.client.upsert(collection, points=points[start:start + 256], wait=True)

    def delete_source(self, source_id: str) -> None:
        flt = qm.Filter(must=[qm.FieldCondition(key="source_id", match=qm.MatchValue(value=source_id))])
        for col in (self.text_col, self.image_col):
            if self.client.collection_exists(col):
                self.client.delete(col, points_selector=qm.FilterSelector(filter=flt), wait=True)

    # ---- read ----------------------------------------------------------------
    def search(self, collection: str, vector: list[float], owner: str, limit: int,
               source_ids: list[str] | None = None) -> list[Hit]:
        if not self.client.collection_exists(collection):
            return []
        must: list[qm.Condition] = [qm.FieldCondition(key="owner", match=qm.MatchValue(value=owner))]
        if source_ids:
            must.append(qm.FieldCondition(key="source_id", match=qm.MatchAny(any=source_ids)))
        res = self.client.query_points(collection, query=vector, limit=limit,
                                       query_filter=qm.Filter(must=must), with_payload=True)
        return [Hit.from_payload(p.id, p.score, p.payload or {}) for p in res.points]


@lru_cache
def get_vector_store() -> VectorStore:
    return VectorStore()
