"""Hybrid retrieval over both indexes.

  text query  -> text_chunks   (prose, tables, transcript windows, image captions)
  text query  -> image_vectors (CLIP text tower: "the bar chart of Q3 revenue")
  user image  -> image_vectors (CLIP image tower: "find the slide that looks like this")

Images reach the LLM by two routes: a direct CLIP hit, or a caption hit in the text
index whose object_key points at the pixels. Both are fused with RRF, top 1-3 kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.config import get_settings
from app.core import images
from app.core.hits import Hit
from app.embeddings.models import get_clip_embedder, get_text_embedder
from app.index.qdrant_store import get_vector_store
from app.retrieval.fusion import rrf

IMAGE_KINDS = {"figure", "page", "image"}


@dataclass
class RetrievalResult:
    text_hits: list[Hit] = field(default_factory=list)   # go into the prompt as [S#]
    image_hits: list[Hit] = field(default_factory=list)  # pixels go to the LLM as [I#]


class HybridRetriever:
    def __init__(self) -> None:
        self.s = get_settings()
        self.vs = get_vector_store()

    def retrieve(self, question: str, owner: str, query_image: bytes | None = None,
                 source_ids: list[str] | None = None) -> RetrievalResult:
        s, n = self.s, self.s.retrieval_candidates
        text_emb, clip = get_text_embedder(), get_clip_embedder()

        text_hits = self.vs.search(s.text_collection, text_emb.embed_query(question), owner, n, source_ids)
        clip_text_hits = self.vs.search(s.image_collection, clip.embed_text(question), owner, n, source_ids)
        clip_img_hits: list[Hit] = []
        if query_image:
            vec = clip.embed_images([images.load(query_image)])[0]
            clip_img_hits = self.vs.search(s.image_collection, vec, owner, n, source_ids)

        # ---- text context: top-k by text similarity (captions included) ----------
        context = text_hits[: s.top_k_text]

        # ---- images: fuse CLIP(text), CLIP(image) and caption hits ------------------
        caption_hits = [h for h in text_hits if h.kind in IMAGE_KINDS and h.object_key]
        by_id: dict[str, Hit] = {}
        for h in clip_text_hits + clip_img_hits + caption_hits:
            by_id.setdefault(h.chunk_id, h)
        rankings = [[h.chunk_id for h in clip_text_hits],
                    [h.chunk_id for h in caption_hits]]
        weights = [1.0, 1.5]  # a caption match is usually more precise than raw CLIP
        if clip_img_hits:
            rankings.append([h.chunk_id for h in clip_img_hits])
            weights.append(2.0)  # user explicitly showed us an image
        fused = rrf(rankings, weights=weights)

        chosen: list[Hit] = []
        seen_keys: set[str] = set()
        for cid, _score in fused:
            h = by_id[cid]
            if h.object_key and h.object_key not in seen_keys:
                chosen.append(h)
                seen_keys.add(h.object_key)
            if len(chosen) >= s.top_k_images:
                break
        return RetrievalResult(text_hits=context, image_hits=chosen)
