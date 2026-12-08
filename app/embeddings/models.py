"""Embedding models, loaded once per process.

TextEmbedder  -> chunks, tables, transcripts, captions (bge-small by default)
ClipEmbedder  -> images AND text into one shared space, so a question can find a
                 chart by what it looks like. Swap to SigLIP via
                 CLIP_MODEL=google/siglip-base-patch16-224 (adapter needed) or open_clip.
"""
from __future__ import annotations

from functools import lru_cache

from PIL import Image

from app.config import get_settings


class TextEmbedder:
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer
        s = get_settings()
        self.model = SentenceTransformer(s.text_embed_model, device=s.embed_device)
        self.query_prefix = s.text_query_prefix
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0].tolist()


class ClipEmbedder:
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer
        s = get_settings()
        self.model = SentenceTransformer(s.clip_model, device=s.embed_device)
        self.dim = self.model.get_sentence_embedding_dimension() or 512

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        if not images:
            return []
        return self.model.encode(images, batch_size=16, normalize_embeddings=True).tolist()

    def embed_text(self, text: str) -> list[float]:
        # CLIP's text tower has a 77-token limit; keep the question short.
        return self.model.encode([text[:300]], normalize_embeddings=True)[0].tolist()


@lru_cache
def get_text_embedder() -> TextEmbedder:
    return TextEmbedder()


@lru_cache
def get_clip_embedder() -> ClipEmbedder:
    return ClipEmbedder()
