"""Prompt assembly for the answering LLM."""
from __future__ import annotations

from app.core.hits import Hit
from app.query.citations import locator

ANSWER_SYSTEM = """You answer questions about the user's own material: documents, slides,
tables, charts, photos, whiteboards, receipts and audio/video transcripts.

Rules:
- Use ONLY the provided sources and images. If they do not contain the answer, say so plainly.
- Cite every factual claim inline with the source labels exactly as given: [S1], [I2], or [S1, S3].
- Text sources are [S#]; attached images are [I#]. Read values directly off charts/tables in
  images when needed and cite the image.
- For numbers, quote them exactly with units; show short arithmetic if you combine values.
- Mention where something is (slide/page, timestamp) when it helps the user find it.
- Be concise. When the reply will be spoken, prefer short sentences and no tables.
"""


def build_text_context(hits: list[Hit]) -> str:
    if not hits:
        return "No text sources were retrieved."
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[S{i}] ({h.kind}, {locator(h)})\n{h.text.strip()}")
    return "SOURCES\n\n" + "\n\n---\n\n".join(blocks)


def image_label(i: int, h: Hit) -> str:
    return f"[I{i}] {h.kind} from {locator(h)}"
