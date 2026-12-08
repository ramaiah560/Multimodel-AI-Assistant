"""Vision step: a detailed, *searchable* caption for every image/figure/page.

The caption is what makes charts and photos answerable through plain text retrieval,
so the prompt asks for values, labels and verbatim text rather than a vague summary.
"""
from __future__ import annotations

from app.core import images
from app.core.schemas import ChunkKind
from app.llm.base import ImagePart, TextPart
from app.llm.providers import get_vision_llm

CAPTION_SYSTEM = """You write retrieval captions for images extracted from documents, slides,
lecture whiteboards, invoices and receipts. Be exhaustive and literal; never speculate.

Return plain text with these sections when they apply:
TYPE: chart | table | diagram | slide | whiteboard | photo | screenshot | receipt | invoice | other
SUMMARY: one or two sentences on what it shows.
TEXT: every legible word/number, verbatim, in reading order (titles, labels, handwriting).
DATA: for charts - chart type, axes with units, every series and its values or trend,
      max/min points. For receipts/invoices - vendor, date, line items with prices, tax, total.
DETAILS: anything else a person might ask about (colours, arrows, relationships, people count).
"""


def caption_image(image_bytes: bytes, kind: ChunkKind, hint: str = "") -> str:
    data, mime = images.prepare_for_llm(image_bytes)
    prompt = f"Image kind: {kind.value}."
    if hint:
        prompt += f"\nNearby text / existing caption from the source (may help):\n{hint[:800]}"
    return get_vision_llm().complete(CAPTION_SYSTEM, [ImagePart(data, mime), TextPart(prompt)],
                                     max_tokens=700, temperature=0.0).strip()
