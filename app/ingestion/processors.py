"""One processor per modality. Each turns a local file into ChunkDrafts.

Drafts that carry image_bytes are captioned + CLIP-embedded later by the pipeline,
so processors stay free of LLM calls and are easy to test in isolation.
"""
from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from app.config import get_settings
from app.core.router import RejectedInput
from app.core.schemas import ChunkDraft, ChunkKind, Modality
from app.ingestion.chunking import chunk_segments, split_text
from app.speech.stt import get_ingest_stt, probe_duration_s, to_wav_16k_mono

Processor = Callable[[Path, dict], list[ChunkDraft]]


# ---- text ------------------------------------------------------------------------
def process_text(path: Path, meta: dict) -> list[ChunkDraft]:
    s = get_settings()
    text = path.read_text(encoding="utf-8", errors="replace")
    return [ChunkDraft(kind=ChunkKind.TEXT, text=t)
            for t in split_text(text, s.text_chunk_chars, s.text_chunk_overlap)]


# ---- image -----------------------------------------------------------------------
def process_image(path: Path, meta: dict) -> list[ChunkDraft]:
    # Caption is produced by the pipeline's vision step; whiteboard text, chart values,
    # receipt line items all come out of that caption.
    return [ChunkDraft(kind=ChunkKind.IMAGE, image_bytes=path.read_bytes())]


# ---- audio / video ----------------------------------------------------------------
def process_audio(path: Path, meta: dict) -> list[ChunkDraft]:
    s = get_settings()
    duration = probe_duration_s(path)
    if duration > s.max_audio_minutes * 60:
        raise RejectedInput(f"audio is {duration/60:.0f} min; limit {s.max_audio_minutes}", 413)
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        to_wav_16k_mono(path, wav)  # also strips the video track
        segments, info = get_ingest_stt().transcribe_file(wav)
    meta.update(info)
    return chunk_segments(segments, s.audio_chunk_min_s, s.audio_chunk_max_s)


process_video = process_audio  # stretch: add keyframe sampling -> ChunkKind.PAGE drafts


# ---- PDF (Docling) ----------------------------------------------------------------
def _docling_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = True                      # scanned pages, text inside slides
    opts.do_table_structure = True          # TableFormer -> structured cells
    opts.generate_picture_images = True     # figure crops for the vision step
    opts.generate_page_images = get_settings().pdf_index_page_images
    opts.images_scale = 2.0
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def _png(pil_image) -> bytes:
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()


def process_pdf(path: Path, meta: dict) -> list[ChunkDraft]:
    from docling_core.types.doc import PictureItem, TableItem, TextItem

    s = get_settings()
    doc = _docling_converter().convert(str(path)).document
    n_pages = len(doc.pages)
    if n_pages > s.max_pdf_pages:
        raise RejectedInput(f"PDF has {n_pages} pages; limit {s.max_pdf_pages}", 413)
    meta["pages"] = n_pages

    drafts: list[ChunkDraft] = []
    page_text: dict[int, list[str]] = {}

    for item, _level in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else None
        if isinstance(item, TableItem):
            md = item.export_to_markdown(doc)
            caption = item.caption_text(doc)
            drafts.append(ChunkDraft(kind=ChunkKind.TABLE, page=page,
                                     text=(f"{caption}\n\n{md}" if caption else md),
                                     meta={"table_md": md}))
        elif isinstance(item, PictureItem):
            img = item.get_image(doc)
            if img is None or min(img.size) < 64:  # skip icons / bullets
                continue
            drafts.append(ChunkDraft(kind=ChunkKind.FIGURE, page=page, image_bytes=_png(img),
                                     text=item.caption_text(doc) or ""))
        elif isinstance(item, TextItem) and item.text.strip():
            page_text.setdefault(page or 0, []).append(item.text.strip())

    # Prose is chunked per page so every chunk has exactly one page number to cite.
    for page, parts in sorted(page_text.items()):
        for t in split_text("\n\n".join(parts), s.text_chunk_chars, s.text_chunk_overlap):
            drafts.append(ChunkDraft(kind=ChunkKind.TEXT, text=t, page=page or None))

    # Slides: the whole page is often the "figure". Index it as an image too.
    if s.pdf_index_page_images:
        for page_no, page in doc.pages.items():
            if page.image is not None and page.image.pil_image is not None:
                drafts.append(ChunkDraft(kind=ChunkKind.PAGE, page=page_no,
                                         image_bytes=_png(page.image.pil_image),
                                         text=" ".join(page_text.get(page_no, []))[:500]))
    return drafts


PROCESSORS: dict[Modality, Processor] = {
    Modality.TEXT: process_text,
    Modality.IMAGE: process_image,
    Modality.PDF: process_pdf,
    Modality.AUDIO: process_audio,
    Modality.VIDEO: process_video,
}
