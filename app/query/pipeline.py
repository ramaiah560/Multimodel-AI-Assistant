"""Query pipeline:

  1. question as text, or voice -> Whisper; optional user image
  2. hybrid retrieval (text index + CLIP index)
  3. question + retrieved text + top 1-3 actual images (+ user image) -> multimodal LLM
  4. answer with [S#]/[I#] markers -> citations (page, timestamp, thumbnail)

`answer()` returns one response; `stream()` yields events for SSE and the voice loop.
"""
from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import dataclass

from app.core import images
from app.core.schemas import QueryInput, QueryResponse
from app.core.timing import StageTimer
from app.llm.base import ImagePart, Part, TextPart
from app.llm.providers import get_answer_llm
from app.query.citations import extract_citations
from app.query.prompts import ANSWER_SYSTEM, build_text_context, image_label
from app.retrieval.retriever import HybridRetriever, RetrievalResult
from app.speech.stt import get_ingest_stt
from app.storage.object_store import get_object_store


@dataclass
class Prepared:
    question: str
    retrieval: RetrievalResult
    parts: list[Part]
    timer: StageTimer


class QueryPipeline:
    def __init__(self, voice_mode: bool = False) -> None:
        self.retriever = HybridRetriever()
        self.store = get_object_store()
        self.llm = get_answer_llm()
        self.voice_mode = voice_mode

    def prepare(self, q: QueryInput, timer: StageTimer | None = None) -> Prepared:
        timer = timer or StageTimer()
        question = (q.question or "").strip()
        if q.audio_bytes:
            with timer.stage("stt"):
                question = get_ingest_stt().transcribe_upload(q.audio_bytes)
        if not question and not q.image_bytes:
            raise ValueError("ask a question by text or voice, or attach an image")
        question = question or "What is in this image, and how does it relate to my material?"

        with timer.stage("retrieve"):
            r = self.retriever.retrieve(question, q.owner, q.image_bytes, q.source_ids)

        with timer.stage("load_images"):
            parts: list[Part] = [TextPart(build_text_context(r.text_hits))]
            for i, h in enumerate(r.image_hits, 1):
                data, mime = images.prepare_for_llm(self.store.get_bytes(h.object_key))
                parts += [TextPart(image_label(i, h)), ImagePart(data, mime)]
            if q.image_bytes:
                data, mime = images.prepare_for_llm(q.image_bytes)
                parts += [TextPart("Image attached directly by the user with this question (no [I#] label; do not cite with [I#]):"),
                          ImagePart(data, mime)]
            style = "\n(The answer will be read aloud.)" if self.voice_mode else ""
            parts.append(TextPart(f"QUESTION: {question}{style}"))
        return Prepared(question, r, parts, timer)

    def _citations(self, answer: str, r: RetrievalResult):
        return extract_citations(answer, r.text_hits, r.image_hits, url_for=self.store.presigned_url)

    # ---- non-streaming ---------------------------------------------------------------
    def answer(self, q: QueryInput, speak: bool = False) -> QueryResponse:
        p = self.prepare(q)
        with p.timer.stage("llm"):
            text = self.llm.complete(ANSWER_SYSTEM, p.parts)
        audio = None
        if speak:
            from app.query.citations import strip_markers
            from app.speech.tts import get_tts
            with p.timer.stage("tts"):
                audio = base64.b64encode(get_tts().synthesize_wav(strip_markers(text))).decode()
        return QueryResponse(question=p.question, answer=text, citations=self._citations(text, p.retrieval),
                             timings_ms=p.timer.total(), audio_b64_wav=audio)

    # ---- streaming -------------------------------------------------------------------
    def stream(self, q: QueryInput, timer: StageTimer | None = None) -> Iterator[dict]:
        p = self.prepare(q, timer)
        yield {"type": "question", "text": p.question}
        chunks: list[str] = []
        for token in self.llm.stream(ANSWER_SYSTEM, p.parts):
            p.timer.mark("first_token")
            chunks.append(token)
            yield {"type": "token", "text": token}
        answer = "".join(chunks)
        yield {"type": "citations",
               "citations": [c.model_dump() for c in self._citations(answer, p.retrieval)]}
        yield {"type": "done", "timings_ms": p.timer.total()}
