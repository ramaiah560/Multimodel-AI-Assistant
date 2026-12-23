"""Ask a question by text or voice, optionally with an image. JSON or SSE stream."""
from __future__ import annotations

import json
from functools import lru_cache

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.responses import StreamingResponse

from app.api.deps import current_owner, require_ws_session
from app.core.schemas import QueryInput, QueryResponse
from app.query.pipeline import QueryPipeline
from app.voice.session import VoiceSession

router = APIRouter(prefix="/v1", tags=["query"])


@lru_cache
def get_pipeline() -> QueryPipeline:
    return QueryPipeline()


def _input(owner: str, question: str | None, audio: UploadFile | None, image: UploadFile | None,
           source_ids: str | None) -> QueryInput:
    audio_bytes = audio.file.read() if audio else b""
    image_bytes = image.file.read() if image else b""
    if not (question and question.strip()) and not audio_bytes and not image_bytes:
        raise HTTPException(422, "provide `question`, `audio` or `image`")
    return QueryInput(owner=owner, question=question,
                      audio_bytes=audio_bytes or None,
                      image_bytes=image_bytes or None,
                      source_ids=[s for s in (source_ids or "").split(",") if s] or None)


@router.post("/query", response_model=QueryResponse)
def query(question: str | None = Form(None), audio: UploadFile | None = File(None),
          image: UploadFile | None = File(None), source_ids: str | None = Form(None),
          speak: bool = Form(False), owner: str = Depends(current_owner)):
    try:
        return get_pipeline().answer(_input(owner, question, audio, image, source_ids), speak=speak)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@router.post("/query/stream")
def query_stream(question: str | None = Form(None), audio: UploadFile | None = File(None),
                 image: UploadFile | None = File(None), source_ids: str | None = Form(None),
                 owner: str = Depends(current_owner)):
    q = _input(owner, question, audio, image, source_ids)

    def sse():
        try:
            for ev in get_pipeline().stream(q):
                yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
        except ValueError as e:
            yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


@router.websocket("/voice")
async def voice(ws: WebSocket):
    session = require_ws_session(ws)
    if session is None:
        await ws.close(code=1008)
        return
    await VoiceSession(ws, owner=session.username).run()
