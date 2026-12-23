"""Chat with memory, tools and approvals."""
from __future__ import annotations

import json
import logging
import uuid
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select

from app.agent.chat import ChatAgent
from app.api.deps import current_owner, current_session
from app.services import approvals
from app.services.auth import SessionInfo
from app.storage.db import Conversation, session_scope
from app.storage.object_store import get_object_store

log = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["chat"])


@lru_cache
def get_chat_agent() -> ChatAgent:
    return ChatAgent()


def approving_user(session: SessionInfo = Depends(current_session)) -> str:
    """Approvals require a human browser session (HttpOnly cookie + CSRF token).
    Agent bearer tokens and X-User-Id headers are never accepted here."""
    return session.username


@router.post("/chat")
def chat(message: str = Form("", max_length=20_000), conversation_id: str | None = Form(None),
         image: UploadFile | None = File(None), audio: UploadFile | None = File(None),
         source_ids: str | None = Form(None), owner: str = Depends(current_owner)):
    img = image.file.read() if image else None
    aud = audio.file.read() if audio else None
    if not message.strip() and not img and not aud:
        raise HTTPException(422, "write a message, record one, or attach an image")

    def sse():
        def event(ev: dict) -> str:
            return f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
        try:
            text = message
            if aud:
                from app.speech.stt import get_ingest_stt
                text = f"{message} {get_ingest_stt().transcribe_upload(aud)}".strip()
                yield event({"type": "transcript", "text": text})
            for ev in get_chat_agent().run(
                    owner, text, conversation_id=conversation_id, image=img,
                    source_ids=[s for s in (source_ids or "").split(",") if s] or None):
                yield event(ev)
        except (ValueError, LookupError) as e:
            yield event({"type": "error", "message": str(e)})
        except Exception:
            log.exception("chat turn failed")
            yield event({"type": "error", "message": "The assistant could not answer. Check the server log."})

    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _owned(db, conversation_id: uuid.UUID, owner: str) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if not conv or conv.owner != owner:
        raise HTTPException(404)
    return conv


@router.get("/conversations")
def list_conversations(owner: str = Depends(current_owner)):
    with session_scope() as db:
        rows = db.scalars(select(Conversation).where(Conversation.owner == owner)
                          .order_by(Conversation.updated_at.desc()).limit(100)).all()
        return [{"id": str(c.id), "title": c.title} for c in rows]


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: uuid.UUID, owner: str = Depends(current_owner)):
    store = get_object_store()
    with session_scope() as db:
        conv = _owned(db, conversation_id, owner)
        out = []
        for m in conv.messages:
            key, aid = m.meta.get("image_key"), m.meta.get("approval_id")
            out.append({"role": m.role, "content": m.content, "citations": m.meta.get("citations", []),
                        "image_url": store.presigned_url(key) if key else None,
                        "approval": approvals.get(owner, aid) if aid else None})
        return {"id": str(conv.id), "title": conv.title, "messages": out}


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: uuid.UUID, owner: str = Depends(current_owner)):
    with session_scope() as db:
        db.delete(_owned(db, conversation_id, owner))
    get_object_store().delete_prefix(f"derived/chat/{conversation_id}/")


@router.get("/approvals")
def pending_approvals(owner: str = Depends(current_owner)):
    return approvals.list_pending(owner)


@router.get("/approvals/history")
def approval_history(limit: int = 100, owner: str = Depends(current_owner)):
    return approvals.list_history(owner, limit=limit)


@router.get("/metrics")
def llm_metrics(owner: str = Depends(current_owner)):
    _ = owner
    from app.core.observability import summarize_llm_usage

    return summarize_llm_usage()


class DecisionIn(BaseModel):
    decision: Literal["approve", "reject"]


@router.post("/approvals/{approval_id}")
def decide(approval_id: uuid.UUID, body: DecisionIn, owner: str = Depends(approving_user)):
    try:
        return approvals.decide(owner, approval_id, body.decision == "approve")
    except approvals.ApprovalError as e:
        raise HTTPException(404 if "not found" in str(e) else 409, str(e)) from e
