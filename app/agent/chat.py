"""Chat agent: plan -> (tools via MCP)* -> answer, with memory and a human approval gate.

`run()` yields events for SSE; A2A consumes the same events:
  conversation, tool, token, citations, approval, done
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Literal

import jsonschema
from pydantic import BaseModel, ValidationError
from sqlalchemy import select

from app.agent.hub import ToolHub, ToolSpec
from app.agent.prompts import CHAT_SYSTEM, PLANNER_SYSTEM
from app.config import get_settings
from app.core import images
from app.core.schemas import QueryInput
from app.llm.base import LLM, TextPart
from app.query.pipeline import QueryPipeline
from app.services import approvals, sources
from app.services.approvals import LOCAL
from app.storage.db import Conversation, Message, session_scope
from app.storage.object_store import get_object_store

log = logging.getLogger(__name__)
HISTORY_MESSAGES = 12
HISTORY_CHARS = 1500
HIDDEN_TOOLS = {"search_documents"}  # the "documents" action does this better: images and citations


class Decision(BaseModel):
    action: Literal["reply", "documents", "tool"]
    question: str = ""
    use_last_image: bool = False
    tool: str = ""
    arguments: dict = {}


def parse_decision(text: str) -> Decision | None:
    """First valid decision object in the model's reply, or None."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            return Decision.model_validate(decoder.raw_decode(text[m.start():])[0])
        except (json.JSONDecodeError, ValidationError):
            continue
    return None


class ChatAgent:
    def __init__(self, pipeline: QueryPipeline | None = None, llm: LLM | None = None,
                 hub_factory: Callable[[str], ToolHub] = ToolHub) -> None:
        self.pipeline = pipeline or QueryPipeline()
        self.llm = llm or self.pipeline.llm
        self.hub_factory = hub_factory

    # ---- storage ----------------------------------------------------------------
    def _open(self, owner: str, conversation_id: str | None, external_ref: str | None, title: str) -> uuid.UUID:
        with session_scope() as db:
            conv = None
            if conversation_id:
                conv = db.get(Conversation, sources.as_uuid(conversation_id))
                if not conv or conv.owner != owner:
                    raise LookupError("conversation not found")
            elif external_ref:
                conv = db.scalar(select(Conversation).where(
                    Conversation.owner == owner, Conversation.external_ref == external_ref))
            if conv is None:
                conv = Conversation(owner=owner, title=title[:80] or "New chat", external_ref=external_ref)
                db.add(conv)
                db.flush()
            conv.updated_at = datetime.now(UTC)
            return conv.id

    @staticmethod
    def _save(conv_id: uuid.UUID, role: str, content: str, **meta) -> None:
        with session_scope() as db:
            db.add(Message(conversation_id=conv_id, role=role, content=content, meta=meta))

    @staticmethod
    def _history(conv_id: uuid.UUID) -> tuple[str, str | None]:
        """Recent messages as text, and the storage key of the latest image."""
        with session_scope() as db:
            rows = db.scalars(select(Message).where(Message.conversation_id == conv_id)
                              .order_by(Message.created_at.desc()).limit(HISTORY_MESSAGES)).all()
        lines, image_key = [], None
        for m in rows:  # newest first
            image_key = image_key or m.meta.get("image_key")
            note = " [attached an image]" if m.meta.get("image_key") else ""
            lines.append(f"{m.role.upper()}{note}: {m.content[:HISTORY_CHARS]}")
        return "\n".join(reversed(lines)) or "(none)", image_key

    # ---- planning ---------------------------------------------------------------
    def _plan(self, context: str, tools: list[ToolSpec], has_sources: bool) -> Decision:
        listing = "\n".join(
            f"- {t.full_name}{' [approval]' if t.needs_approval else ''}: {t.description} "
            f"arguments: {json.dumps(t.schema.get('properties', {}))[:600]}"
            for t in tools if not (t.server == LOCAL and t.name in HIDDEN_TOOLS))
        prompt = f"TOOLS\n{listing}\n\nThe person has files: {'yes' if has_sources else 'no'}\n\n{context}"
        decision = parse_decision(
            self.llm.complete(PLANNER_SYSTEM, [TextPart(prompt)], max_tokens=1500, temperature=0.0))
        if decision is None:
            log.warning("planner returned no valid decision; using a safe default")
            decision = Decision(action="documents" if has_sources else "reply")
        return decision

    def _request_approval(self, owner: str, tool: ToolSpec, args: dict, origin: str,
                          conv_id: uuid.UUID, task_ref: str | None) -> dict:
        kw = {"conversation_id": conv_id, "task_ref": task_ref}
        if tool.server == LOCAL:
            return approvals.request_delete(owner, args["source_id"], origin, **kw)
        return approvals.request(owner, tool.name, args, f"Run {tool.name} on the {tool.server} server.",
                                 origin, server=tool.server, **kw)

    # ---- one turn ---------------------------------------------------------------
    def run(self, owner: str, message: str, *, conversation_id: str | None = None,
            image: bytes | None = None, source_ids: list[str] | None = None, origin: str = "chat",
            external_ref: str | None = None, task_ref: str | None = None) -> Iterator[dict]:
        message = message.strip()
        if not message and not image:
            raise ValueError("write a message or attach an image")
        png = images.prepare_for_llm(image)[0] if image else None  # also rejects files that aren't images
        message = message or "What is in this image?"

        conv_id = self._open(owner, conversation_id, external_ref, message)
        history, last_image_key = self._history(conv_id)
        meta = {}
        if png:
            meta["image_key"] = f"derived/chat/{conv_id}/{uuid.uuid4()}.png"
            get_object_store().put_bytes(meta["image_key"], png, "image/png")
        self._save(conv_id, "user", message, **meta)
        yield {"type": "conversation", "conversation_id": str(conv_id)}

        if png:  # a new image always goes to the multimodal pipeline
            yield from self._documents(conv_id, owner, message, png, source_ids)
            return

        hub = self.hub_factory(owner)
        tools = hub.list_tools()
        by_name = {t.full_name: t for t in tools}
        has_sources = bool(sources.list_sources(owner))
        results: list[str] = []
        done: set[str] = set()

        def context() -> str:
            found = "\n\n".join(results) or "(none yet)"
            return f"CHAT SO FAR\n{history}\n\nTOOL RESULTS\n{found}\n\nLATEST MESSAGE\n{message}"

        for _ in range(get_settings().agent_max_steps):
            d = self._plan(context(), tools, has_sources)
            if d.action == "documents":
                img = get_object_store().get_bytes(last_image_key) if d.use_last_image and last_image_key else None
                yield from self._documents(conv_id, owner, d.question or message, img, source_ids)
                return
            if d.action == "reply":
                break

            tool = by_name.get(d.tool)
            call_key = json.dumps([d.tool, d.arguments], sort_keys=True)
            if call_key in done:  # the model is repeating itself
                break
            done.add(call_key)
            try:
                if tool is None:
                    raise ValueError("no such tool")
                jsonschema.validate(d.arguments, tool.schema)
                if tool.needs_approval:
                    a = self._request_approval(owner, tool, d.arguments, origin, conv_id, task_ref)
                    text = f"I need your approval first. {a['summary']}"
                    self._save(conv_id, "assistant", text, approval_id=a["id"])
                    yield {"type": "token", "text": text}
                    yield {"type": "approval", "approval": a}
                    yield {"type": "done"}
                    return
                yield {"type": "tool", "name": tool.full_name}
                output = hub.call(tool.server, tool.name, d.arguments)
            except jsonschema.ValidationError as e:
                output = f"ERROR: invalid arguments: {e.message[:300]}"
            except Exception as e:  # noqa: BLE001 - the model sees the error and can recover
                output = f"ERROR: {str(e)[:300]}"
            results.append(f"<result tool={d.tool!r}>\n{output}\n</result>")

        chunks: list[str] = []
        for token in self.llm.stream(CHAT_SYSTEM, [TextPart(context())]):
            chunks.append(token)
            yield {"type": "token", "text": token}
        self._save(conv_id, "assistant", "".join(chunks))
        yield {"type": "done"}

    def _documents(self, conv_id: uuid.UUID, owner: str, question: str, image: bytes | None,
                   source_ids: list[str] | None) -> Iterator[dict]:
        yield {"type": "tool", "name": "search_documents"}
        chunks: list[str] = []
        citations: list[dict] = []
        q = QueryInput(owner=owner, question=question, image_bytes=image, source_ids=source_ids)
        for ev in self.pipeline.stream(q):
            if ev["type"] == "token":
                chunks.append(ev["text"])
                yield ev
            elif ev["type"] == "citations":
                citations = ev["citations"]
                yield ev
        self._save(conv_id, "assistant", "".join(chunks), citations=citations)
        yield {"type": "done"}
