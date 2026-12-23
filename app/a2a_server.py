"""A2A server: other agents can hand this assistant a task.

  GET  /.well-known/agent-card.json   what it can do (public)
  POST /a2a                           JSON-RPC (bearer token from AGENT_TOKENS)

If a task needs approval it stops at INPUT_REQUIRED. The calling agent cannot approve: a person
does that in the web page, and the agent then sends any message on the same task to get the outcome.
"""
from __future__ import annotations

import asyncio

from a2a.helpers import (
    get_message_text,
    get_raw_parts,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import add_a2a_routes_to_fastapi, create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import DatabaseTaskStore, TaskUpdater
from a2a.server.tasks.task_store import TaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    Role,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from fastapi import FastAPI

from app.config import get_settings
from app.services import approvals
from app.storage.db import async_engine


def build_agent_card() -> AgentCard:
    return AgentCard(
        name="Multimodal Assistant",
        description="Answers questions about a person's documents, images, audio and video, with citations.",
        version="0.2.0",
        supported_interfaces=[AgentInterface(url=f"{get_settings().public_base_url.rstrip('/')}/a2a",
                                             protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain", "image/png", "image/jpeg"],
        default_output_modes=["text/plain"],
        security_schemes={"agent_token": SecurityScheme(
            http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer"))},
        security_requirements=[SecurityRequirement(schemes={"agent_token": StringList()})],
        skills=[
            AgentSkill(id="document_qa", name="Answer from documents", tags=["rag", "multimodal"],
                       description="Answers with the page, timestamp or image each fact came from.",
                       examples=["What does slide 14 say about validation loss?"]),
            AgentSkill(id="manage_library", name="Manage files", tags=["files", "human-approval"],
                       description="Lists files. Deletes one only after its owner approves.",
                       examples=["List my files", "Delete old-notes.pdf"]),
        ])


class AssistantExecutor(AgentExecutor):
    def __init__(self, get_agent) -> None:
        self.get_agent = get_agent

    def _run(self, owner: str, text: str, image: bytes | None, context_id: str, task_id: str):
        out, citations, approval = [], [], None
        for ev in self.get_agent().run(owner, text, image=image, origin="a2a",
                                       external_ref=context_id, task_ref=task_id):
            if ev["type"] == "token":
                out.append(ev["text"])
            elif ev["type"] == "citations":
                citations = ev["citations"]
            elif ev["type"] == "approval":
                approval = ev["approval"]
        answer = "".join(out)
        if citations:
            answer += "\n\nSources:\n" + "\n".join(
                f"[{c['label']}] {c['filename']}" + (f" p.{c['page']}" if c.get("page") else "")
                + (f" @ {c['timestamp']}" if c.get("timestamp") else "") for c in citations)
        return answer, approval

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        owner = context.call_context.user.user_name
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        def msg(text: str):
            return new_text_message(text, role=Role.ROLE_AGENT, context_id=context.context_id,
                                    task_id=context.task_id)

        if context.current_task is None:
            task = new_task_from_user_message(context.message)
            task.id, task.context_id = context.task_id, context.context_id
            await event_queue.enqueue_event(task)
        elif a := await asyncio.to_thread(approvals.for_task, owner, context.task_id):
            await self._report(updater, a, msg)
            return
        await updater.start_work()
        raw = get_raw_parts(context.message.parts)
        try:
            answer, approval = await asyncio.to_thread(
                self._run, owner, get_message_text(context.message), raw[0] if raw else None,
                context.context_id, context.task_id)
        except ValueError as e:
            await updater.failed(msg(str(e)))
            return
        if approval:
            await self._report(updater, approval, msg)
            return
        await updater.add_artifact([new_text_part(answer)], name="answer")
        await updater.complete()

    @staticmethod
    async def _report(updater: TaskUpdater, a: dict, msg) -> None:
        status = a["status"]
        if status == "completed":
            await updater.add_artifact([new_text_part(a["result"])], name="result")
            await updater.complete()
        elif status == "failed":
            await updater.failed(msg(a["result"]))
        elif status == "needs_checking":
            await updater.failed(msg(a["result"] or "Action interrupted on restart; needs checking."))
        elif status in ("rejected", "expired"):
            await updater.reject(msg(a["result"] or "The approval request expired. Nothing was changed."))
        else:
            await updater.requires_input(msg(
                f"Waiting for the owner to approve in the web page: {a['summary']} "
                "Send a message on this task to check again."))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        owner = context.call_context.user.user_name
        a = await asyncio.to_thread(approvals.for_task, owner, context.task_id)
        if a and a["status"] == "pending":
            await asyncio.to_thread(approvals.decide, owner, a["id"], False)
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


class DynamicDatabaseTaskStore(TaskStore):
    """Delegates to a2a-sdk's DatabaseTaskStore bound to the current DATABASE_URL engine."""

    def __init__(self) -> None:
        self._inner: DatabaseTaskStore | None = None

    def bind(self) -> DatabaseTaskStore:
        eng = async_engine()
        if self._inner is None or self._inner.engine is not eng:
            self._inner = DatabaseTaskStore(engine=eng, create_table=True)
        return self._inner

    async def initialize(self) -> None:
        await self.bind().initialize()

    async def save(self, task, context) -> None:
        store = self.bind()
        await store.initialize()
        await store.save(task, context)

    async def get(self, task_id: str, context):
        store = self.bind()
        await store.initialize()
        return await store.get(task_id, context)

    async def list(self, params, context):
        store = self.bind()
        await store.initialize()
        return await store.list(params, context)

    async def delete(self, task_id: str, context) -> None:
        store = self.bind()
        await store.initialize()
        await store.delete(task_id, context)


_task_store = DynamicDatabaseTaskStore()


def configure_a2a_store() -> DynamicDatabaseTaskStore:
    """Bind the DatabaseTaskStore wrapper to the current DATABASE_URL async engine."""
    _task_store.bind()
    return _task_store


def add_a2a(app: FastAPI, get_agent) -> None:
    card = build_agent_card()
    handler = DefaultRequestHandler(AssistantExecutor(get_agent), _task_store, card)
    add_a2a_routes_to_fastapi(app, agent_card_routes=create_agent_card_routes(card),
                              jsonrpc_routes=create_jsonrpc_routes(handler, "/a2a"))
