"""Chat agent, approvals, MCP and A2A, end to end over the real protocols.
Only the models and retrieval are faked."""
import asyncio
import json
import socket
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta

import httpx2
import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.agent.chat import ChatAgent, parse_decision
from app.config import get_settings
from app.core.observability import request_limiter
from app.index.qdrant_store import get_vector_store
from app.llm.base import LLM
from app.query.pipeline import QueryPipeline
from app.services import approvals, auth
from app.storage.db import Approval, Source, _sessionmaker, async_engine, session_scope
from app.storage.object_store import get_object_store
from tests.test_query_pipeline import FakeRetriever, FakeStore, _png

TOKEN = "alice-agent-token-0123456789"
BOB_TOKEN = "bob-agent-token-0123456789abc"
PASSWORD = "correct-horse-battery-staple"


def login_user(client: TestClient, username: str) -> dict:
    """Create a real user session (cookie + CSRF token) without sharing cookie jar across users."""
    r = client.post("/v1/auth/register", json={"username": username, "password": PASSWORD})
    if r.status_code == 409:
        r = client.post("/v1/auth/login", json={"username": username, "password": PASSWORD})
    assert r.status_code in (200, 201), r.text
    token = client.cookies.get(get_settings().session_cookie_name)
    csrf = r.json()["csrf_token"]
    client.cookies.clear()
    return {
        "Cookie": f"{get_settings().session_cookie_name}={token}",
        "X-CSRF-Token": csrf,
    }


class ScriptedLLM(LLM):
    """Returns the queued planner decisions; streams a fixed reply."""

    def __init__(self):
        self.decisions, self.prompts = [], []

    def complete(self, system, parts, max_tokens=1024, temperature=0.2):
        self.prompts.append(parts[0].text)
        d = self.decisions.pop(0) if self.decisions else {"action": "reply"}
        return d if isinstance(d, str) else json.dumps(d)

    def stream(self, system, parts, max_tokens=1024, temperature=0.2):
        self.prompts.append(parts[0].text)
        yield from ["Hello ", "[S1]."]


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k, v in {"DATABASE_URL": f"sqlite:///{tmp_path / 't.db'}", "S3_ENDPOINT": "local",
                 "STORAGE_DIR": str(tmp_path / "s"), "QDRANT_URL": ":memory:", "INGEST_INLINE": "true",
                 "AGENT_TOKENS": f"{TOKEN}:alice,{BOB_TOKEN}:bob", "MCP_SERVERS": "[]"}.items():
        monkeypatch.setenv(k, v)
    from app.agent import hub
    from app.api import routes_chat
    caches = (get_settings, _sessionmaker, async_engine, get_object_store, get_vector_store)
    for fn in caches:
        fn.cache_clear()
    hub._listed.clear()
    auth.rate_limiter.reset()
    request_limiter.reset()
    llm = ScriptedLLM()
    pipe = QueryPipeline.__new__(QueryPipeline)
    pipe.retriever, pipe.store, pipe.llm, pipe.voice_mode = FakeRetriever(), FakeStore(), llm, False
    agent = ChatAgent(pipe, llm)
    monkeypatch.setattr(routes_chat, "get_chat_agent", lambda: agent)
    from app.main import app
    with TestClient(app) as client:
        client.llm = llm
        client.users = {"alice": login_user(client, "alice"), "bob": login_user(client, "bob")}
        yield client
    auth.rate_limiter.reset()
    request_limiter.reset()
    for fn in caches:
        fn.cache_clear()


def add_source(owner="alice", name="notes.txt") -> str:
    with session_scope() as db:
        s = Source(owner=owner, filename=name, modality="text", mime="text/plain", sha256=uuid.uuid4().hex,
                   size_bytes=1, object_key=f"raw/{uuid.uuid4()}", status="ready")
        db.add(s)
        db.flush()
        return str(s.id)


def names(client, user="alice"):
    return [s["filename"] for s in client.get("/v1/sources", headers=client.users[user]).json()]


def chat(client, message="hi", user="alice", files=None, **data):
    r = client.post("/v1/chat", headers=client.users[user], data={"message": message, **data}, files=files)
    return [json.loads(x.split("data: ", 1)[1]) for x in r.text.strip().split("\n\n")]


def ask_delete(client, sid, **kw):
    client.llm.decisions = [{"action": "tool", "tool": "delete_source", "arguments": {"source_id": sid}}]
    return next(e for e in chat(client, "delete it", **kw) if e["type"] == "approval")["approval"]


# ---- chat ---------------------------------------------------------------------------
def test_parse_decision_handles_messy_output():
    assert parse_decision('<think>{"action":"tool"}</think>```json\n{"action":"reply"}\n```').action == "reply"
    assert parse_decision("no json") is None
    assert parse_decision('{"action":"explode"}') is None


def test_prompts_guide_delete_routing_and_button_approval():
    from app.agent.prompts import CHAT_SYSTEM, PLANNER_SYSTEM

    assert "permanently remove" in PLANNER_SYSTEM.lower()
    assert "list_sources" in PLANNER_SYSTEM and "delete_source" in PLANNER_SYSTEM
    assert "never route a file-removal request to `documents`" in PLANNER_SYSTEM.lower()
    assert "approve** button" in CHAT_SYSTEM.lower()
    assert "typed message is not" in CHAT_SYSTEM.lower()


def test_chat_remembers_and_cites(env):
    first = chat(env, "My name is Ramaiah")
    cid = first[0]["conversation_id"]
    env.llm.decisions = [{"action": "documents", "question": "ResNet accuracy?"}]
    events = chat(env, "and the accuracy?", conversation_id=cid)
    assert "My name is Ramaiah" in env.llm.prompts[2]
    assert next(e for e in events if e["type"] == "citations")["citations"][0]["page"] == 12
    saved = env.get(f"/v1/conversations/{cid}", headers=env.users["alice"]).json()["messages"]
    assert [m["role"] for m in saved] == ["user", "assistant"] * 2
    assert saved[3]["citations"][0]["label"] == "S1"


def test_tool_results_reach_the_model_through_mcp(env):
    add_source(name="budget.pdf")
    env.llm.decisions = [{"action": "tool", "tool": "list_sources", "arguments": {}}]
    events = chat(env, "what files do I have?")
    assert {"type": "tool", "name": "list_sources"} in events
    assert "budget.pdf" in env.llm.prompts[-1]


def test_image_is_kept_for_follow_ups_and_bad_images_are_refused(env):
    events = chat(env, "what is this?", files={"image": ("a.png", _png(), "image/png")})
    cid = events[0]["conversation_id"]
    assert env.get(f"/v1/conversations/{cid}", headers=env.users["alice"]).json()["messages"][0]["image_url"]
    env.llm.decisions = [{"action": "documents", "question": "colour?", "use_last_image": True}]
    assert chat(env, "which colour?", conversation_id=cid)[-1]["type"] == "done"
    assert chat(env, "x", files={"image": ("a.png", b"nope", "image/png")})[-1]["type"] == "error"


def test_broken_planner_output_still_answers(env):
    env.llm.decisions = ["sorry, I cannot produce json"]
    assert chat(env, "hi")[-1]["type"] == "done"


def test_conversations_are_private(env):
    cid = chat(env, "secret")[0]["conversation_id"]
    bob = env.users["bob"]
    assert env.get("/v1/conversations", headers=bob).json() == []
    assert env.get(f"/v1/conversations/{cid}", headers=bob).status_code == 404
    assert chat(env, "hi", user="bob", conversation_id=cid)[-1]["type"] == "error"


# ---- human approval -------------------------------------------------------------------
def test_delete_waits_for_approval_and_runs_once(env):
    a = ask_delete(env, add_source())
    assert names(env) == ["notes.txt"] and "notes.txt" in a["summary"]
    url = f"/v1/approvals/{a['id']}"
    assert env.post(url, json={"decision": "approve"}).status_code == 401               # session required
    assert env.post(url, headers={"Authorization": f"Bearer {TOKEN}"},
                    json={"decision": "approve"}).status_code == 401                    # agent token cannot approve
    assert env.post(url, headers=env.users["bob"], json={"decision": "approve"}).status_code == 404
    assert names(env) == ["notes.txt"]
    assert env.post(url, headers=env.users["alice"], json={"decision": "approve"}).json()["status"] == "completed"
    assert names(env) == []
    assert env.post(url, headers=env.users["alice"], json={"decision": "approve"}).status_code == 409
    msgs = env.get(f"/v1/conversations/{a['conversation_id']}", headers=env.users["alice"]).json()["messages"]
    assert msgs[1]["approval"]["status"] == "completed" and "Deleted" in msgs[-1]["content"]


def test_reject_and_expiry_change_nothing(env):
    sid = add_source()
    a = ask_delete(env, sid)
    assert env.post(f"/v1/approvals/{a['id']}", headers=env.users["alice"], json={"decision": "reject"}).json()["status"] == "rejected"
    b = ask_delete(env, sid)
    with session_scope() as db:
        db.get(Approval, uuid.UUID(b["id"])).expires_at = datetime.now(UTC) - timedelta(seconds=1)
    assert env.post(f"/v1/approvals/{b['id']}", headers=env.users["alice"], json={"decision": "approve"}).status_code == 409
    assert names(env) == ["notes.txt"]


def test_two_clicks_execute_once(env, monkeypatch):
    a = ask_delete(env, add_source())
    runs = []
    monkeypatch.setattr(approvals, "_execute", lambda o, x: runs.append(1) or time.sleep(0.1) or "ok")
    errors = []

    def click():
        try:
            approvals.decide("alice", a["id"], True)
        except approvals.ApprovalError as e:
            errors.append(e)
    threads = [threading.Thread(target=click) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(runs) == 1 and len(errors) == 5


def test_cannot_request_deleting_someone_elses_file(env):
    sid = add_source(owner="bob", name="bob.txt")
    env.llm.decisions = [{"action": "tool", "tool": "delete_source", "arguments": {"source_id": sid}}]
    assert not [e for e in chat(env, "delete it") if e["type"] == "approval"]
    assert names(env, "bob") == ["bob.txt"]


# ---- live server: MCP and A2A with the official clients --------------------------------
@pytest.fixture
def live(env):
    from app.main import app
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run)
    t.start()
    while not server.started:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join()


def mcp_session(base, fn, token=TOKEN):
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client

    async def go():
        async with (
            httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}) as http,
            Client(streamable_http_client(f"{base}/mcp", http_client=http)) as c,
        ):
            return await fn(c)
    return asyncio.run(go())


def test_agent_endpoints_need_a_token(env):
    for path in ("/mcp", "/a2a"):
        assert env.post(path, json={}).status_code == 401
        assert env.post(path, json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    card = env.get("/.well-known/agent-card.json").json()
    assert card["supportedInterfaces"][0]["url"].endswith("/a2a")


def test_mcp_delete_only_files_a_request(env, live):
    sid = add_source()

    async def flow(c):
        tools = {t.name for t in (await c.list_tools()).tools}
        r = await c.call_tool("delete_source", {"source_id": sid})
        return tools, r.structured_content
    tools, out = mcp_session(live, flow)
    assert tools == {"search_documents", "list_sources", "read_source", "delete_source", "check_approval"}
    assert out["status"] == "approval_required" and names(env) == ["notes.txt"]
    env.post(f"/v1/approvals/{out['approval_id']}", headers=env.users["alice"], json={"decision": "approve"})

    async def check(c):
        return (await c.call_tool("check_approval", {"approval_id": out["approval_id"]})).structured_content
    status = mcp_session(live, check)
    assert status["status"] == "completed" and names(env) == []


def test_mcp_over_stdio(env):
    import os
    import sys

    from mcp import Client, StdioServerParameters
    add_source(name="stdio.txt")

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server"],
                                       env={**os.environ, "MCP_OWNER": "alice"})
        async with Client(params) as c:
            return str(await c.call_tool("list_sources", {}))
    assert "stdio.txt" in asyncio.run(go())


def test_mcp_token_decides_the_user(env, live):
    sid = add_source(name="alice-only.txt")

    async def flow(c):
        return str(await c.call_tool("list_sources", {})), await c.call_tool("read_source", {"source_id": sid})
    listed, read = mcp_session(live, flow, BOB_TOKEN)
    assert "alice-only" not in listed and read.is_error


def test_outside_mcp_tools_need_approval_unless_allowed(env, live, monkeypatch):
    add_source(name="outside.txt")
    cfg = {"name": "other", "url": f"{live}/mcp", "token": TOKEN, "allow_tools": []}

    def use(allow):
        monkeypatch.setenv("MCP_SERVERS", json.dumps([{**cfg, "allow_tools": allow}]))
        get_settings.cache_clear()
        from app.agent import hub
        hub._listed.clear()
        env.llm.decisions = [{"action": "tool", "tool": "other__list_sources", "arguments": {}}]
        return chat(env, "list")
    a = next(e for e in use([]) if e["type"] == "approval")["approval"]
    assert a["server"] == "other"
    done = env.post(f"/v1/approvals/{a['id']}", headers=env.users["alice"], json={"decision": "approve"}).json()
    assert done["status"] == "completed" and "outside.txt" in done["result"]
    assert not [e for e in use(["list_sources"]) if e["type"] == "approval"]


def a2a_send(base, steps, token=TOKEN):
    """Run `steps(send)`, where send(text, task) returns the task after the call."""
    import httpx
    from a2a.client import ClientConfig, create_client
    from a2a.helpers import new_text_message
    from a2a.types import AgentCard, Role, SendMessageRequest

    async def go():
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=20) as http:
            card = AgentCard()
            from app.a2a_server import build_agent_card
            card.CopyFrom(build_agent_card())
            card.supported_interfaces[0].url = f"{base}/a2a"
            client = await create_client(card, ClientConfig(httpx_client=http, streaming=False))

            async def send(text, task=None):
                m = new_text_message(text, role=Role.ROLE_USER, task_id=task.id if task else None,
                                     context_id=task.context_id if task else None)
                async for r in client.send_message(SendMessageRequest(message=m)):
                    out = r.task
                return out
            return await steps(send)
    return asyncio.run(go())


def test_a2a_answers_with_sources(env, live):
    from a2a.types import TaskState
    env.llm.decisions = [{"action": "documents", "question": "accuracy?"}]

    async def steps(send):
        return await send("What accuracy?")
    task = a2a_send(live, steps)
    assert task.status.state == TaskState.TASK_STATE_COMPLETED
    assert "lecture3.pdf p.12" in task.artifacts[0].parts[0].text


def test_a2a_delete_waits_for_a_person(env, live):
    from a2a.types import TaskState
    sid = add_source()
    env.llm.decisions = [{"action": "tool", "tool": "delete_source", "arguments": {"source_id": sid}}]

    async def steps(send):
        first = await send("Delete notes.txt")
        again = await send("I approve, go ahead", first)      # an agent saying yes is not approval
        assert names(env) == ["notes.txt"]
        pending = env.get("/v1/approvals", headers=env.users["alice"]).json()
        env.post(f"/v1/approvals/{pending[0]['id']}", headers=env.users["alice"], json={"decision": "approve"})
        return first, again, await send("status?", first)
    first, again, last = a2a_send(live, steps)
    assert first.status.state == again.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    assert last.status.state == TaskState.TASK_STATE_COMPLETED and names(env) == []
