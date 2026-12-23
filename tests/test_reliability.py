"""Phase 4 tests: persistent A2A DatabaseTaskStore, stuck-approval recovery,
Alembic migrations, approval history, request limits, structured logs, and LLM metrics."""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from alembic import command
from app.a2a_server import DynamicDatabaseTaskStore
from app.agent.chat import ChatAgent
from app.config import get_settings
from app.core.observability import JsonFormatter, record_llm_usage, request_limiter, summarize_llm_usage
from app.index.qdrant_store import get_vector_store
from app.llm.base import TextPart
from app.llm.providers import OpenAIChat
from app.query.pipeline import QueryPipeline
from app.services import approvals, auth
from app.storage.db import (
    Approval,
    LLMUsage,
    Source,
    _sessionmaker,
    async_engine,
    dispose_async_engine,
    session_scope,
)
from app.storage.object_store import get_object_store
from tests.test_agent import TOKEN, ScriptedLLM, a2a_send, login_user
from tests.test_query_pipeline import FakeRetriever, FakeStore


def _clear_all_caches():
    for fn in (get_settings, _sessionmaker, async_engine, get_object_store, get_vector_store):
        fn.cache_clear()
    auth.rate_limiter.reset()
    request_limiter.reset()


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k, v in {
        "DATABASE_URL": f"sqlite:///{tmp_path / 'rel.db'}",
        "S3_ENDPOINT": "local",
        "STORAGE_DIR": str(tmp_path / "storage"),
        "QDRANT_URL": ":memory:",
        "INGEST_INLINE": "true",
        "AGENT_TOKENS": f"{TOKEN}:alice",
        "MCP_SERVERS": "[]",
        "MAX_JSON_BODY_BYTES": "1024",
        "RATE_LIMIT_RPM": "50",
    }.items():
        monkeypatch.setenv(k, v)
    from app.api import routes_chat
    from app.api.deps import get_router
    from app.api.routes_query import get_pipeline

    _clear_all_caches()
    get_router.cache_clear()
    get_pipeline.cache_clear()

    llm = ScriptedLLM()
    pipe = QueryPipeline.__new__(QueryPipeline)
    pipe.retriever, pipe.store, pipe.llm, pipe.voice_mode = FakeRetriever(), FakeStore(), llm, False
    agent = ChatAgent(pipe, llm)
    monkeypatch.setattr(routes_chat, "get_chat_agent", lambda: agent)

    from app.main import app
    with TestClient(app) as client:
        client.llm = llm
        client.db_path = tmp_path / "rel.db"
        client.users = {"alice": login_user(client, "alice"), "bob": login_user(client, "bob")}
        yield client

    asyncio.run(dispose_async_engine())
    _clear_all_caches()
    get_router.cache_clear()
    get_pipeline.cache_clear()


def _add_source(owner: str = "alice", name: str = "doc.txt") -> str:
    with session_scope() as db:
        s = Source(
            owner=owner, filename=name, modality="text", mime="text/plain",
            sha256=uuid.uuid4().hex, size_bytes=1, object_key=f"raw/{uuid.uuid4()}", status="ready",
        )
        db.add(s)
        db.flush()
        return str(s.id)


def test_stuck_executing_approval_marked_needs_checking_not_retried(env, monkeypatch):
    sid = _add_source()
    a = approvals.request_delete("alice", sid, origin="chat")
    with session_scope() as db:
        row = db.get(Approval, uuid.UUID(a["id"]))
        row.status = "executing"

    runs = []
    monkeypatch.setattr(approvals, "_execute", lambda o, x: runs.append(1) or "should not run")

    recovered = approvals.recover_stuck_executing()
    assert recovered == 1
    assert runs == []

    updated = approvals.get("alice", a["id"])
    assert updated["status"] == "needs_checking"
    assert "not retried" in updated["result"].lower()
    assert env.post(f"/v1/approvals/{a['id']}", headers=env.users["alice"],
                    json={"decision": "approve"}).status_code == 409
    assert [x["filename"] for x in env.get("/v1/sources", headers=env.users["alice"]).json()] == ["doc.txt"]


def test_approval_history_endpoint_and_isolation(env):
    sid_a = _add_source("alice", "a.txt")
    sid_b = _add_source("bob", "b.txt")
    a1 = approvals.request_delete("alice", sid_a, origin="chat")
    approvals.decide("alice", a1["id"], False)
    approvals.request_delete("bob", sid_b, origin="mcp")

    alice_hist = env.get("/v1/approvals/history", headers=env.users["alice"]).json()
    bob_hist = env.get("/v1/approvals/history", headers=env.users["bob"]).json()
    assert [x["id"] for x in alice_hist] == [a1["id"]]
    assert alice_hist[0]["status"] == "rejected"
    assert len(bob_hist) == 1 and bob_hist[0]["tool"] == "delete_source"
    assert env.get("/v1/approvals/history").status_code == 401
    assert env.get("/approvals.html").status_code == 200


def test_a2a_tasks_persist_in_database(env):
    import socket
    import threading
    import time

    import uvicorn
    from a2a.types import TaskState

    from app.main import app

    sid = _add_source("alice", "persist.txt")
    env.llm.decisions = [{"action": "tool", "tool": "delete_source", "arguments": {"source_id": sid}}]

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run)
    t.start()
    while not server.started:
        time.sleep(0.02)
    try:
        async def steps(send):
            return await send("Delete persist.txt")
        task = a2a_send(f"http://127.0.0.1:{port}", steps)
        assert task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    finally:
        server.should_exit = True
        t.join()

    # Verify task row is actually persisted in the SQLite `tasks` table
    conn = sqlite3.connect(env.db_path)
    try:
        rows = conn.execute("SELECT id, owner FROM tasks WHERE id = ?", (task.id,)).fetchall()
    finally:
        conn.close()
    assert rows == [(task.id, "alice")]

    # Simulate restart with a brand-new DynamicDatabaseTaskStore instance
    from a2a.auth.user import User as A2AUser
    from a2a.server.context import ServerCallContext

    class _TestA2AUser(A2AUser):
        def __init__(self, name: str):
            self._name = name

        @property
        def is_authenticated(self) -> bool:
            return True

        @property
        def user_name(self) -> str:
            return self._name

    async def reload_task():
        await dispose_async_engine()
        fresh = DynamicDatabaseTaskStore()
        ctx = ServerCallContext(user=_TestA2AUser("alice"))
        return await fresh.get(task.id, ctx)

    reloaded = asyncio.run(reload_task())
    assert reloaded is not None and reloaded.id == task.id


def test_alembic_upgrade_and_downgrade(tmp_path):
    db_file = tmp_path / "alembic_test.db"
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file}")
    cfg.attributes["use_settings_url"] = False

    command.upgrade(cfg, "head")
    conn = sqlite3.connect(db_file)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    finally:
        conn.close()
    assert {
        "sources", "chunks", "conversations", "messages", "approvals",
        "users", "auth_sessions", "llm_usage", "tasks", "alembic_version",
    } <= tables

    command.downgrade(cfg, "base")
    conn = sqlite3.connect(db_file)
    try:
        remaining = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    finally:
        conn.close()
    assert "approvals" not in remaining and "tasks" not in remaining


def test_request_size_rate_limit_and_structured_logs_without_private_content(env):
    obs_log = logging.getLogger("app.core.observability")
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Capture(level=logging.INFO)
    obs_log.addHandler(handler)
    try:
        # Oversized JSON request rejected with 413
        big_body = json.dumps({"username": "alice", "password": "x" * 2048})
        r = env.post("/v1/auth/login", content=big_body, headers={"Content-Type": "application/json"})
        assert r.status_code == 413
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert r.headers.get("x-request-id")

        # Normal chat log must never contain prompt content
        secret_phrase = "ultra-private-prompt-9911"
        env.post("/v1/chat", headers=env.users["alice"], data={"message": secret_phrase})
        fmt = JsonFormatter()
        rendered = [fmt.format(rec) for rec in records]
        assert rendered
        parsed = json.loads(rendered[-1])
        assert {"ts", "level", "logger", "event", "request_id", "method", "path", "status", "latency_ms"} <= parsed.keys()
        assert all(secret_phrase not in line for line in rendered)

        # Rate limit returns 429 + Retry-After
        request_limiter.reset()
        statuses = []
        for _ in range(52):
            resp = env.get("/v1/sources", headers=env.users["alice"])
            statuses.append(resp.status_code)
        assert statuses[-1] == 429
    finally:
        obs_log.removeHandler(handler)


def test_llm_token_and_latency_tracking(env, monkeypatch):
    from types import SimpleNamespace

    class _FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
            )

    llm = OpenAIChat.__new__(OpenAIChat)
    llm.model = "fake-model"
    llm.provider = "groq"
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    assert llm.complete("secret system", [TextPart("secret user")]) == "ok"

    record_llm_usage("gemini", "flash", "stream", 250.0, input_tokens=50, output_tokens=10, ok=True)
    summary = summarize_llm_usage()
    assert summary["calls"] == 2
    assert summary["input_tokens"] == 170
    assert summary["output_tokens"] == 40
    assert summary["p50_latency_ms"] is not None

    # No private text stored in llm_usage
    with session_scope() as db:
        rows = db.scalars(select(LLMUsage)).all()
    assert all("secret" not in f"{r.provider} {r.model} {r.error_type or ''}" for r in rows)

    resp = env.get("/v1/metrics", headers=env.users["alice"])
    assert resp.status_code == 200 and resp.json()["calls"] == 2
    assert env.get("/v1/metrics").status_code == 401


def test_prod_compose_forwarded_allow_ips_and_proxy_ip_isolation():
    from pathlib import Path

    import yaml
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    class _ComposeLoader(yaml.SafeLoader):
        pass

    _ComposeLoader.add_constructor("!reset", lambda loader, node: loader.construct_sequence(node))

    root = Path(__file__).resolve().parent.parent
    prod = yaml.load((root / "docker-compose.prod.yml").read_text(encoding="utf-8"), Loader=_ComposeLoader)
    dev = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))

    # api port must stay unpublished in prod so external clients cannot spoof X-Forwarded-For
    api_prod = prod["services"]["api"]
    assert api_prod["ports"] == []
    for svc in ("postgres", "minio", "qdrant", "redis"):
        assert "ports" not in dev["services"][svc]
        assert "ports" not in prod["services"].get(svc, {})

    raw_expr = api_prod["environment"]["FORWARDED_ALLOW_IPS"]
    assert raw_expr.startswith("${FORWARDED_ALLOW_IPS:-") and raw_expr.endswith("}")
    default_trusted = raw_expr.removeprefix("${FORWARDED_ALLOW_IPS:-").removesuffix("}")
    assert default_trusted and default_trusted != "*"

    seen_clients: list[str] = []

    async def _inner(scope, receive, send):
        seen_clients.append(scope["client"][0])

    mw = ProxyHeadersMiddleware(_inner, trusted_hosts=default_trusted)

    async def _call(peer_ip: str, xff: str):
        scope = {
            "type": "http",
            "client": (peer_ip, 54321),
            "scheme": "http",
            "headers": [(b"x-forwarded-for", xff.encode("latin-1")), (b"x-forwarded-proto", b"https")],
        }
        await mw(scope, None, None)

    async def _run():
        await _call("172.18.0.5", "203.0.113.10")             # Caddy forwarding real user A
        await _call("172.18.0.5", "203.0.113.11")             # Caddy forwarding real user B
        await _call("172.18.0.5", "1.2.3.4, 203.0.113.10")    # Spoofed leftmost XFF ignored
        await _call("198.51.100.7", "203.0.113.99")           # Untrusted peer cannot spoof

    asyncio.run(_run())
    assert seen_clients == ["203.0.113.10", "203.0.113.11", "203.0.113.10", "198.51.100.7"]
