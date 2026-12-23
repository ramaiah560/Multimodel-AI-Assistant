"""Phase 3 tests: Argon2 auth, HttpOnly sessions, CSRF, rate limiting, agent-token separation,
WebSocket & asset protection, and strict user A vs user B isolation."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from starlette.websockets import WebSocketDisconnect

from app.agent.chat import ChatAgent
from app.config import get_settings
from app.core.observability import request_limiter
from app.index.qdrant_store import get_vector_store
from app.query.pipeline import QueryPipeline
from app.services import approvals, auth
from app.storage.db import AuthSession, Source, User, _sessionmaker, async_engine, session_scope
from app.storage.object_store import get_object_store
from tests.test_agent import ScriptedLLM
from tests.test_query_pipeline import FakeRetriever, FakeStore, _png

AGENT_TOKEN = "alice-agent-token-0123456789"
PW_A = "alice-super-secret-1"
PW_B = "bob-super-secret-2"


@pytest.fixture
def client(tmp_path, monkeypatch):
    for k, v in {
        "DATABASE_URL": f"sqlite:///{tmp_path / 'auth.db'}",
        "S3_ENDPOINT": "local",
        "STORAGE_DIR": str(tmp_path / "storage"),
        "QDRANT_URL": ":memory:",
        "INGEST_INLINE": "true",
        "AGENT_TOKENS": f"{AGENT_TOKEN}:alice",
        "MCP_SERVERS": "[]",
        "LOGIN_RATE_LIMIT_MAX": "3",
        "LOGIN_RATE_LIMIT_IP_MAX": "10",
        "LOGIN_RATE_LIMIT_WINDOW_S": "60",
    }.items():
        monkeypatch.setenv(k, v)
    from app.api import routes_chat
    from app.api.deps import get_router
    from app.api.routes_query import get_pipeline

    caches = (get_settings, _sessionmaker, async_engine, get_object_store, get_vector_store, get_router, get_pipeline)
    for fn in caches:
        fn.cache_clear()
    auth.rate_limiter.reset()
    request_limiter.reset()
    monkeypatch.setattr("app.workers.tasks.ingest_source", lambda sid: None)

    llm = ScriptedLLM()
    pipe = QueryPipeline.__new__(QueryPipeline)
    pipe.retriever, pipe.store, pipe.llm, pipe.voice_mode = FakeRetriever(), FakeStore(), llm, False
    agent = ChatAgent(pipe, llm)
    monkeypatch.setattr(routes_chat, "get_chat_agent", lambda: agent)

    from app.main import app
    with TestClient(app) as c:
        c.llm = llm
        yield c

    auth.rate_limiter.reset()
    request_limiter.reset()
    for fn in caches:
        fn.cache_clear()


def _register(client: TestClient, username: str, password: str) -> dict:
    r = client.post("/v1/auth/register", json={"username": username, "password": password})
    assert r.status_code == 201, r.text
    cookie = client.cookies.get(get_settings().session_cookie_name)
    assert cookie
    set_cookie = r.headers.get_list("set-cookie")
    session_hdr = next(h for h in set_cookie if h.startswith(f"{get_settings().session_cookie_name}="))
    assert "httponly" in session_hdr.lower()
    assert "samesite=lax" in session_hdr.lower()
    csrf = r.json()["csrf_token"]
    client.cookies.clear()
    return {
        "Cookie": f"{get_settings().session_cookie_name}={cookie}",
        "X-CSRF-Token": csrf,
        "cookie_value": cookie,
    }


def _hdrs(sess: dict, include_csrf: bool = True) -> dict:
    h = {"Cookie": sess["Cookie"]}
    if include_csrf:
        h["X-CSRF-Token"] = sess["X-CSRF-Token"]
    return h


def test_register_login_logout_argon2_and_expiry(client):
    sess = _register(client, "Alice", PW_A)
    with session_scope() as db:
        u = db.scalar(select(User).where(User.username == "alice"))
        assert u is not None and u.password_hash.startswith("$argon2")
        assert PW_A not in u.password_hash

    assert client.post("/v1/auth/register", json={"username": "alice", "password": PW_A}).status_code == 409
    assert client.post("/v1/auth/register", json={"username": "charlie", "password": "short"}).status_code == 422
    assert client.get("/v1/auth/me", headers=_hdrs(sess, include_csrf=False)).json()["username"] == "alice"
    assert client.post("/v1/auth/login", json={"username": "alice", "password": "wrong-password"}).status_code == 401

    login_r = client.post("/v1/auth/login", json={"username": "alice", "password": PW_A})
    assert login_r.status_code == 200
    cookie2 = client.cookies.get(get_settings().session_cookie_name)
    csrf2 = login_r.json()["csrf_token"]
    client.cookies.clear()
    hdr2 = {"Cookie": f"{get_settings().session_cookie_name}={cookie2}", "X-CSRF-Token": csrf2}

    # Expire old session and verify server rejects it
    with session_scope() as db:
        row = db.scalar(select(AuthSession).where(AuthSession.csrf_token == sess["X-CSRF-Token"]))
        row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    assert client.get("/v1/auth/me", headers=_hdrs(sess, include_csrf=False)).status_code == 401

    # Logout revokes session server-side
    assert client.post("/v1/auth/logout", headers=hdr2).status_code == 204
    assert client.get("/v1/auth/me", headers=hdr2).status_code == 401


def test_csrf_and_origin_and_x_user_id_ignored(client):
    alice = _register(client, "alice", PW_A)
    bob = _register(client, "bob", PW_B)

    # X-User-Id alone never authenticates
    assert client.get("/v1/sources", headers={"X-User-Id": "alice"}).status_code == 401
    assert client.post("/v1/sources", headers={"X-User-Id": "alice"},
                       files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 401

    # Missing or wrong CSRF token rejected on mutating routes
    assert client.post("/v1/sources", headers=_hdrs(alice, include_csrf=False),
                       files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 403
    assert client.post("/v1/sources", headers={"Cookie": alice["Cookie"], "X-CSRF-Token": bob["X-CSRF-Token"]},
                       files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 403
    assert client.post("/v1/auth/logout", headers=_hdrs(alice, include_csrf=False)).status_code == 403

    # Cross-origin Origin header rejected
    assert client.post("/v1/sources", headers={**_hdrs(alice), "Origin": "https://evil.example"},
                       files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 403

    # X-User-Id cannot override the logged-in cookie user
    assert client.get("/v1/auth/me", headers={**_hdrs(bob, include_csrf=False), "X-User-Id": "alice"}).json()["username"] == "bob"


def test_login_rate_limiting(client):
    _register(client, "alice", PW_A)
    for _ in range(3):
        assert client.post("/v1/auth/login", json={"username": "alice", "password": "wrong-password"}).status_code == 401
    blocked = client.post("/v1/auth/login", json={"username": "alice", "password": PW_A})
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) >= 1


def test_sliding_window_limiter_check_and_record_retry_after(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: clock[0])
    limiter = auth.SlidingWindowLimiter()

    assert limiter.check_and_record("ip:1", max_hits=2, window_s=60) == 0
    clock[0] = 1020.0
    assert limiter.check_and_record("ip:1", max_hits=2, window_s=60) == 0

    # At t=1025, oldest hit was at t=1000 (25s ago), so Retry-After must be 35s (not 1s).
    clock[0] = 1025.0
    wait = limiter.check_and_record("ip:1", max_hits=2, window_s=60)
    assert wait == 35
    assert limiter.retry_after("ip:1", max_hits=2, window_s=60) == 35

    # Once the 60s window expires at t=1060, the request is allowed again.
    clock[0] = 1060.0
    assert limiter.check_and_record("ip:1", max_hits=2, window_s=60) == 0


def test_redis_sliding_window_limiter_and_backend_switch(monkeypatch):
    class _FakeRedis:
        def __init__(self):
            self.sets: dict[str, list[tuple[str, float]]] = {}

        def zremrangebyscore(self, key, min_score, max_score):
            self.sets[key] = [(m, s) for m, s in self.sets.get(key, []) if s > float(max_score)]

        def zcard(self, key):
            return len(self.sets.get(key, []))

        def zrange(self, key, start, end, withscores=False):
            items = sorted(self.sets.get(key, []), key=lambda x: x[1])[start:end + 1]
            return items if withscores else [m for m, _ in items]

        def zadd(self, key, mapping):
            items = self.sets.setdefault(key, [])
            for m, s in mapping.items():
                items.append((m, float(s)))

        def expire(self, key, ttl):
            return True

        def delete(self, key):
            self.sets.pop(key, None)

        def eval(self, script, numkeys, key, now, window_s, max_hits, member):
            self.zremrangebyscore(key, "-inf", float(now) - float(window_s))
            if self.zcard(key) >= int(max_hits):
                oldest = self.zrange(key, 0, 0, withscores=True)
                import math
                return max(1, math.ceil(float(window_s) - (float(now) - oldest[0][1])))
            self.zadd(key, {member: float(now)})
            return 0

    clock = [2000.0]
    monkeypatch.setattr(auth.time, "time", lambda: clock[0])
    fake = _FakeRedis()
    rlim = auth.RedisSlidingWindowLimiter(redis_client=fake, prefix="t:")
    assert rlim.check_and_record("ip:a", max_hits=2, window_s=60) == 0
    clock[0] = 2010.0
    assert rlim.check_and_record("ip:a", max_hits=2, window_s=60) == 0
    clock[0] = 2025.0
    assert rlim.check_and_record("ip:a", max_hits=2, window_s=60) == 35
    assert rlim.retry_after("ip:a", max_hits=2, window_s=60) == 35
    rlim.clear("ip:a")
    assert rlim.retry_after("ip:a", max_hits=2, window_s=60) == 0

    monkeypatch.setenv("RATE_LIMIT_BACKEND", "redis")
    get_settings.cache_clear()
    try:
        cfg = auth.ConfiguredLimiter(prefix="t:")
        assert cfg._active() is cfg._redis
    finally:
        get_settings.cache_clear()


def test_agent_token_never_authenticates_rest_or_approvals(client):
    alice = _register(client, "alice", PW_A)
    with session_scope() as db:
        s = Source(owner="alice", filename="secret.txt", modality="text", mime="text/plain",
                   sha256=uuid.uuid4().hex, size_bytes=1, object_key=f"raw/{uuid.uuid4()}", status="ready")
        db.add(s)
        db.flush()
        sid = str(s.id)
    a = approvals.request_delete("alice", sid, origin="mcp")

    agent_hdr = {"Authorization": f"Bearer {AGENT_TOKEN}", "X-User-Id": "alice"}
    assert client.get("/v1/sources", headers=agent_hdr).status_code == 401
    assert client.get("/v1/conversations", headers=agent_hdr).status_code == 401
    assert client.get("/v1/approvals", headers=agent_hdr).status_code == 401
    assert client.post(f"/v1/approvals/{a['id']}", headers=agent_hdr,
                       json={"decision": "approve"}).status_code == 401
    assert client.post("/v1/chat", headers=agent_hdr, data={"message": "hi"}).status_code == 401
    assert client.post("/v1/query", headers=agent_hdr, data={"question": "hi"}).status_code == 401
    assert client.get(f"/v1/assets/derived/{sid}/c1.png", headers=agent_hdr).status_code == 401
    # Alice's file is still there and approval is still pending
    assert approvals.get("alice", a["id"])["status"] == "pending"
    assert [x["filename"] for x in client.get("/v1/sources", headers=_hdrs(alice, False)).json()] == ["secret.txt"]


def test_user_a_and_b_full_isolation(client):
    alice = _register(client, "alice", PW_A)
    bob = _register(client, "bob", PW_B)

    up = client.post("/v1/sources", headers=_hdrs(alice),
                     files={"file": ("alice-notes.txt", b"top secret", "text/plain")})
    assert up.status_code == 202
    sid = up.json()["source_id"]
    get_object_store().put_bytes(f"derived/{sid}/c1.png", _png(), "image/png")

    r_chat = client.post("/v1/chat", headers=_hdrs(alice), data={"message": "hello"},
                         files={"image": ("pic.png", _png(), "image/png")})
    cid = r_chat.text.split("data: ", 1)[1].split("\n")[0]
    import json
    cid = json.loads(cid)["conversation_id"]
    conv_msgs = client.get(f"/v1/conversations/{cid}", headers=_hdrs(alice, False)).json()["messages"]
    chat_img_url = conv_msgs[0]["image_url"]
    assert chat_img_url and chat_img_url.startswith("/v1/assets/derived/chat/")

    a = approvals.request_delete("alice", sid, origin="chat")

    # Bob cannot see, modify, delete, approve, or fetch any of Alice's data
    assert client.get("/v1/sources", headers=_hdrs(bob, False)).json() == []
    assert client.get(f"/v1/sources/{sid}", headers=_hdrs(bob, False)).status_code == 404
    assert client.get(f"/v1/sources/{sid}/chunks", headers=_hdrs(bob, False)).status_code == 404
    assert client.post(f"/v1/sources/{sid}/reindex", headers=_hdrs(bob)).status_code == 404
    assert client.delete(f"/v1/sources/{sid}", headers=_hdrs(bob)).status_code == 404
    assert client.get("/v1/conversations", headers=_hdrs(bob, False)).json() == []
    assert client.get(f"/v1/conversations/{cid}", headers=_hdrs(bob, False)).status_code == 404
    assert client.delete(f"/v1/conversations/{cid}", headers=_hdrs(bob)).status_code == 404
    assert client.get("/v1/approvals", headers=_hdrs(bob, False)).json() == []
    assert client.post(f"/v1/approvals/{a['id']}", headers=_hdrs(bob),
                       json={"decision": "approve"}).status_code == 404
    assert client.post(f"/v1/approvals/{a['id']}", headers=_hdrs(bob),
                       json={"decision": "reject"}).status_code == 404
    assert client.get(f"/v1/assets/derived/{sid}/c1.png", headers=_hdrs(bob, False)).status_code == 404
    assert client.get(chat_img_url, headers=_hdrs(bob, False)).status_code == 404

    # Alice still owns everything and can fetch her own assets
    assert client.get(f"/v1/assets/derived/{sid}/c1.png", headers=_hdrs(alice, False)).status_code == 200
    assert client.get(chat_img_url, headers=_hdrs(alice, False)).status_code == 200
    assert approvals.get("alice", a["id"])["status"] == "pending"


def test_voice_websocket_requires_session_cookie(client, monkeypatch):
    from app.api import routes_query

    seen_owners = []

    class _FakeVoiceSession:
        def __init__(self, ws, owner):
            self.ws = ws
            seen_owners.append(owner)

        async def run(self):
            await self.ws.accept()
            await self.ws.send_json({"type": "ready", "owner": seen_owners[-1]})
            await self.ws.close()

    monkeypatch.setattr(routes_query, "VoiceSession", _FakeVoiceSession)

    # No cookie (even with ?user=alice) -> closed with 1008
    with pytest.raises(WebSocketDisconnect) as exc_info, client.websocket_connect("/v1/voice?user=alice"):
        pass
    assert exc_info.value.code == 1008

    alice = _register(client, "alice", PW_A)
    # Cross-origin Origin rejected with 1008
    with pytest.raises(WebSocketDisconnect) as exc_info, client.websocket_connect(
        "/v1/voice", headers={"Cookie": alice["Cookie"], "Origin": "https://evil.example"}
    ):
        pass
    assert exc_info.value.code == 1008

    # Valid session cookie connects and ignores spoofed ?user=bob
    with client.websocket_connect("/v1/voice?user=bob", headers={"Cookie": alice["Cookie"]}) as ws:
        msg = ws.receive_json()
        assert msg == {"type": "ready", "owner": "alice"}
    assert seen_owners == ["alice"]


def test_web_pages_removed_user_box_and_use_csrf():
    root = Path(__file__).resolve().parent.parent
    for name in ("web/index.html", "web/library.html"):
        html = (root / name).read_text(encoding="utf-8")
        assert "X-User-Id" not in html, name
        assert 'id="user"' not in html and 'id="user-id"' not in html, name
        assert "/v1/voice?user=" not in html, name
        assert "/v1/auth/login" in html and "/v1/auth/logout" in html, name
        assert "X-CSRF-Token" in html, name
