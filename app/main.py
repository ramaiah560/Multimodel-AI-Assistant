"""FastAPI app.  uvicorn app.main:app --reload"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from mcp.server.transport_security import TransportSecuritySettings
from starlette.routing import Route

from app.a2a_server import add_a2a, configure_a2a_store
from app.agent.hub import load_servers
from app.api import routes_auth, routes_chat, routes_query, routes_sources
from app.api.agent_auth import AgentAuthMiddleware, load_tokens, owner_for
from app.config import get_settings
from app.core.observability import RequestLimitMiddleware, configure_logging
from app.mcp_server import create_mcp_server
from app.services import approvals
from app.storage.db import dispose_async_engine, init_db
from app.storage.object_store import get_object_store

log = logging.getLogger(__name__)


def _mcp_owner(ctx) -> str:
    owner = owner_for((ctx.headers or {}).get("authorization"))
    if owner is None:
        raise PermissionError("unknown agent token")
    return owner


class McpEndpoint:
    """Passes /mcp to the server created at startup."""
    app = None

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)


mcp_endpoint = McpEndpoint()


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    load_tokens()   # stop at startup if AGENT_TOKENS or MCP_SERVERS is malformed
    load_servers()
    init_db()
    recovered = approvals.recover_stuck_executing()
    if recovered:
        log.warning("recovered_stuck_approvals", extra={"event": "approvals_recovered", "count": recovered})
    task_store = configure_a2a_store()
    await task_store.initialize()
    get_object_store().ensure_bucket()
    server = create_mcp_server(_mcp_owner)
    host = urlparse(get_settings().public_base_url).netloc
    mcp_endpoint.app = server.streamable_http_app(
        stateless_http=True, transport_security=TransportSecuritySettings(
            allowed_hosts=[host, "localhost:*", "127.0.0.1:*"],
            allowed_origins=[get_settings().public_base_url, "http://localhost:*", "http://127.0.0.1:*"]))
    try:
        async with server.session_manager.run():
            yield
    finally:
        await dispose_async_engine()


app = FastAPI(title="Multimodal Assistant", version="0.2.0", lifespan=lifespan)
app.add_middleware(AgentAuthMiddleware)
app.add_middleware(RequestLimitMiddleware)
app.include_router(routes_auth.router)
app.include_router(routes_sources.router)
app.include_router(routes_sources.assets_router)
app.include_router(routes_query.router)
app.include_router(routes_chat.router)
app.router.routes.append(Route("/mcp", endpoint=mcp_endpoint))
add_a2a(app, lambda: routes_chat.get_chat_agent())


@app.get("/healthz")
def healthz():
    s = get_settings()
    return {
        "ok": True,
        "llm": f"{s.llm_provider}:{s.llm_model}",
        "vision": f"{s.vision_provider}:{s.vision_model}",
        "fallback": f"{s.fallback_llm_provider}:{s.fallback_llm_model}" if s.fallback_llm_provider else None,
        "tts": s.tts_provider,
        "ingest_inline": s.ingest_inline,
        "agent_access": bool(s.agent_tokens),
    }


web = Path(__file__).resolve().parent.parent / "web"
if web.exists():
    app.mount("/", StaticFiles(directory=web, html=True), name="web")
