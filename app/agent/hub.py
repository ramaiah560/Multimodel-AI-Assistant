"""MCP client side: finds and calls tools on our own server and on configured outside servers."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field, TypeAdapter

from app.config import get_settings
from app.mcp_server import create_mcp_server
from app.services.approvals import LOCAL

log = logging.getLogger(__name__)
MAX_RESULT_CHARS = 6000
LIST_TTL_S = 60
TIMEOUT_S = 30


class ServerConfig(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9-]{1,40}$")
    url: str
    token: str | None = None
    allow_tools: list[str] = []


@dataclass(frozen=True)
class ToolSpec:
    server: str
    name: str
    description: str
    schema: dict
    needs_approval: bool

    @property
    def full_name(self) -> str:
        return self.name if self.server == LOCAL else f"{self.server}__{self.name}"


def load_servers() -> dict[str, ServerConfig]:
    servers = TypeAdapter(list[ServerConfig]).validate_json(get_settings().mcp_servers or "[]")
    if any(s.name == LOCAL for s in servers) or len({s.name for s in servers}) != len(servers):
        raise ValueError("MCP_SERVERS names must be unique and not 'local'")
    return {s.name: s for s in servers}


_listed: dict[str, tuple[float, list[ToolSpec]]] = {}


class ToolHub:
    def __init__(self, owner: str) -> None:
        self.owner = owner
        self.servers = load_servers()

    # ---- async core -------------------------------------------------------------
    async def _with_client(self, server: str, fn):
        if server == LOCAL:
            async with Client(create_mcp_server(lambda _ctx: self.owner)) as client:
                return await fn(client)
        cfg = self.servers.get(server)
        if cfg is None:
            raise LookupError(f"MCP server '{server}' is not configured")
        headers = {"Authorization": f"Bearer {cfg.token}"} if cfg.token else {}
        async with (
            httpx2.AsyncClient(headers=headers, timeout=TIMEOUT_S) as http,
            Client(streamable_http_client(cfg.url, http_client=http),
                   read_timeout_seconds=TIMEOUT_S) as client,
        ):
            return await fn(client)

    async def _list(self, server: str) -> list[ToolSpec]:
        cached = _listed.get(server)
        if server != LOCAL and cached and time.monotonic() - cached[0] < LIST_TTL_S:
            return cached[1]
        tools = (await self._with_client(server, lambda c: c.list_tools())).tools
        if server == LOCAL:
            specs = [ToolSpec(LOCAL, t.name, t.description or "", t.input_schema,
                              t.name == "delete_source") for t in tools]
        else:
            # A server's own "read only" hint is not trusted: only our allow list skips approval.
            allow = set(self.servers[server].allow_tools)
            specs = [ToolSpec(server, t.name, re.sub(r"\s+", " ", t.description or "")[:300],
                              t.input_schema, t.name not in allow) for t in tools]
            _listed[server] = (time.monotonic(), specs)
        return specs

    async def _list_all(self) -> list[ToolSpec]:
        names = [LOCAL, *self.servers]
        results = await asyncio.gather(*(self._list(n) for n in names), return_exceptions=True)
        out: list[ToolSpec] = []
        for name, r in zip(names, results):
            if isinstance(r, BaseException):
                log.warning("MCP server %s is unavailable: %s", name, r)
            else:
                out += r
        return out

    async def _call(self, server: str, tool: str, args: dict) -> str:
        r = await self._with_client(server, lambda c: c.call_tool(tool, args))
        if r.structured_content is not None:
            text = json.dumps(r.structured_content, ensure_ascii=False)
        else:
            text = "\n".join(c.text for c in r.content if getattr(c, "type", "") == "text")
        if r.is_error:
            raise RuntimeError(text[:500] or "the tool reported an error")
        return text[:MAX_RESULT_CHARS] or "Done."

    # ---- sync API: callers run in worker threads ------------------------------------
    def list_tools(self) -> list[ToolSpec]:
        return asyncio.run(self._list_all())

    def call(self, server: str, tool: str, args: dict) -> str:
        return asyncio.run(self._call(server, tool, args))
