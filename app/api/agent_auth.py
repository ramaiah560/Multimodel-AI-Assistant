"""Bearer-token check for /mcp and /a2a. The token decides which user's data an agent sees."""
from __future__ import annotations

import hmac

from starlette.authentication import SimpleUser
from starlette.responses import JSONResponse

from app.config import get_settings

PROTECTED = ("/mcp", "/a2a")


def load_tokens() -> dict[str, str]:
    tokens: dict[str, str] = {}
    for item in filter(None, (x.strip() for x in get_settings().agent_tokens.split(","))):
        token, _, owner = item.partition(":")
        if len(token) < 24 or not owner.strip():
            raise ValueError("AGENT_TOKENS entries must be token:user, with tokens of 24+ characters")
        tokens[token] = owner.strip()
    return tokens


def owner_for(authorization: str | None) -> str | None:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    owner = None
    for known, user in load_tokens().items():
        if hmac.compare_digest(known.encode(), token.strip().encode()):
            owner = user
    return owner


class AgentAuthMiddleware:
    """Plain ASGI middleware, so streaming responses are not buffered."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or not any(path == p or path.startswith(p + "/") for p in PROTECTED):
            return await self.app(scope, receive, send)
        auth = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
        owner = owner_for(auth)
        if owner is None:
            return await JSONResponse({"error": "missing or unknown agent token"}, status_code=401,
                                      headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
        scope["user"] = SimpleUser(owner)
        return await self.app(scope, receive, send)
