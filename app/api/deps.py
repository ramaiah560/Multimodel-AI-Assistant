"""Shared FastAPI dependencies: session cookies, CSRF checks, Origin checks, router.

Every REST route, approval action, asset fetch, and the /v1/voice WebSocket derives
its owner strictly from the server-side session cookie—never from X-User-Id or
AGENT_TOKENS bearer credentials.
"""
from __future__ import annotations

import hmac
from functools import lru_cache
from urllib.parse import urlparse

from fastapi import Depends, HTTPException, Request, WebSocket

from app.config import get_settings
from app.core.router import ModalityRouter
from app.services import auth
from app.services.auth import SessionInfo

UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
CSRF_HEADER = "X-CSRF-Token"


def cookie_secure(request: Request) -> bool:
    s = get_settings()
    if s.cookie_secure is not None:
        return s.cookie_secure
    return request.url.scheme == "https" or s.public_base_url.lower().startswith("https://")


def is_allowed_origin(origin: str | None, host: str | None) -> bool:
    """Reject cross-origin browser requests when an Origin header is supplied."""
    if not origin:
        return True
    if origin.strip().lower() == "null":
        return False
    parsed = urlparse(origin)
    if not parsed.netloc:
        return False
    origin_host = parsed.netloc.lower()
    allowed = {h.lower() for h in (host, urlparse(get_settings().public_base_url).netloc) if h}
    return origin_host in allowed


def check_origin(request: Request) -> None:
    if not is_allowed_origin(request.headers.get("origin"), request.headers.get("host")):
        raise HTTPException(403, "cross-origin request denied")


def _session_from_cookies(cookies) -> SessionInfo | None:
    return auth.get_session(cookies.get(get_settings().session_cookie_name))


def verify_csrf(request: Request, session: SessionInfo) -> None:
    if request.method.upper() not in UNSAFE_METHODS:
        return
    check_origin(request)
    token = request.headers.get(CSRF_HEADER, "")
    if not token or not hmac.compare_digest(token.encode("utf-8"), session.csrf_token.encode("utf-8")):
        raise HTTPException(403, "missing or invalid CSRF token")


def current_session(request: Request) -> SessionInfo:
    session = _session_from_cookies(request.cookies)
    if session is None:
        raise HTTPException(401, "authentication required")
    verify_csrf(request, session)
    return session


def current_owner(session: SessionInfo = Depends(current_session)) -> str:
    return session.username


def require_ws_session(ws: WebSocket) -> SessionInfo | None:
    if not is_allowed_origin(ws.headers.get("origin"), ws.headers.get("host")):
        return None
    return _session_from_cookies(ws.cookies)


@lru_cache
def get_router() -> ModalityRouter:
    return ModalityRouter(max_bytes=get_settings().max_upload_mb * 1024 * 1024)
