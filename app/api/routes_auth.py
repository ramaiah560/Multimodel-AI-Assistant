"""Authentication routes: register, login, logout, current session."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.api.deps import check_origin, cookie_secure, current_session
from app.config import get_settings
from app.services import auth
from app.services.auth import AuthError, DuplicateUserError, SessionInfo, rate_limiter

router = APIRouter(prefix="/v1/auth", tags=["auth"])


class CredentialsIn(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=8, max_length=1024)


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)


class SessionOut(BaseModel):
    username: str
    csrf_token: str
    expires_at: str


def _client_ip(request: Request) -> str:
    return request.client.host if request.client and request.client.host else "unknown"


def _set_cookies(request: Request, response: Response, raw_token: str, info: SessionInfo) -> None:
    s = get_settings()
    secure = cookie_secure(request)
    response.set_cookie(
        key=s.session_cookie_name,
        value=raw_token,
        max_age=s.session_ttl_s,
        httponly=True,
        samesite="lax",
        secure=secure,
        path="/",
    )
    response.set_cookie(
        key=s.csrf_cookie_name,
        value=info.csrf_token,
        max_age=s.session_ttl_s,
        httponly=False,
        samesite="lax",
        secure=secure,
        path="/",
    )


def _clear_cookies(request: Request, response: Response) -> None:
    s = get_settings()
    secure = cookie_secure(request)
    for name, httponly in ((s.session_cookie_name, True), (s.csrf_cookie_name, False)):
        response.delete_cookie(key=name, path="/", samesite="lax", secure=secure, httponly=httponly)


def _session_out(info: SessionInfo) -> SessionOut:
    return SessionOut(username=info.username, csrf_token=info.csrf_token, expires_at=info.expires_at.isoformat())


@router.post("/register", response_model=SessionOut, status_code=201)
def register(body: CredentialsIn, request: Request, response: Response):
    check_origin(request)
    s = get_settings()
    ip = _client_ip(request)
    wait = rate_limiter.check_and_record(f"register:{ip}", s.register_rate_limit_max, s.login_rate_limit_window_s)
    if wait:
        raise HTTPException(429, "Too many registration attempts. Try again later.",
                            headers={"Retry-After": str(wait)})
    try:
        user = auth.register_user(body.username, body.password)
    except DuplicateUserError as exc:
        raise HTTPException(409, str(exc)) from exc
    except AuthError as exc:
        raise HTTPException(422, str(exc)) from exc

    auth.delete_session(request.cookies.get(s.session_cookie_name))
    raw_token, info = auth.create_session(user)
    _set_cookies(request, response, raw_token, info)
    return _session_out(info)


@router.post("/login", response_model=SessionOut)
def login(body: LoginIn, request: Request, response: Response):
    check_origin(request)
    s = get_settings()
    ip = _client_ip(request)
    norm_user = (body.username or "").strip().lower()
    user_key = f"login_user:{ip}:{norm_user}"
    ip_key = f"login_ip:{ip}"
    wait = max(
        rate_limiter.retry_after(user_key, s.login_rate_limit_max, s.login_rate_limit_window_s),
        rate_limiter.retry_after(ip_key, s.login_rate_limit_ip_max, s.login_rate_limit_window_s),
    )
    if wait:
        raise HTTPException(429, "Too many failed login attempts. Try again later.",
                            headers={"Retry-After": str(wait)})

    user = auth.authenticate_user(body.username, body.password)
    if user is None:
        rate_limiter.record(user_key, s.login_rate_limit_window_s)
        rate_limiter.record(ip_key, s.login_rate_limit_window_s)
        raise HTTPException(401, "Invalid username or password.")

    rate_limiter.clear(user_key)
    auth.delete_session(request.cookies.get(s.session_cookie_name))
    raw_token, info = auth.create_session(user)
    _set_cookies(request, response, raw_token, info)
    return _session_out(info)


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, session: SessionInfo = Depends(current_session)):
    _ = session  # CSRF + valid session already verified
    auth.delete_session(request.cookies.get(get_settings().session_cookie_name))
    _clear_cookies(request, response)


@router.get("/me", response_model=SessionOut)
def me(session: SessionInfo = Depends(current_session)):
    return _session_out(session)
