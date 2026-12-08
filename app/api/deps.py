"""Shared FastAPI dependencies.

Auth is a placeholder: X-User-Id header. Replace with JWT/OIDC; every query and
upload is already scoped by `owner`, so multi-tenancy needs no further changes.
"""
from functools import lru_cache

from fastapi import Header, HTTPException

from app.config import get_settings
from app.core.router import ModalityRouter


def current_owner(x_user_id: str = Header(default="demo", max_length=128)) -> str:
    if not x_user_id.strip():
        raise HTTPException(401, "missing user")
    return x_user_id.strip()


@lru_cache
def get_router() -> ModalityRouter:
    return ModalityRouter(max_bytes=get_settings().max_upload_mb * 1024 * 1024)
