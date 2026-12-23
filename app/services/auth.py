"""Authentication service: Argon2id password hashing, short-lived DB sessions, rate limiting."""
from __future__ import annotations

import hashlib
import math
import re
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from app.config import get_settings
from app.storage.db import AuthSession, User, session_scope

_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_HASHER = PasswordHasher()
_DUMMY_HASH: str | None = None
_DUMMY_LOCK = threading.Lock()


class AuthError(ValueError):
    """Invalid registration or login input."""


class DuplicateUserError(AuthError):
    """Username is already registered."""


@dataclass(frozen=True)
class SessionInfo:
    id: uuid.UUID
    user_id: uuid.UUID
    username: str
    csrf_token: str
    expires_at: datetime


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _dummy_hash() -> str:
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        with _DUMMY_LOCK:
            if _DUMMY_HASH is None:
                _DUMMY_HASH = _HASHER.hash("timing-equalization-dummy-password")
    return _DUMMY_HASH


def normalize_username(raw: str) -> str:
    username = (raw or "").strip().lower()
    if not _USERNAME_RE.match(username):
        raise AuthError("Username must be 2-64 characters: letters, numbers, '.', '_' or '-'.")
    return username


def validate_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 8:
        raise AuthError("Password must be at least 8 characters long.")
    if len(password) > 1024:
        raise AuthError("Password is too long.")
    return password


def hash_password(password: str) -> str:
    return _HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _HASHER.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def register_user(username: str, password: str) -> User:
    name = normalize_username(username)
    pw = validate_password(password)
    pw_hash = hash_password(pw)
    try:
        with session_scope() as db:
            user = User(username=name, password_hash=pw_hash)
            db.add(user)
            db.flush()
            return user
    except IntegrityError as exc:
        raise DuplicateUserError("That username is already taken.") from exc


def authenticate_user(username: str, password: str) -> User | None:
    try:
        name = normalize_username(username)
    except AuthError:
        verify_password(_dummy_hash(), password or "")
        return None
    if not password or len(password) > 1024:
        verify_password(_dummy_hash(), "invalid")
        return None
    with session_scope() as db:
        user = db.scalar(select(User).where(User.username == name))
        if user is None:
            verify_password(_dummy_hash(), password)
            return None
        if not verify_password(user.password_hash, password):
            return None
        if _HASHER.check_needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)
        return user


def create_session(user: User) -> tuple[str, SessionInfo]:
    """Create a new short-lived session. Returns (opaque_cookie_token, session_info)."""
    raw_token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)
    now = _now()
    expires_at = now + timedelta(seconds=get_settings().session_ttl_s)
    with session_scope() as db:
        db.execute(delete(AuthSession).where(AuthSession.user_id == user.id, AuthSession.expires_at <= now))
        row = AuthSession(
            token_hash=_hash_token(raw_token),
            user_id=user.id,
            username=user.username,
            csrf_token=csrf_token,
            expires_at=expires_at,
        )
        db.add(row)
        db.flush()
        info = SessionInfo(
            id=row.id,
            user_id=row.user_id,
            username=row.username,
            csrf_token=row.csrf_token,
            expires_at=expires_at,
        )
    return raw_token, info


def get_session(raw_token: str | None) -> SessionInfo | None:
    if not raw_token or len(raw_token) > 256:
        return None
    token_hash = _hash_token(raw_token)
    now = _now()
    with session_scope() as db:
        row = db.scalar(select(AuthSession).where(AuthSession.token_hash == token_hash))
        if row is None:
            return None
        exp = _aware(row.expires_at)
        if exp <= now:
            db.delete(row)
            return None
        return SessionInfo(
            id=row.id,
            user_id=row.user_id,
            username=row.username,
            csrf_token=row.csrf_token,
            expires_at=exp,
        )


def delete_session(raw_token: str | None) -> None:
    if not raw_token:
        return
    with session_scope() as db:
        db.execute(delete(AuthSession).where(AuthSession.token_hash == _hash_token(raw_token)))


class SlidingWindowLimiter:
    """In-memory per-key sliding-window rate limiter for auth endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, dq: deque[float], cutoff: float) -> None:
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def retry_after(self, key: str, max_hits: int, window_s: int) -> int:
        """Seconds until allowed, or 0 if currently allowed."""
        now = time.monotonic()
        with self._lock:
            dq = self._hits.get(key)
            if not dq:
                return 0
            self._prune(dq, now - window_s)
            if len(dq) < max_hits:
                return 0
            return max(1, math.ceil(window_s - (now - dq[0])))

    def record(self, key: str, window_s: int) -> None:
        now = time.monotonic()
        with self._lock:
            dq = self._hits[key]
            self._prune(dq, now - window_s)
            dq.append(now)

    def check_and_record(self, key: str, max_hits: int, window_s: int) -> int:
        """Atomically check limit and record a hit. Returns Retry-After seconds, or 0 if allowed."""
        now = time.monotonic()
        with self._lock:
            dq = self._hits[key]
            self._prune(dq, now - window_s)
            if len(dq) >= max_hits:
                return max(1, math.ceil(window_s - (now - dq[0])))
            dq.append(now)
            return 0

    def clear(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class RedisSlidingWindowLimiter:
    """Shared Redis sliding-window rate limiter for multi-replica deployments."""

    _CHECK_AND_RECORD_LUA = """
    local key = KEYS[1]
    local now = tonumber(ARGV[1])
    local window_s = tonumber(ARGV[2])
    local max_hits = tonumber(ARGV[3])
    local member = ARGV[4]
    redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window_s)
    local count = redis.call('ZCARD', key)
    if count >= max_hits then
        local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
        if #oldest >= 2 then
            local wait = math.ceil(window_s - (now - tonumber(oldest[2])))
            if wait < 1 then wait = 1 end
            return wait
        end
        return 1
    end
    redis.call('ZADD', key, now, member)
    redis.call('EXPIRE', key, math.ceil(window_s) + 1)
    return 0
    """

    def __init__(self, redis_client=None, prefix: str = "mm:rl:") -> None:
        self._client = redis_client
        self._prefix = prefix

    def _redis(self):
        if self._client is None:
            import redis

            self._client = redis.Redis.from_url(get_settings().redis_url, decode_responses=True)
        return self._client

    def _key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def retry_after(self, key: str, max_hits: int, window_s: int) -> int:
        r = self._redis()
        rkey = self._key(key)
        now = time.time()
        r.zremrangebyscore(rkey, "-inf", now - window_s)
        if r.zcard(rkey) < max_hits:
            return 0
        oldest = r.zrange(rkey, 0, 0, withscores=True)
        if not oldest:
            return 1
        return max(1, math.ceil(window_s - (now - float(oldest[0][1]))))

    def record(self, key: str, window_s: int) -> None:
        r = self._redis()
        rkey = self._key(key)
        now = time.time()
        r.zremrangebyscore(rkey, "-inf", now - window_s)
        r.zadd(rkey, {f"{now}:{secrets.token_hex(6)}": now})
        r.expire(rkey, math.ceil(window_s) + 1)

    def check_and_record(self, key: str, max_hits: int, window_s: int) -> int:
        r = self._redis()
        now = time.time()
        member = f"{now}:{secrets.token_hex(6)}"
        return int(r.eval(self._CHECK_AND_RECORD_LUA, 1, self._key(key), now, window_s, max_hits, member))

    def clear(self, key: str) -> None:
        self._redis().delete(self._key(key))

    def reset(self) -> None:
        r = self._redis()
        for k in list(r.scan_iter(match=f"{self._prefix}*")):
            r.delete(k)


class ConfiguredLimiter:
    """Uses in-memory limiter by default (no-Docker dev) or Redis when RATE_LIMIT_BACKEND=redis."""

    def __init__(self, prefix: str) -> None:
        self._memory = SlidingWindowLimiter()
        self._redis = RedisSlidingWindowLimiter(prefix=prefix)

    def _active(self):
        return self._redis if get_settings().rate_limit_backend.lower() == "redis" else self._memory

    def retry_after(self, key: str, max_hits: int, window_s: int) -> int:
        return self._active().retry_after(key, max_hits, window_s)

    def record(self, key: str, window_s: int) -> None:
        self._active().record(key, window_s)

    def check_and_record(self, key: str, max_hits: int, window_s: int) -> int:
        return self._active().check_and_record(key, max_hits, window_s)

    def clear(self, key: str) -> None:
        self._active().clear(key)

    def reset(self) -> None:
        self._memory.reset()
        if get_settings().rate_limit_backend.lower() == "redis":
            self._redis.reset()


rate_limiter = ConfiguredLimiter(prefix="mm:rl:auth:")
