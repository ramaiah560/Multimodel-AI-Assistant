"""Structured JSON logging (without private content), request limits, and LLM usage metrics."""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import select
from starlette.responses import JSONResponse

from app.config import get_settings
from app.services.auth import ConfiguredLimiter

log = logging.getLogger(__name__)

_UPLOAD_PATHS = {"/v1/sources", "/v1/query", "/v1/query/stream", "/v1/chat"}
_LIMITED_PREFIXES = ("/v1/", "/mcp", "/a2a")
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_RESERVED_ATTRS = frozenset(logging.makeLogRecord({}).__dict__.keys())
_CONFIGURED = False

request_limiter = ConfiguredLimiter(prefix="mm:rl:req:")


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON without leaking request/prompt bodies."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging() -> None:
    global _CONFIGURED
    level_name = get_settings().log_level.upper()
    level = getattr(logging, level_name, logging.INFO)
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)
    if _CONFIGURED:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    app_logger.handlers = [handler]
    app_logger.propagate = False
    _CONFIGURED = True


def _max_body_bytes(path: str) -> int:
    s = get_settings()
    if path in _UPLOAD_PATHS:
        # Multipart upload overhead on top of max_upload_mb
        return (s.max_upload_mb + 2) * 1024 * 1024
    return s.max_json_body_bytes


def _is_limited_path(path: str) -> bool:
    if path == "/healthz" or path.startswith("/v1/assets/"):
        return False
    return any(path == p.rstrip("/") or path.startswith(p) for p in _LIMITED_PREFIXES)


def _client_ip(scope) -> str:
    client = scope.get("client")
    return client[0] if client and client[0] else "unknown"


class RequestLimitMiddleware:
    """Plain ASGI middleware (safe for SSE streaming): request id, body size cap, RPM limit,
    security headers, and structured access logs with zero private content."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        path = scope.get("path", "")
        method = scope.get("method", "GET")
        req_headers = dict(scope.get("headers") or [])
        incoming_id = req_headers.get(b"x-request-id", b"").decode("latin-1").strip()
        request_id = incoming_id if _SAFE_REQUEST_ID.match(incoming_id) else uuid.uuid4().hex
        start = time.perf_counter()
        status_code = 500

        def sec_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
            hdrs = {
                "X-Request-Id": request_id,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "same-origin",
                "X-Frame-Options": "DENY",
            }
            if extra:
                hdrs.update(extra)
            return hdrs

        async def finish_json(code: int, body: dict, extra: dict[str, str] | None = None):
            resp = JSONResponse(body, status_code=code, headers=sec_headers(extra))
            await resp(scope, receive, send)
            log.info(
                "request",
                extra={
                    "event": "http_request",
                    "request_id": request_id,
                    "method": method,
                    "path": path,
                    "status": code,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                },
            )

        # Enforce declared Content-Length before reading body
        raw_len = req_headers.get(b"content-length")
        if raw_len is not None:
            try:
                content_len = int(raw_len.decode("latin-1").strip())
            except ValueError:
                return await finish_json(400, {"detail": "invalid Content-Length"})
            if content_len > _max_body_bytes(path):
                return await finish_json(413, {"detail": "request body too large"})

        # Enforce per-IP request rate limit
        s = get_settings()
        if s.rate_limit_rpm > 0 and _is_limited_path(path):
            wait = request_limiter.check_and_record(f"rpm:{_client_ip(scope)}", s.rate_limit_rpm, 60)
            if wait:
                return await finish_json(
                    429,
                    {"detail": "rate limit exceeded"},
                    extra={"Retry-After": str(wait)},
                )

        async def send_with_headers(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                existing = {k.lower() for k, _ in headers}
                for k, v in sec_headers().items():
                    if k.lower().encode("latin-1") not in existing:
                        headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            if not path.startswith("/v1/assets/"):
                log.info(
                    "request",
                    extra={
                        "event": "http_request",
                        "request_id": request_id,
                        "method": method,
                        "path": path,
                        "status": status_code,
                        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                    },
                )


def record_llm_usage(
    provider: str,
    model: str,
    operation: str,
    latency_ms: float,
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    ok: bool = True,
    error_type: str | None = None,
) -> None:
    """Persist token/latency metadata without storing prompts, answers, or error text."""
    rounded = round(latency_ms, 1)
    log.info(
        "llm_call",
        extra={
            "event": "llm_call",
            "provider": provider,
            "model": model,
            "operation": operation,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": rounded,
            "ok": ok,
            "error_type": error_type,
        },
    )
    try:
        from app.storage.db import LLMUsage, session_scope

        with session_scope() as db:
            db.add(
                LLMUsage(
                    provider=provider,
                    model=model,
                    operation=operation,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=rounded,
                    ok=ok,
                    error_type=error_type,
                )
            )
    except Exception as exc:  # noqa: BLE001 - metrics must never break answering
        log.warning("llm_usage_write_failed", extra={"event": "metrics_error", "error_type": type(exc).__name__})


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round((len(s) - 1) * p)))
    return round(s[idx], 1)


def summarize_llm_usage(limit: int = 1000) -> dict:
    from app.storage.db import LLMUsage, session_scope

    with session_scope() as db:
        rows = db.scalars(select(LLMUsage).order_by(LLMUsage.created_at.desc()).limit(limit)).all()

    by_model: dict[str, dict] = defaultdict(
        lambda: {"calls": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0, "latencies": []}
    )
    all_lat: list[float] = []
    total_in = 0
    total_out = 0
    total_err = 0
    for r in rows:
        key = f"{r.provider}:{r.model}"
        b = by_model[key]
        b["calls"] += 1
        if not r.ok:
            b["errors"] += 1
            total_err += 1
        if r.input_tokens:
            b["input_tokens"] += r.input_tokens
            total_in += r.input_tokens
        if r.output_tokens:
            b["output_tokens"] += r.output_tokens
            total_out += r.output_tokens
        b["latencies"].append(r.latency_ms)
        all_lat.append(r.latency_ms)

    models_out = {
        k: {
            "calls": v["calls"],
            "errors": v["errors"],
            "input_tokens": v["input_tokens"],
            "output_tokens": v["output_tokens"],
            "p50_latency_ms": _pct(v["latencies"], 0.5),
            "p95_latency_ms": _pct(v["latencies"], 0.95),
        }
        for k, v in sorted(by_model.items())
    }
    return {
        "calls": len(rows),
        "errors": total_err,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "p50_latency_ms": _pct(all_lat, 0.5),
        "p95_latency_ms": _pct(all_lat, 0.95),
        "by_model": models_out,
    }
