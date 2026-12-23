"""Human-in-the-loop gate for risky actions, shared by chat, MCP and A2A.

An agent can only *request* an action. A person decides through the REST API / web page,
and the stored arguments are what runs, so the model cannot change them after approval.

  pending -> executing -> completed | failed | needs_checking
          -> rejected
          -> expired
"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update

from app.config import get_settings
from app.services import sources
from app.storage.db import Approval, Message, session_scope

LOCAL = "local"


class ApprovalError(ValueError):
    """The approval does not exist or was already decided."""


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).isoformat()  # SQLite drops the zone


def to_dict(a: Approval) -> dict:
    return {"id": str(a.id), "origin": a.origin, "server": a.server, "tool": a.tool, "args": a.args,
            "summary": a.summary, "status": a.status, "result": a.result,
            "conversation_id": str(a.conversation_id) if a.conversation_id else None,
            "created_at": _iso(a.created_at), "expires_at": _iso(a.expires_at),
            "decided_at": _iso(a.decided_at)}


def recover_stuck_executing() -> int:
    """On server startup, mark interrupted 'executing' approvals as 'needs_checking'.
    Never retry them automatically: the action may already have partially or fully run."""
    msg = (
        "Server restarted while this action was executing. "
        "It was not retried automatically—check whether it completed."
    )
    with session_scope() as db:
        rows = db.scalars(select(Approval).where(Approval.status == "executing")).all()
        for a in rows:
            a.status = "needs_checking"
            a.result = a.result or msg
            if a.conversation_id:
                db.add(Message(conversation_id=a.conversation_id, role="assistant", content=a.result,
                               meta={"approval_result": str(a.id)}))
        return len(rows)


def _expire_old(db, owner: str) -> None:
    db.execute(update(Approval).where(Approval.owner == owner, Approval.status == "pending",
                                      Approval.expires_at <= _now()).values(status="expired"))


def request(owner: str, tool: str, args: dict, summary: str, origin: str, server: str = LOCAL,
            conversation_id: uuid.UUID | None = None, task_ref: str | None = None) -> dict:
    """Record an action to approve. A repeated identical request returns the waiting one."""
    with session_scope() as db:
        _expire_old(db, owner)
        waiting = db.scalars(select(Approval).where(
            Approval.owner == owner, Approval.status == "pending", Approval.server == server,
            Approval.tool == tool, Approval.origin == origin)).all()
        for a in waiting:
            if a.args == args and a.conversation_id == conversation_id and a.task_ref == task_ref:
                return to_dict(a)
        a = Approval(owner=owner, origin=origin, server=server, tool=tool, args=args, summary=summary,
                     conversation_id=conversation_id, task_ref=task_ref,
                     expires_at=_now() + timedelta(seconds=get_settings().approval_ttl_s))
        db.add(a)
        db.flush()
        return to_dict(a)


def request_delete(owner: str, source_id: str, origin: str, **kw) -> dict:
    name = sources.get_filename(owner, source_id)  # raises LookupError for someone else's source
    return request(owner, "delete_source", {"source_id": str(sources.as_uuid(source_id))},
                   f'Permanently delete "{name}" and everything indexed from it.', origin, **kw)


def get(owner: str, approval_id: str | uuid.UUID) -> dict:
    try:
        aid = uuid.UUID(str(approval_id))
    except ValueError as e:
        raise ApprovalError("approval not found") from e
    with session_scope() as db:
        _expire_old(db, owner)
        a = db.scalar(select(Approval).where(Approval.id == aid, Approval.owner == owner))
        if not a:
            raise ApprovalError("approval not found")
        return to_dict(a)


def for_task(owner: str, task_ref: str) -> dict | None:
    with session_scope() as db:
        _expire_old(db, owner)
        a = db.scalar(select(Approval).where(Approval.owner == owner, Approval.task_ref == task_ref)
                      .order_by(Approval.created_at.desc()))
        return to_dict(a) if a else None


def list_pending(owner: str) -> list[dict]:
    with session_scope() as db:
        _expire_old(db, owner)
        rows = db.scalars(select(Approval).where(Approval.owner == owner, Approval.status == "pending")
                          .order_by(Approval.created_at)).all()
        return [to_dict(a) for a in rows]


def list_history(owner: str, limit: int = 100) -> list[dict]:
    bounded = max(1, min(limit, 500))
    with session_scope() as db:
        _expire_old(db, owner)
        rows = db.scalars(select(Approval).where(Approval.owner == owner)
                          .order_by(Approval.created_at.desc()).limit(bounded)).all()
        return [to_dict(a) for a in rows]


def _execute(owner: str, a: dict) -> str:
    if a["server"] == LOCAL:
        if a["tool"] != "delete_source":
            raise ValueError(f"no such local action: {a['tool']}")
        return f'Deleted "{sources.delete_source(owner, a["args"]["source_id"])}".'
    from app.agent.hub import ToolHub  # imported here: the hub depends on this module
    return ToolHub(owner).call(a["server"], a["tool"], a["args"])


def decide(owner: str, approval_id: str | uuid.UUID, approve: bool) -> dict:
    current = get(owner, approval_id)
    aid = uuid.UUID(current["id"])
    with session_scope() as db:
        # Conditional update: of two simultaneous clicks, only one gets to run the action.
        claimed = db.execute(
            update(Approval).where(Approval.id == aid, Approval.owner == owner,
                                   Approval.status == "pending", Approval.expires_at > _now())
            .values(status="executing" if approve else "rejected", decided_at=_now())).rowcount
    if claimed != 1:
        raise ApprovalError(f"already {get(owner, aid)['status']}")

    status, result = "rejected", "Rejected. Nothing was changed."
    if approve:
        try:
            status, result = "completed", _execute(owner, current)
        except Exception as e:  # noqa: BLE001 - the outcome is recorded and shown to the person
            status, result = "failed", f"Approved, but the action failed: {e}"
    with session_scope() as db:
        a = db.get(Approval, aid)
        a.status, a.result = status, result
        if a.conversation_id:
            db.add(Message(conversation_id=a.conversation_id, role="assistant", content=result,
                           meta={"approval_result": str(aid)}))
        return to_dict(a)
