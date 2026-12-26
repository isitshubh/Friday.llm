"""Permission queue: every sensitive action waits for an explicit user decision."""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

from .db import Database

DECISION_LABELS = {
    "once": "approved_once",
    "session": "approved_session",
    "deny": "denied",
}


def format_preview(action: str, target: str, risk: str = "Low", detail: str = "") -> str:
    first = f"Action: {action} -> {target} (Risk: {risk})"
    return first + (f"\n{detail}" if detail else "")


@dataclass
class PermissionRequest:
    id: str
    action: str
    target: str
    preview: str
    risk: str = "Low"
    detail: str = ""
    created_at: float = field(default_factory=time.time)
    future: asyncio.Future[str] | None = field(default=None, repr=False, compare=False)


class PermissionQueue:
    """FIFO queue of approval requests backed by asyncio futures.

    ``resolve`` is called from the UI (button click or Up/Down + Enter); the
    waiting tool coroutine resumes with True (approved) or False (denied).
    Every decision is written to the SQLite ``audit_log`` table.
    """

    def __init__(
        self,
        db: Database | None = None,
        session_id: str | None = None,
        on_change: Callable[[], None] | None = None,
        auto_deny: bool = False,
    ):
        self.db = db
        self.session_id = session_id
        self._on_change = on_change
        self.auto_deny = auto_deny
        self.pending: list[PermissionRequest] = []
        self.session_allows: set[tuple[str, str]] = set()
        self.history: list[tuple[str, str, str]] = []

    # ------------------------------------------------------------------ helpers
    def _notify(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                pass

    def _audit(self, action: str, target: str, decision: str, risk: str = "", detail: str = "") -> None:
        if self.db is not None:
            self.db.add_audit(action, target, decision, risk=risk, detail=detail, session_id=self.session_id)

    def is_session_allowed(self, action: str, target: str) -> bool:
        return (action, str(target)) in self.session_allows

    # ------------------------------------------------------------------ requests
    async def request(
        self,
        action: str,
        target: str,
        preview: str | None = None,
        risk: str = "Low",
        detail: str = "",
    ) -> bool:
        target = str(target)
        preview = preview or format_preview(action, target, risk, detail)
        key = (action, target)
        if key in self.session_allows:
            self._audit(action, target, "auto_session", risk, detail or "allowed for this session")
            self.history.append((action, target, "auto_session"))
            return True
        if self.auto_deny:
            self._audit(action, target, "denied", risk, detail or "auto-denied (non-interactive mode)")
            self.history.append((action, target, "denied"))
            return False

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()
        req = PermissionRequest(
            id=uuid.uuid4().hex[:8],
            action=action,
            target=target,
            preview=preview,
            risk=risk,
            detail=detail,
            future=fut,
        )
        self.pending.append(req)
        self._notify()
        try:
            decision = await fut
        except asyncio.CancelledError:
            if req in self.pending:
                self.pending.remove(req)
                self._audit(action, target, "denied", risk, detail="cancelled before a decision")
                self.history.append((action, target, "denied"))
                self._notify()
            raise
        return decision in ("once", "session")

    def resolve(self, request_id: str, decision: str) -> bool:
        """Resolve a pending request. ``decision`` is 'once', 'session' or 'deny'."""
        if decision not in DECISION_LABELS:
            raise ValueError(f"unknown permission decision: {decision!r}")
        req = next((r for r in self.pending if r.id == request_id), None)
        if req is None:
            return False
        self.pending.remove(req)
        label = DECISION_LABELS[decision]
        if decision == "session":
            self.session_allows.add((req.action, req.target))
        self._audit(req.action, req.target, label, req.risk, req.detail)
        self.history.append((req.action, req.target, label))
        fut = req.future
        if fut is not None and not fut.done():
            fut.set_result(decision)
        self._notify()
        return True
