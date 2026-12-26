"""PostgreSQL-backed AgentTask lifecycle service with atomic state transitions.

PostgreSQL remains the durable source of truth for task status, execution
metadata, and outputs. All state transitions use SQL conditional UPDATEs
(`WHERE id = :task_id AND status IN (...)`) so concurrent workers cannot
claim or overwrite the same task via a racy read-then-write sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
import uuid

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from backend.models.database_models import AgentTask, Conversation
from backend.services.approval_service import sanitize_text

VALID_TASK_STATUSES: frozenset[str] = frozenset(
    {
        "pending",
        "queued",
        "running",
        "awaiting_approval",
        "completed",
        "rejected",
        "failed",
        "cancelled",
    }
)

TERMINAL_TASK_STATUSES: frozenset[str] = frozenset(
    {"completed", "rejected", "failed", "cancelled"}
)

DEFAULT_STALE_QUEUED_TIMEOUT_S = 300.0
DEFAULT_STALE_RUNNING_TIMEOUT_S = 600.0

ALLOWED_TASK_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"queued", "running", "awaiting_approval", "failed", "cancelled"}),
    "queued": frozenset({"running", "failed", "cancelled"}),
    "running": frozenset({"awaiting_approval", "completed", "rejected", "failed", "cancelled"}),
    "awaiting_approval": frozenset({"running", "completed", "rejected", "failed", "cancelled"}),
    "completed": frozenset(),
    "rejected": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}

# Precomputed reverse lookup: target_status -> allowed source statuses
_ALLOWED_FROM_STATUS: dict[str, tuple[str, ...]] = {
    target: tuple(
        sorted(src for src, targets in ALLOWED_TASK_TRANSITIONS.items() if target in targets)
    )
    for target in VALID_TASK_STATUSES
}


class InvalidTaskIdError(ValueError):
    """Raised when a task ID is not a valid UUID."""


class TaskNotFoundError(LookupError):
    """Raised when a requested AgentTask record does not exist."""


class InvalidTaskStatusError(ValueError):
    """Raised when an unknown task status value is supplied."""


class TaskTransitionConflictError(RuntimeError):
    """Raised when a requested transition is disallowed from the current status."""


@dataclass(frozen=True)
class TaskTransitionResult:
    """Outcome of an atomic conditional task state transition."""

    transitioned: bool
    task: AgentTask | None
    previous_status: str | None = None
    status: str | None = None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_uuid(value: str, label: str = "task ID") -> str:
    cleaned = (value or "").strip()
    try:
        return str(uuid.UUID(cleaned))
    except (ValueError, AttributeError) as exc:
        raise InvalidTaskIdError(f"Invalid {label} format. Expected a valid UUID.") from exc


def create_task(
    db: Session,
    *,
    user_query: str,
    owner_id: str | None = None,
    conversation_id: str | None = None,
    task_id: str | None = None,
    status: str = "pending",
    celery_task_id: str | None = None,
) -> AgentTask:
    """Create a new AgentTask record with validated status and UUIDs."""
    cleaned_query = (user_query or "").strip()
    if not cleaned_query:
        raise ValueError("user_query is required.")

    cleaned_status = (status or "pending").strip().lower()
    if cleaned_status not in VALID_TASK_STATUSES:
        raise InvalidTaskStatusError(f"Unsupported task status: '{cleaned_status}'.")

    valid_owner_id = (
        _validate_uuid(owner_id, label="owner ID")
        if owner_id is not None and str(owner_id).strip()
        else None
    )
    valid_task_id = (
        _validate_uuid(task_id, label="task ID")
        if task_id and task_id.strip()
        else str(uuid.uuid4())
    )
    valid_conv_id = (
        _validate_uuid(conversation_id, label="conversation ID")
        if conversation_id and conversation_id.strip()
        else None
    )

    if valid_conv_id is not None:
        conv = db.get(Conversation, valid_conv_id)
        if conv is not None:
            if valid_owner_id is not None:
                if not conv.owner_id or str(conv.owner_id) != str(valid_owner_id):
                    raise TaskNotFoundError(
                        f"Conversation '{valid_conv_id}' was not found."
                    )
            elif conv.owner_id is not None:
                raise TaskNotFoundError(
                    f"Conversation '{valid_conv_id}' was not found."
                )

    now = _utc_now()
    task = AgentTask(
        id=valid_task_id,
        owner_id=valid_owner_id,
        conversation_id=valid_conv_id,
        user_query=cleaned_query,
        status=cleaned_status,
        celery_task_id=(celery_task_id or "").strip() or None,
        attempt_count=0,
        created_at=now,
        updated_at=now,
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


def get_task(db: Session, task_id: str) -> AgentTask:
    """Retrieve an AgentTask by UUID or raise TaskNotFoundError."""
    valid_id = _validate_uuid(task_id)
    task = db.get(AgentTask, valid_id)
    if task is None:
        raise TaskNotFoundError(f"Task '{valid_id}' was not found.")
    return task


def get_task_for_owner(db: Session, task_id: str, owner_id: str | None) -> AgentTask:
    """Retrieve an AgentTask only if it strictly belongs to `owner_id`.

    Fails closed by raising TaskNotFoundError (HTTP 404) when the task does not
    exist, has NULL ownership (legacy record), or belongs to another user.
    """
    valid_id = _validate_uuid(task_id)
    task = db.get(AgentTask, valid_id)
    if (
        task is None
        or not owner_id
        or not task.owner_id
        or str(task.owner_id) != str(owner_id)
    ):
        raise TaskNotFoundError(f"Task '{valid_id}' was not found.")
    return task


def list_tasks(
    db: Session,
    *,
    owner_id: str | None = None,
    require_owner: bool = False,
    status: str | None = None,
    conversation_id: str | None = None,
    skip: int = 0,
    limit: int = 20,
) -> tuple[list[AgentTask], int]:
    """List AgentTask records with optional filtering and pagination.

    When `require_owner=True`, missing `owner_id` returns an empty result and
    NULL-owner historical rows are never included.
    """
    safe_skip = max(0, int(skip))
    safe_limit = max(1, min(int(limit), 100))

    if require_owner and not owner_id:
        return [], 0

    filters = []
    if owner_id is not None:
        filters.append(AgentTask.owner_id == str(owner_id))
    if status and status.strip():
        cleaned_status = status.strip().lower()
        if cleaned_status not in VALID_TASK_STATUSES:
            raise InvalidTaskStatusError(f"Unsupported task status: '{cleaned_status}'.")
        filters.append(AgentTask.status == cleaned_status)
    if conversation_id and conversation_id.strip():
        filters.append(
            AgentTask.conversation_id
            == _validate_uuid(conversation_id, label="conversation ID")
        )

    total = db.scalar(select(func.count(AgentTask.id)).where(*filters)) or 0
    rows = list(
        db.scalars(
            select(AgentTask)
            .where(*filters)
            .order_by(AgentTask.created_at.desc())
            .offset(safe_skip)
            .limit(safe_limit)
        ).all()
    )
    return rows, int(total)


def _atomic_transition(
    db: Session,
    *,
    task_id: str,
    target_status: str,
    allowed_from: tuple[str, ...] | None = None,
    extra_values: dict[str, Any] | None = None,
    raise_on_conflict: bool = False,
) -> TaskTransitionResult:
    """Execute a single atomic SQL conditional UPDATE for task status."""
    valid_id = _validate_uuid(task_id)
    if target_status not in VALID_TASK_STATUSES:
        raise InvalidTaskStatusError(f"Unsupported task status: '{target_status}'.")

    sources = (
        allowed_from
        if allowed_from is not None
        else _ALLOWED_FROM_STATUS[target_status]
    )
    if not sources:
        raise TaskTransitionConflictError(
            f"No transitions are allowed into status '{target_status}'."
        )

    now = _utc_now()
    values: dict[str, Any] = {
        "status": target_status,
        "updated_at": now,
    }
    if target_status in TERMINAL_TASK_STATUSES:
        values["completed_at"] = now
    if extra_values:
        values.update(extra_values)

    stmt = (
        update(AgentTask)
        .where(AgentTask.id == valid_id, AgentTask.status.in_(sources))
        .values(**values)
        .execution_options(synchronize_session=False)
    )
    result = db.execute(stmt)
    db.commit()
    db.expire_all()

    task = db.get(AgentTask, valid_id)
    if task is None:
        raise TaskNotFoundError(f"Task '{valid_id}' was not found.")

    if result.rowcount == 1:
        return TaskTransitionResult(
            transitioned=True,
            task=task,
            status=task.status,
        )

    if raise_on_conflict:
        raise TaskTransitionConflictError(
            f"Cannot transition task '{valid_id}' from status '{task.status}' "
            f"to '{target_status}'."
        )
    return TaskTransitionResult(
        transitioned=False,
        task=task,
        previous_status=task.status,
        status=task.status,
    )


def mark_queued(
    db: Session,
    task_id: str,
    *,
    celery_task_id: str | None = None,
    raise_on_conflict: bool = False,
) -> TaskTransitionResult:
    """Atomically transition a pending task to `queued`."""
    extra: dict[str, Any] = {}
    if celery_task_id is not None:
        extra["celery_task_id"] = celery_task_id.strip() or None
    return _atomic_transition(
        db,
        task_id=task_id,
        target_status="queued",
        allowed_from=("pending",),
        extra_values=extra,
        raise_on_conflict=raise_on_conflict,
    )


def mark_running(
    db: Session,
    task_id: str,
    *,
    allowed_from: tuple[str, ...] = ("queued", "pending", "awaiting_approval"),
    celery_task_id: str | None = None,
    raise_on_conflict: bool = False,
) -> TaskTransitionResult:
    """Atomically claim a task into `running` and increment attempt_count."""
    extra: dict[str, Any] = {
        "started_at": _utc_now(),
        "attempt_count": AgentTask.attempt_count + 1,
    }
    if celery_task_id is not None:
        extra["celery_task_id"] = celery_task_id.strip() or None
    return _atomic_transition(
        db,
        task_id=task_id,
        target_status="running",
        allowed_from=allowed_from,
        extra_values=extra,
        raise_on_conflict=raise_on_conflict,
    )


def claim_queued_task(
    db: Session,
    task_id: str,
    *,
    celery_task_id: str | None = None,
) -> TaskTransitionResult:
    """Strict atomic worker claim: succeeds ONLY when current status is `queued`."""
    return mark_running(
        db,
        task_id,
        allowed_from=("queued",),
        celery_task_id=celery_task_id,
        raise_on_conflict=False,
    )


def claim_awaiting_task(
    db: Session,
    task_id: str,
    *,
    celery_task_id: str | None = None,
) -> TaskTransitionResult:
    """Strict atomic worker claim for resume: succeeds ONLY when status is `awaiting_approval`."""
    return mark_running(
        db,
        task_id,
        allowed_from=("awaiting_approval",),
        celery_task_id=celery_task_id,
        raise_on_conflict=False,
    )


def mark_awaiting_approval(
    db: Session,
    task_id: str,
    *,
    raise_on_conflict: bool = False,
) -> TaskTransitionResult:
    """Atomically transition a task into `awaiting_approval`."""
    return _atomic_transition(
        db,
        task_id=task_id,
        target_status="awaiting_approval",
        raise_on_conflict=raise_on_conflict,
    )


def mark_completed(
    db: Session,
    task_id: str,
    *,
    final_output: str | None = None,
    raise_on_conflict: bool = False,
) -> TaskTransitionResult:
    """Atomically transition a task into `completed`."""
    extra: dict[str, Any] = {"error_message": None}
    if final_output is not None:
        extra["final_output"] = final_output
    return _atomic_transition(
        db,
        task_id=task_id,
        target_status="completed",
        extra_values=extra,
        raise_on_conflict=raise_on_conflict,
    )


def mark_rejected(
    db: Session,
    task_id: str,
    *,
    error_message: str | None = "Human approval was rejected.",
    raise_on_conflict: bool = False,
) -> TaskTransitionResult:
    """Atomically transition a task into `rejected` without saving final output."""
    extra: dict[str, Any] = {
        "final_output": "",
        "error_message": sanitize_text(error_message),
    }
    return _atomic_transition(
        db,
        task_id=task_id,
        target_status="rejected",
        extra_values=extra,
        raise_on_conflict=raise_on_conflict,
    )


def mark_failed(
    db: Session,
    task_id: str,
    *,
    error_message: str | None = None,
    raise_on_conflict: bool = False,
) -> TaskTransitionResult:
    """Atomically transition a task into `failed` with redacted error details."""
    extra: dict[str, Any] = {"error_message": sanitize_text(error_message)}
    return _atomic_transition(
        db,
        task_id=task_id,
        target_status="failed",
        extra_values=extra,
        raise_on_conflict=raise_on_conflict,
    )


def mark_cancelled(
    db: Session,
    task_id: str,
    *,
    error_message: str | None = "Task was cancelled.",
    raise_on_conflict: bool = False,
) -> TaskTransitionResult:
    """Atomically transition a task into `cancelled`."""
    extra: dict[str, Any] = {"error_message": sanitize_text(error_message)}
    return _atomic_transition(
        db,
        task_id=task_id,
        target_status="cancelled",
        extra_values=extra,
        raise_on_conflict=raise_on_conflict,
    )


def find_stale_tasks(
    db: Session,
    *,
    queued_timeout_s: float = DEFAULT_STALE_QUEUED_TIMEOUT_S,
    running_timeout_s: float = DEFAULT_STALE_RUNNING_TIMEOUT_S,
    now: datetime | None = None,
    limit: int = 100,
) -> dict[str, list[AgentTask]]:
    """Read-only detector for tasks stuck in `queued` or `running`.

    Never mutates rows and never treats `awaiting_approval` tasks as stale.
    Uses existing timestamps (`updated_at` for `queued`, `started_at` or
    `updated_at` for `running`). Note: true worker liveness detection requires
    a heartbeat/lease column (future migration).
    """
    cutoff_now = _as_utc(now) if now is not None else _utc_now()
    safe_limit = max(1, min(int(limit), 500))
    safe_queued_s = max(0.0, float(queued_timeout_s))
    safe_running_s = max(0.0, float(running_timeout_s))

    queued_rows = list(
        db.scalars(
            select(AgentTask)
            .where(AgentTask.status == "queued")
            .order_by(AgentTask.updated_at.asc())
            .limit(safe_limit)
        ).all()
    )
    running_rows = list(
        db.scalars(
            select(AgentTask)
            .where(AgentTask.status == "running")
            .order_by(AgentTask.started_at.asc(), AgentTask.updated_at.asc())
            .limit(safe_limit)
        ).all()
    )

    stale_queued = [
        task
        for task in queued_rows
        if (cutoff_now - _as_utc(task.updated_at)).total_seconds() >= safe_queued_s
    ]
    stale_running = [
        task
        for task in running_rows
        if (
            cutoff_now - _as_utc(task.started_at or task.updated_at)
        ).total_seconds()
        >= safe_running_s
    ]
    return {
        "stale_queued": stale_queued,
        "stale_running": stale_running,
    }
