"""Persistent Human-in-the-Loop (HITL) approval service backed by SQLAlchemy."""

from datetime import datetime, timedelta, timezone
import os
import re
from typing import Any
import uuid

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.models.database_models import AgentTask, ApprovalRequest

DEFAULT_APPROVAL_TTL_HOURS = 24.0
VALID_APPROVAL_STATUSES = {"pending", "approved", "rejected", "expired", "cancelled"}
VALID_DECISIONS = {"approved", "rejected"}

_SECRET_VALUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bAIza[A-Za-z0-9_-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-or-[A-Za-z0-9_-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\b(bearer)\s+[A-Za-z0-9._-]+", re.IGNORECASE), r"\1 [REDACTED]"),
    (
        re.compile(
            r"\b(api[_-]?key|google_api_key|gemini_api_key|openrouter_api_key|"
            r"openai_api_key|anthropic_api_key|authorization|access[_-]?token|"
            r"token|password|passwd|secret|database_url)\s*([:=])\s*[^\s,&\"']+",
            re.IGNORECASE,
        ),
        r"\1\2[REDACTED]",
    ),
    (re.compile(r"postgres(?:ql)?(?:\+\w+)?://\S+", re.IGNORECASE), "[REDACTED]"),
)
_SENSITIVE_KEY_NAMES = {
    "api_key",
    "apikey",
    "google_api_key",
    "gemini_api_key",
    "openai_api_key",
    "openrouter_api_key",
    "anthropic_api_key",
    "password",
    "passwd",
    "secret",
    "token",
    "access_token",
    "authorization",
    "database_url",
    "private_key",
}


class InvalidApprovalIdError(ValueError):
    """Raised when an approval request ID is not a valid UUID."""


class ApprovalNotFoundError(LookupError):
    """Raised when a requested approval record does not exist."""


class ApprovalConflictError(RuntimeError):
    """Raised on duplicate, expired, or already-decided approval requests."""


class InvalidApprovalDecisionError(ValueError):
    """Raised when an approval decision value is invalid."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_uuid(value: str, label: str = "approval request ID") -> str:
    cleaned = (value or "").strip()
    try:
        return str(uuid.UUID(cleaned))
    except (ValueError, AttributeError) as exc:
        raise InvalidApprovalIdError(
            f"Invalid {label} format. Expected a valid UUID."
        ) from exc


def get_default_approval_ttl_hours() -> float:
    """Return configurable default approval expiration TTL in hours (default: 24.0)."""
    raw = os.getenv("APPROVAL_TTL_HOURS", "").strip()
    if not raw:
        return DEFAULT_APPROVAL_TTL_HOURS
    try:
        hours = float(raw)
        return hours if hours > 0 else DEFAULT_APPROVAL_TTL_HOURS
    except ValueError:
        return DEFAULT_APPROVAL_TTL_HOURS


def sanitize_text(value: str | None) -> str | None:
    """Redact credentials, API keys, bearer tokens, and DB URLs from free text."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for pattern, replacement in _SECRET_VALUE_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def sanitize_payload(value: Any) -> Any:
    """Recursively redact sensitive keys and secret-like values in JSON payloads."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.strip().lower() in _SENSITIVE_KEY_NAMES:
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = sanitize_payload(v)
        return cleaned
    if isinstance(value, list):
        return [sanitize_payload(item) for item in value]
    if isinstance(value, str):
        return sanitize_text(value) or ""
    return value


def _resolve_existing_for_step(
    existing: ApprovalRequest,
    *,
    expected_action_type: str,
    now: datetime,
) -> ApprovalRequest:
    """Return an existing approval only when it is matching, pending, and unexpired."""
    if existing.status == "pending" and _as_utc(existing.expires_at) > now:
        if existing.action_type != expected_action_type:
            raise ApprovalConflictError(
                f"Approval step '{existing.approval_step}' already exists for task "
                f"'{existing.task_id}' with a different action_type."
            )
        return existing
    raise ApprovalConflictError(
        f"Approval step '{existing.approval_step}' for task '{existing.task_id}' "
        f"already exists with status '{existing.status}'."
    )


def create_approval_request(
    db: Session,
    *,
    task_id: str,
    action_type: str,
    action_summary: str,
    requested_by_agent: str,
    action_payload: dict[str, Any] | None = None,
    conversation_id: str | None = None,
    approval_step: str | None = None,
    expires_in_hours: float | None = None,
    owner_id: str | None = None,
) -> ApprovalRequest:
    """Create a pending approval request idempotently for `(task_id, approval_step)`.

    Enforced by the database unique constraint `uq_approval_requests_task_step`.
    Handles concurrent `IntegrityError` safely by rolling back and returning the
    existing record only when it matches `action_type`, is still `pending`, and
    has not expired.

    Ownership is derived authoritatively from the associated `AgentTask.owner_id`
    when the task exists in the database.
    """
    valid_task_id = _validate_uuid(task_id, label="task ID")
    valid_conv_id = (
        _validate_uuid(conversation_id, label="conversation ID")
        if conversation_id and conversation_id.strip()
        else None
    )
    cleaned_type = (action_type or "").strip()
    cleaned_summary = sanitize_text(action_summary) or ""
    cleaned_agent = (requested_by_agent or "").strip()
    if not cleaned_type or not cleaned_summary or not cleaned_agent:
        raise ValueError("action_type, action_summary, and requested_by_agent are required.")

    raw_payload = dict(action_payload or {})
    step_key = (
        (approval_step or raw_payload.get("approval_step") or "default").strip()
        or "default"
    )[:64]
    safe_payload = sanitize_payload(raw_payload)

    now = _utc_now()
    existing_stmt = select(ApprovalRequest).where(
        ApprovalRequest.task_id == valid_task_id,
        ApprovalRequest.approval_step == step_key,
    )
    existing = db.scalar(existing_stmt)
    if existing is not None:
        return _resolve_existing_for_step(
            existing,
            expected_action_type=cleaned_type,
            now=now,
        )

    parent_task = db.get(AgentTask, valid_task_id)
    effective_owner_id = parent_task.owner_id if parent_task is not None else owner_id

    ttl_hours = (
        float(expires_in_hours)
        if expires_in_hours is not None and expires_in_hours > 0
        else get_default_approval_ttl_hours()
    )
    record = ApprovalRequest(
        owner_id=effective_owner_id,
        task_id=valid_task_id,
        approval_step=step_key,
        conversation_id=valid_conv_id,
        action_type=cleaned_type,
        action_summary=cleaned_summary[:255],
        action_payload=safe_payload,
        requested_by_agent=cleaned_agent[:64],
        status="pending",
        expires_at=now + timedelta(hours=ttl_hours),
        created_at=now,
    )
    db.add(record)
    try:
        db.commit()
        db.refresh(record)
        return record
    except IntegrityError:
        db.rollback()
        existing_after = db.scalar(existing_stmt)
        if existing_after is None:
            raise
        return _resolve_existing_for_step(
            existing_after,
            expected_action_type=cleaned_type,
            now=now,
        )


def get_approval_request(db: Session, approval_id: str) -> ApprovalRequest:
    """Retrieve a single approval request by UUID."""
    valid_id = _validate_uuid(approval_id)
    record = db.get(ApprovalRequest, valid_id)
    if record is None:
        raise ApprovalNotFoundError(f"Approval request '{valid_id}' was not found.")
    return record


def get_approval_for_owner(
    db: Session,
    approval_id: str,
    owner_id: str | None,
) -> ApprovalRequest:
    """Retrieve an approval request only when its parent task belongs to `owner_id`.

    Ownership is derived authoritatively from `AgentTask.owner_id`. Fails closed
    with ApprovalNotFoundError (HTTP 404) when the approval or parent task does
    not exist, has NULL ownership, has mismatched ownership, or belongs to
    another user.
    """
    valid_id = _validate_uuid(approval_id)
    record = db.get(ApprovalRequest, valid_id)
    if record is None or not owner_id:
        raise ApprovalNotFoundError(f"Approval request '{valid_id}' was not found.")

    task = db.get(AgentTask, record.task_id)
    if (
        task is None
        or not task.owner_id
        or str(task.owner_id) != str(owner_id)
        or (record.owner_id is not None and str(record.owner_id) != str(task.owner_id))
    ):
        raise ApprovalNotFoundError(f"Approval request '{valid_id}' was not found.")
    return record


def list_approval_requests(
    db: Session,
    *,
    owner_id: str | None = None,
    require_owner: bool = False,
    status: str | None = None,
    conversation_id: str | None = None,
    task_id: str | None = None,
    skip: int = 0,
    limit: int = 20,
) -> tuple[list[ApprovalRequest], int]:
    """List approval requests with optional filtering and pagination.

    When `owner_id` or `require_owner=True` is supplied, results are scoped
    authoritatively via a join to `AgentTask.owner_id`, ensuring NULL-owner
    historical records and other users' approvals are never returned.
    """
    safe_skip = max(0, int(skip))
    safe_limit = max(1, min(int(limit), 100))

    if require_owner and not owner_id:
        return [], 0

    filters = []
    use_task_join = owner_id is not None or require_owner
    if use_task_join:
        filters.append(AgentTask.owner_id == str(owner_id))
    if status and status.strip():
        cleaned_status = status.strip().lower()
        if cleaned_status not in VALID_APPROVAL_STATUSES:
            raise ValueError(f"Invalid approval status filter '{status}'.")
        filters.append(ApprovalRequest.status == cleaned_status)
    if conversation_id and conversation_id.strip():
        filters.append(
            ApprovalRequest.conversation_id
            == _validate_uuid(conversation_id, label="conversation ID")
        )
    if task_id and task_id.strip():
        filters.append(
            ApprovalRequest.task_id == _validate_uuid(task_id, label="task ID")
        )

    if use_task_join:
        count_stmt = (
            select(func.count(ApprovalRequest.id))
            .select_from(ApprovalRequest)
            .join(AgentTask, ApprovalRequest.task_id == AgentTask.id)
        )
        list_stmt = (
            select(ApprovalRequest)
            .join(AgentTask, ApprovalRequest.task_id == AgentTask.id)
            .order_by(ApprovalRequest.created_at.desc(), ApprovalRequest.id.desc())
            .offset(safe_skip)
            .limit(safe_limit)
        )
    else:
        count_stmt = select(func.count()).select_from(ApprovalRequest)
        list_stmt = (
            select(ApprovalRequest)
            .order_by(ApprovalRequest.created_at.desc(), ApprovalRequest.id.desc())
            .offset(safe_skip)
            .limit(safe_limit)
        )
    if filters:
        count_stmt = count_stmt.where(*filters)
        list_stmt = list_stmt.where(*filters)

    total = db.scalar(count_stmt) or 0
    items = list(db.scalars(list_stmt).all())
    return items, int(total)


def expire_pending_approvals(
    db: Session,
    *,
    now: datetime | None = None,
) -> int:
    """Atomically mark all overdue pending approval requests as expired."""
    cutoff = _as_utc(now) if now is not None else _utc_now()
    stmt = (
        update(ApprovalRequest)
        .where(
            ApprovalRequest.status == "pending",
            ApprovalRequest.expires_at <= cutoff,
        )
        .values(status="expired")
        .execution_options(synchronize_session=False)
    )
    result = db.execute(stmt)
    db.commit()
    db.expire_all()
    return int(result.rowcount or 0)


def submit_approval_decision(
    db: Session,
    approval_id: str,
    decision: str,
    *,
    decision_note: str | None = None,
    decided_by: str | None = None,
    authorized_actor: str | None = None,
    now: datetime | None = None,
) -> ApprovalRequest:
    """Atomically record an 'approved' or 'rejected' decision for a pending request.

    Authorization integration point:
        `decided_by` is stored purely as descriptive metadata and MUST NOT be
        trusted for authorization. Future API routes should pass an
        authenticated identity in `authorized_actor` obtained from a FastAPI
        auth dependency.
    """
    valid_id = _validate_uuid(approval_id)
    cleaned_decision = (decision or "").strip().lower()
    if cleaned_decision not in VALID_DECISIONS:
        raise InvalidApprovalDecisionError(
            f"Invalid decision '{decision}'. Must be 'approved' or 'rejected'."
        )

    current_time = _as_utc(now) if now is not None else _utc_now()
    if authorized_actor is not None:
        cleaned_actor = authorized_actor.strip()
        actor = cleaned_actor or None
    else:
        actor = (decided_by or "").strip() or None
    safe_note = sanitize_text(decision_note)

    # Atomic conditional update prevents concurrent duplicate decisions.
    update_stmt = (
        update(ApprovalRequest)
        .where(
            ApprovalRequest.id == valid_id,
            ApprovalRequest.status == "pending",
            ApprovalRequest.expires_at > current_time,
        )
        .values(
            status=cleaned_decision,
            decision_note=safe_note,
            decided_by=actor[:128] if actor else None,
            decided_at=current_time,
        )
        .execution_options(synchronize_session=False)
    )
    result = db.execute(update_stmt)
    if (result.rowcount or 0) == 1:
        db.commit()
        db.expire_all()
        record = db.get(ApprovalRequest, valid_id)
        if record is None:  # pragma: no cover - defensive
            raise ApprovalNotFoundError(f"Approval request '{valid_id}' was not found.")
        return record

    db.rollback()
    existing = db.get(ApprovalRequest, valid_id)
    if existing is None:
        raise ApprovalNotFoundError(f"Approval request '{valid_id}' was not found.")

    if existing.status == "pending" and _as_utc(existing.expires_at) <= current_time:
        db.execute(
            update(ApprovalRequest)
            .where(
                ApprovalRequest.id == valid_id,
                ApprovalRequest.status == "pending",
            )
            .values(status="expired")
            .execution_options(synchronize_session=False)
        )
        db.commit()
        db.expire_all()
        raise ApprovalConflictError(
            f"Approval request '{valid_id}' has expired and cannot receive a decision."
        )

    raise ApprovalConflictError(
        f"Approval request '{valid_id}' cannot be decided because its status is '{existing.status}'."
    )
