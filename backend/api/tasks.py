"""FastAPI router for background Supervisor task submission and status lookup.

Important notes:
- PostgreSQL remains the durable source of truth for task state.
- Authentication & ownership: all endpoints enforce server-side session
  authentication (`get_current_user`) and strict owner isolation
  (`get_task_for_owner`, `get_approval_for_owner`, `get_conversation_for_owner`).
  Decision and resume endpoints additionally enforce `get_authorized_approver()`
  (`approver` or `admin` role). Historical NULL-owner records fail closed with
  HTTP 404.
- Crash window: a narrow window exists between committing `status='queued'`
  in PostgreSQL and the Redis broker acknowledging `apply_async()`. Operators
  can inspect stale queued/running rows using `scripts/manage_background_tasks.py`.
"""

from __future__ import annotations

import logging
from typing import Any, Callable
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.api.approvals import get_authorized_approver
from backend.api.auth import get_current_user
from backend.database.config import DatabaseConfigurationError
from backend.database.session import get_db
from backend.models.database_models import AgentTask, User
from backend.models.task_models import (
    TaskDecisionRequest,
    TaskDecisionResponse,
    TaskListResponse,
    TaskStatusResponse,
    TaskSubmitRequest,
    TaskSubmitResponse,
)
from backend.services.approval_service import (
    ApprovalConflictError,
    ApprovalNotFoundError,
    InvalidApprovalDecisionError,
    InvalidApprovalIdError,
    get_approval_for_owner,
    list_approval_requests,
    sanitize_text,
    submit_approval_decision,
)
from backend.services.conversation_service import (
    ConversationNotFoundError,
    get_conversation_for_owner,
)
from backend.services.task_service import (
    InvalidTaskIdError,
    InvalidTaskStatusError,
    TaskNotFoundError,
    create_task,
    get_task_for_owner,
    list_tasks,
    mark_failed,
    mark_queued,
    mark_rejected,
)
from backend.tasks.supervisor_tasks import resume_supervisor_task, run_supervisor_task

logger = logging.getLogger(__name__)

BROKER_UNAVAILABLE_MESSAGE = "Background task broker is unavailable."
RESUME_BROKER_UNAVAILABLE_MESSAGE = (
    "Approval was saved, but background workflow resume could not be queued. "
    "Retry resuming this task when the broker is available."
)

router = APIRouter(prefix="/api/tasks", tags=["Tasks"])


def _default_publish_supervisor_task(
    *,
    task_id: str,
    require_approval: bool,
    celery_task_id: str,
) -> Any:
    """Publish `run_supervisor_task` to Redis via Celery with a preassigned ID."""
    return run_supervisor_task.apply_async(
        args=[task_id, bool(require_approval)],
        task_id=celery_task_id,
    )


def _default_publish_supervisor_resume(
    *,
    task_id: str,
    approval_id: str,
    decision: str,
    celery_task_id: str,
) -> Any:
    """Publish `resume_supervisor_task` to Redis via Celery with a preassigned ID."""
    return resume_supervisor_task.apply_async(
        args=[task_id, approval_id, decision],
        task_id=celery_task_id,
    )


def get_supervisor_task_publisher() -> Callable[..., Any]:
    """Dependency hook returning the task publisher (overridden in offline tests)."""
    return _default_publish_supervisor_task


def get_supervisor_resume_publisher() -> Callable[..., Any]:
    """Dependency hook returning the resume task publisher (overridden in offline tests)."""
    return _default_publish_supervisor_resume


def _validate_conversation_uuid(conversation_id: str) -> str:
    cleaned = conversation_id.strip()
    try:
        return str(uuid.UUID(cleaned))
    except (ValueError, AttributeError) as exc:
        raise InvalidTaskIdError(
            "Invalid conversation ID format. Expected a valid UUID."
        ) from exc


def _to_status_response(task: AgentTask) -> TaskStatusResponse:
    return TaskStatusResponse(
        id=task.id,
        conversation_id=task.conversation_id,
        user_query=task.user_query,
        status=task.status,
        final_output=task.final_output,
        celery_task_id=task.celery_task_id,
        error_message=sanitize_text(task.error_message),
        attempt_count=task.attempt_count,
        started_at=task.started_at,
        completed_at=task.completed_at,
        created_at=task.created_at,
        updated_at=task.updated_at,
    )


def _handle_task_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (InvalidTaskIdError, InvalidTaskStatusError)):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, TaskNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, DatabaseConfigurationError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    if isinstance(exc, SQLAlchemyError):
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while processing the task request.",
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An unexpected task service error occurred.",
    )


@router.post(
    "/supervisor",
    response_model=TaskSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a background Supervisor workflow task",
)
def submit_supervisor_task(
    payload: TaskSubmitRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    publisher: Callable[..., Any] = Depends(get_supervisor_task_publisher),
) -> TaskSubmitResponse:
    """Create, queue, and publish a Supervisor task for background execution.

    Execution order guarantees the queued state is committed in PostgreSQL
    before the Celery message is published, avoiding fast-worker claim races.
    Ownership is strictly derived from the authenticated session user.
    """
    valid_conv_id: str | None = None
    if payload.conversation_id is not None and payload.conversation_id.strip():
        try:
            valid_conv_id = _validate_conversation_uuid(payload.conversation_id)
            get_conversation_for_owner(db, valid_conv_id, str(current_user.id))
        except ConversationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise _handle_task_error(exc) from exc

    celery_task_id = str(uuid.uuid4())
    try:
        task = create_task(
            db,
            user_query=payload.query,
            owner_id=str(current_user.id),
            conversation_id=valid_conv_id,
            status="pending",
        )
        queued = mark_queued(
            db,
            task.id,
            celery_task_id=celery_task_id,
            raise_on_conflict=True,
        )
        assert queued.task is not None
        task = queued.task
    except Exception as exc:
        raise _handle_task_error(exc) from exc

    try:
        publisher(
            task_id=task.id,
            require_approval=bool(payload.require_approval),
            celery_task_id=celery_task_id,
        )
    except Exception as exc:
        logger.warning(
            "task_submit task_id=%s status=broker_error error_type=%s",
            task.id,
            type(exc).__name__,
        )
        try:
            mark_failed(
                db,
                task.id,
                error_message=BROKER_UNAVAILABLE_MESSAGE,
            )
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=BROKER_UNAVAILABLE_MESSAGE,
        ) from None

    return TaskSubmitResponse(
        task_id=task.id,
        celery_task_id=celery_task_id,
        conversation_id=task.conversation_id,
        status=task.status,
        require_approval=bool(payload.require_approval),
        created_at=task.created_at,
    )


@router.get(
    "/{task_id}",
    response_model=TaskStatusResponse,
    summary="Get durable status of a background task",
)
def get_task_status_endpoint(
    task_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> TaskStatusResponse:
    """Return durable task status and sanitized metadata owned by the current user."""
    try:
        task = get_task_for_owner(db, task_id, str(current_user.id))
        return _to_status_response(task)
    except Exception as exc:
        raise _handle_task_error(exc) from exc


@router.get(
    "",
    response_model=TaskListResponse,
    summary="List background tasks",
)
def list_tasks_endpoint(
    task_status: str | None = Query(
        None,
        alias="status",
        description="Optional status filter (pending, queued, running, awaiting_approval, completed, rejected, failed, cancelled).",
    ),
    conversation_id: str | None = Query(
        None,
        description="Optional filter by conversation UUID.",
    ),
    skip: int = Query(0, ge=0, description="Number of records to skip."),
    limit: int = Query(20, ge=1, le=100, description="Maximum records to return."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> TaskListResponse:
    """List durable AgentTask records owned by the authenticated user."""
    try:
        items, total = list_tasks(
            db,
            owner_id=str(current_user.id),
            require_owner=True,
            status=task_status,
            conversation_id=conversation_id,
            skip=skip,
            limit=limit,
        )
        return TaskListResponse(
            items=[_to_status_response(item) for item in items],
            total=total,
            skip=skip,
            limit=limit,
        )
    except Exception as exc:
        raise _handle_task_error(exc) from exc


@router.post(
    "/{task_id}/decision",
    response_model=TaskDecisionResponse,
    summary="Approve or reject a paused background Supervisor task",
)
def submit_task_decision_endpoint(
    task_id: str,
    payload: TaskDecisionRequest,
    response: Response,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    authorized_actor: str | None = Depends(get_authorized_approver),
    resume_publisher: Callable[..., Any] = Depends(get_supervisor_resume_publisher),
) -> TaskDecisionResponse:
    """Atomically decide a paused `awaiting_approval` background task.

    - Requires an authenticated user (401) with approver/admin role (403).
    - Requires the authenticated user to own the task (404 otherwise,
      including NULL-owner legacy records).
    - Rejection transitions the task to `rejected` immediately without resuming.
    - Approval schedules `resume_supervisor_task` on Celery and returns HTTP 202.
      If broker publishing fails, approval and `awaiting_approval` are preserved
      and HTTP 503 is returned.
    """
    try:
        task = get_task_for_owner(db, task_id, str(current_user.id))
    except Exception as exc:
        raise _handle_task_error(exc) from exc

    if task.status != "awaiting_approval":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Task '{task.id}' cannot receive a decision because its status is "
                f"'{task.status}' (expected 'awaiting_approval')."
            ),
        )

    approval_record = None
    try:
        if payload.approval_id and payload.approval_id.strip():
            approval_record = get_approval_for_owner(
                db, payload.approval_id, str(current_user.id)
            )
            if str(approval_record.task_id) != str(task.id):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=(
                        f"Approval request '{approval_record.id}' does not belong to "
                        f"task '{task.id}'."
                    ),
                )
        else:
            pending_items, _ = list_approval_requests(
                db,
                owner_id=str(current_user.id),
                require_owner=True,
                status="pending",
                task_id=task.id,
                skip=0,
                limit=1,
            )
            if not pending_items:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No pending approval request found for task '{task.id}'.",
                )
            approval_record = pending_items[0]

        decided = submit_approval_decision(
            db,
            approval_record.id,
            payload.decision,
            decision_note=payload.decision_note,
            decided_by=payload.decided_by,
            authorized_actor=authorized_actor,
        )
    except HTTPException:
        raise
    except (InvalidApprovalIdError, InvalidApprovalDecisionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ApprovalConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except Exception as exc:
        raise _handle_task_error(exc) from exc

    if decided.status == "rejected":
        note = sanitize_text(payload.decision_note) or "Human approval was rejected."
        rej = mark_rejected(db, task.id, error_message=note, raise_on_conflict=False)
        updated_task = rej.task or task
        response.status_code = status.HTTP_200_OK
        return TaskDecisionResponse(
            task_id=updated_task.id,
            approval_id=decided.id,
            decision="rejected",
            status=updated_task.status,
            celery_task_id=None,
            message="Task approval rejected; workflow will not be resumed.",
            updated_at=updated_task.updated_at,
        )

    resume_celery_id = str(uuid.uuid4())
    try:
        resume_publisher(
            task_id=task.id,
            approval_id=decided.id,
            decision="approved",
            celery_task_id=resume_celery_id,
        )
    except Exception as exc:
        logger.warning(
            "task_resume_submit task_id=%s approval_id=%s status=broker_error error_type=%s",
            task.id,
            decided.id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=RESUME_BROKER_UNAVAILABLE_MESSAGE,
        ) from None

    response.status_code = status.HTTP_202_ACCEPTED
    return TaskDecisionResponse(
        task_id=task.id,
        approval_id=decided.id,
        decision="approved",
        status=task.status,
        celery_task_id=resume_celery_id,
        message="Approval recorded; background workflow resume queued.",
        updated_at=task.updated_at,
    )


@router.post(
    "/{task_id}/resume",
    response_model=TaskDecisionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Idempotently republish resume for an approved paused task",
)
def resume_approved_task_endpoint(
    task_id: str,
    approval_id: str | None = Query(
        None,
        description="Optional approval request UUID belonging to this task.",
    ),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _authorized_actor: str | None = Depends(get_authorized_approver),
    resume_publisher: Callable[..., Any] = Depends(get_supervisor_resume_publisher),
) -> TaskDecisionResponse:
    """Republish `resume_supervisor_task` for an already-approved paused task.

    Safe to retry: verifies authenticated ownership (404 otherwise), does not
    modify the persisted approval decision, leaves `task.status='awaiting_approval'`
    on broker error, and relies on the worker's atomic `claim_awaiting_task()`
    guard to prevent duplicate runs.
    """
    try:
        task = get_task_for_owner(db, task_id, str(current_user.id))
    except Exception as exc:
        raise _handle_task_error(exc) from exc

    if task.status != "awaiting_approval":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Task '{task.id}' cannot be resumed because its status is "
                f"'{task.status}' (expected 'awaiting_approval')."
            ),
        )

    approval_record = None
    try:
        if approval_id and approval_id.strip():
            approval_record = get_approval_for_owner(
                db, approval_id, str(current_user.id)
            )
            if str(approval_record.task_id) != str(task.id):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=(
                        f"Approval request '{approval_record.id}' does not belong to "
                        f"task '{task.id}'."
                    ),
                )
        else:
            records, _ = list_approval_requests(
                db,
                owner_id=str(current_user.id),
                require_owner=True,
                task_id=task.id,
                skip=0,
                limit=20,
            )
            if not records:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No approval request found for task '{task.id}'.",
                )
            approved_match = next(
                (item for item in records if item.status == "approved"),
                None,
            )
            approval_record = approved_match if approved_match is not None else records[0]
    except HTTPException:
        raise
    except (InvalidApprovalIdError, InvalidApprovalDecisionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except Exception as exc:
        raise _handle_task_error(exc) from exc

    if approval_record.status != "approved":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Approval request '{approval_record.id}' has status "
                f"'{approval_record.status}' and cannot resume task '{task.id}' "
                "(expected 'approved')."
            ),
        )

    resume_celery_id = str(uuid.uuid4())
    try:
        resume_publisher(
            task_id=task.id,
            approval_id=approval_record.id,
            decision="approved",
            celery_task_id=resume_celery_id,
        )
    except Exception as exc:
        logger.warning(
            "task_resume_retry task_id=%s approval_id=%s status=broker_error error_type=%s",
            task.id,
            approval_record.id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=RESUME_BROKER_UNAVAILABLE_MESSAGE,
        ) from None

    return TaskDecisionResponse(
        task_id=task.id,
        approval_id=approval_record.id,
        decision="approved",
        status=task.status,
        celery_task_id=resume_celery_id,
        message="Approval verified; background workflow resume queued.",
        updated_at=task.updated_at,
    )
