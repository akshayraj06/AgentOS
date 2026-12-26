"""FastAPI router for Human-in-the-Loop (HITL) approval requests and decisions."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.agents.supervisor_agent import resume_supervisor_workflow
from backend.api.auth import get_current_user
from backend.database.checkpointer import get_active_checkpointer
from backend.database.config import DatabaseConfigurationError
from backend.database.session import get_db
from backend.models.approval_models import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalListResponse,
    ApprovalRequestDetail,
    ApprovalRequestResponse,
)
from backend.models.database_models import ApprovalRequest, User
from backend.services.auth_service import APPROVER_ROLES
from backend.services.approval_service import (
    ApprovalConflictError,
    ApprovalNotFoundError,
    InvalidApprovalDecisionError,
    InvalidApprovalIdError,
    create_approval_request,
    get_approval_for_owner,
    get_approval_request,
    list_approval_requests,
    sanitize_payload,
    sanitize_text,
    submit_approval_decision,
)

router = APIRouter(prefix="/api/approvals", tags=["Approvals"])


def get_workflow_checkpointer() -> Any | None:
    """Dependency hook returning the configured durable LangGraph checkpointer.

    Returns the active PostgreSQL checkpointer initialized during FastAPI
    lifespan when available, or `None` when disabled/unconfigured. Tests may
    override this dependency with `InMemorySaver`.
    """
    return get_active_checkpointer()


def get_authorized_approver(
    current_user: User = Depends(get_current_user),
) -> str:
    """Fail-closed approval authorization dependency.

    Requires an authenticated, active user (401 otherwise) holding the
    'approver' or 'admin' role (403 otherwise). Returns the verified user ID
    for audit attribution; client-provided `decided_by` is never trusted.
    """
    if (current_user.role or "").strip().lower() not in APPROVER_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Approver or admin role is required for this action.",
        )
    return str(current_user.id)


def get_optional_approval_memory_service() -> Any | None:
    """Dependency hook for injecting a MemoryService during resume (optional)."""
    return None


class SQLAlchemyApprovalServiceAdapter:
    """Thin adapter bridging Phase 8.1 approval functions to the Supervisor node."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create_approval_request(self, **kwargs: Any):
        try:
            return create_approval_request(self._db, **kwargs)
        except ApprovalConflictError:
            # During LangGraph interrupt replay on resume, the persisted
            # approval record has already been transitioned to approved/rejected
            # before resume_supervisor_workflow() runs. Return that matching
            # decided record so approval_node proceeds to interrupt() and
            # performs its strict persisted-decision verification.
            task_id = kwargs.get("task_id")
            approval_step = kwargs.get("approval_step")
            action_type = kwargs.get("action_type")
            if task_id and approval_step:
                existing = self._db.execute(
                    select(ApprovalRequest).where(
                        ApprovalRequest.task_id == task_id,
                        ApprovalRequest.approval_step == approval_step,
                    )
                ).scalar_one_or_none()
                if (
                    existing is not None
                    and existing.status in {"approved", "rejected"}
                    and (action_type is None or existing.action_type == action_type)
                ):
                    return existing
            raise

    def get_approval_request(self, approval_id: str):
        try:
            return get_approval_request(self._db, approval_id)
        except ApprovalNotFoundError:
            return None


def _handle_approval_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (InvalidApprovalIdError, InvalidApprovalDecisionError)):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )
    if isinstance(exc, ApprovalNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, ApprovalConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, DatabaseConfigurationError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    if isinstance(exc, SQLAlchemyError):
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while processing the approval request.",
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An unexpected approval service error occurred.",
    )


def _to_detail_dict(record: Any) -> dict[str, Any]:
    return {
        "id": record.id,
        "task_id": record.task_id,
        "approval_step": record.approval_step,
        "conversation_id": record.conversation_id,
        "action_type": record.action_type,
        "action_summary": sanitize_text(record.action_summary) or "",
        "action_payload": sanitize_payload(record.action_payload or {}),
        "requested_by_agent": record.requested_by_agent,
        "status": record.status,
        "decision_note": sanitize_text(record.decision_note),
        "decided_by": record.decided_by,
        "expires_at": record.expires_at,
        "created_at": record.created_at,
        "decided_at": record.decided_at,
    }


@router.get(
    "",
    response_model=ApprovalListResponse,
    summary="List HITL approval requests",
)
def list_approvals_endpoint(
    approval_status: str | None = Query(
        None,
        alias="status",
        description="Optional filter by status (pending, approved, rejected, expired, cancelled).",
    ),
    task_id: str | None = Query(None, description="Optional filter by workflow task UUID."),
    conversation_id: str | None = Query(
        None, description="Optional filter by conversation UUID."
    ),
    skip: int = Query(0, ge=0, description="Number of records to skip."),
    limit: int = Query(20, ge=1, le=100, description="Maximum records to return."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ApprovalListResponse:
    """List paginated approval requests owned by the authenticated user."""
    try:
        items, total = list_approval_requests(
            db,
            owner_id=str(current_user.id),
            require_owner=True,
            status=approval_status,
            task_id=task_id,
            conversation_id=conversation_id,
            skip=skip,
            limit=limit,
        )
        return ApprovalListResponse(
            items=[ApprovalRequestResponse.model_validate(item) for item in items],
            total=total,
            skip=skip,
            limit=limit,
        )
    except Exception as exc:
        raise _handle_approval_error(exc) from exc


@router.get(
    "/{approval_id}",
    response_model=ApprovalRequestDetail,
    summary="Get HITL approval request details",
)
def get_approval_endpoint(
    approval_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ApprovalRequestDetail:
    """Retrieve a single approval request owned by the authenticated user."""
    try:
        record = get_approval_for_owner(db, approval_id, str(current_user.id))
        return ApprovalRequestDetail(**_to_detail_dict(record))
    except Exception as exc:
        raise _handle_approval_error(exc) from exc


@router.post(
    "/{approval_id}/decision",
    response_model=ApprovalDecisionResponse,
    summary="Submit a human approval or rejection decision",
)
def submit_decision_endpoint(
    approval_id: str,
    payload: ApprovalDecisionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    authorized_actor: str | None = Depends(get_authorized_approver),
    checkpointer: Any | None = Depends(get_workflow_checkpointer),
    memory_service: Any | None = Depends(get_optional_approval_memory_service),
) -> ApprovalDecisionResponse:
    """Persist a human approval decision and resume the paused workflow when available.

    Requires an authenticated user (401) holding approver/admin role (403) who
    owns the associated task (404 otherwise, including NULL-owner legacy rows).
    `decided_by` is never trusted as proof of identity.
    """
    try:
        get_approval_for_owner(db, approval_id, str(current_user.id))
        record = submit_approval_decision(
            db,
            approval_id,
            payload.decision,
            decision_note=payload.decision_note,
            decided_by=payload.decided_by,
            authorized_actor=authorized_actor,
        )
    except Exception as exc:
        raise _handle_approval_error(exc) from exc

    workflow_status: str | None = None
    resume_error: str | None = None

    if checkpointer is None:
        workflow_status = "resume_unavailable"
        resume_error = (
            "Durable workflow checkpointing is not configured; decision was persisted "
            "but workflow resume requires a durable checkpointer (Phase 8.4)."
        )
    else:
        resumed = resume_supervisor_workflow(
            task_id=record.task_id,
            resume_payload={"approval_id": record.id, "decision": record.status},
            checkpointer=checkpointer,
            approval_service=SQLAlchemyApprovalServiceAdapter(db),
            memory_service=memory_service,
        )
        workflow_status = str(resumed.get("status") or "failed")
        if workflow_status == "failed":
            resume_error = str(
                resumed.get("error") or "Workflow resume failed after decision."
            )

    return ApprovalDecisionResponse(
        **_to_detail_dict(record),
        workflow_status=workflow_status,
        resume_error=resume_error,
    )
