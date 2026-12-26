"""Celery background task wrapper for the AgentOS Supervisor workflow.

Key guarantees:
- Accepts only JSON-serializable primitive arguments (`task_id`, `require_approval`).
- Reuses `run_supervisor_workflow()` with zero duplicated business logic.
- Atomically claims tasks with `claim_queued_task()` before any LLM execution so
  duplicate deliveries or replays of paused/terminal tasks are safe no-ops.
- Owns its own SQLAlchemy session and (for HITL) a dedicated worker-owned
  `PostgresCheckpointerManager`, always closing both in `finally`.
- Never performs blind automatic Celery retries.
- Never exposes credentials, API keys, database URLs, or raw secrets in logs.
"""

from __future__ import annotations

import logging
from typing import Any

from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy.exc import InterfaceError, OperationalError

from backend.agents.supervisor_agent import (
    resume_supervisor_workflow,
    run_supervisor_workflow,
)
from backend.api.approvals import SQLAlchemyApprovalServiceAdapter
from backend.database.checkpointer import PostgresCheckpointerManager
from backend.database.session import get_session_factory
from backend.services.approval_service import (
    ApprovalNotFoundError,
    get_approval_request,
)
from backend.services.celery_app import celery_app
from backend.services.task_service import (
    InvalidTaskIdError,
    TaskNotFoundError,
    claim_awaiting_task,
    claim_queued_task,
    mark_awaiting_approval,
    mark_completed,
    mark_failed,
    mark_rejected,
)

logger = logging.getLogger(__name__)

MAX_TRANSIENT_INFRA_RETRIES = 2
RETRY_BASE_DELAY_S = 0.5
RETRY_MAX_DELAY_S = 4.0


def is_transient_infra_error(exc: BaseException) -> bool:
    """Return True only for clearly transient DB/network infrastructure errors.

    Never returns True for validation, missing-task, conflict, timeout-limit,
    or arbitrary workflow/LLM exceptions.
    """
    return isinstance(exc, (OperationalError, InterfaceError, ConnectionError, TimeoutError))


def compute_retry_backoff_s(
    attempt: int,
    *,
    base_delay_s: float = RETRY_BASE_DELAY_S,
    max_delay_s: float = RETRY_MAX_DELAY_S,
) -> float:
    """Compute bounded exponential backoff delay in seconds (0-indexed attempt)."""
    safe_attempt = max(0, int(attempt))
    safe_base = max(0.0, float(base_delay_s))
    safe_max = max(safe_base, float(max_delay_s))
    return min(safe_max, safe_base * (2**safe_attempt))


def _safe_mark_failed(
    db: Any,
    task_id: str,
    *,
    error_message: str,
    log_prefix: str,
) -> None:
    """Rollback any broken transaction and persist failure safely without raising."""
    try:
        rollback_fn = getattr(db, "rollback", None)
        if callable(rollback_fn):
            rollback_fn()
    except Exception:
        pass
    try:
        mark_failed(db, task_id, error_message=error_message)
    except Exception as exc:
        logger.warning(
            "celery_task=%s task_id=%s status=mark_failed_error error_type=%s",
            log_prefix,
            task_id,
            type(exc).__name__,
        )


def _default_checkpointer_manager_factory() -> PostgresCheckpointerManager:
    """Create a dedicated worker-owned PostgreSQL checkpointer manager."""
    return PostgresCheckpointerManager(min_size=1, max_size=2)


def execute_supervisor_background_task(
    task_id: str,
    require_approval: bool = False,
    *,
    celery_task_id: str | None = None,
    session_factory: Any | None = None,
    checkpointer_manager_factory: Any | None = None,
    workflow_runner: Any | None = None,
    model: Any | None = None,
    memory_service: Any | None = None,
) -> dict[str, Any]:
    """Execute a queued Supervisor AgentTask with full lifecycle and cleanup."""
    active_session_factory = session_factory or get_session_factory()
    active_runner = workflow_runner or run_supervisor_workflow
    db = active_session_factory()
    checkpointer_manager: Any | None = None
    claimed_task_id: str | None = None

    try:
        try:
            claim = claim_queued_task(
                db,
                task_id,
                celery_task_id=celery_task_id,
            )
        except (InvalidTaskIdError, TaskNotFoundError) as exc:
            logger.warning(
                "celery_task=run_supervisor status=skipped reason=%s",
                type(exc).__name__,
            )
            return {
                "task_id": task_id,
                "status": "not_found",
                "executed": False,
            }

        if not claim.transitioned or claim.task is None:
            logger.info(
                "celery_task=run_supervisor task_id=%s status=skipped current_status=%s",
                task_id,
                claim.status,
            )
            return {
                "task_id": task_id,
                "status": claim.status,
                "executed": False,
                "reason": "not_queued",
            }

        task = claim.task
        claimed_task_id = task.id
        user_query = task.user_query
        conversation_id = task.conversation_id

        checkpointer: Any | None = None
        approval_service: Any | None = None
        if require_approval:
            manager_factory = (
                checkpointer_manager_factory or _default_checkpointer_manager_factory
            )
            checkpointer_manager = manager_factory()
            checkpointer = checkpointer_manager.open()
            approval_service = SQLAlchemyApprovalServiceAdapter(db)

        active_memory = memory_service
        if active_memory is None and conversation_id:
            try:
                from backend.memory.memory_service import get_memory_service

                active_memory = get_memory_service()
            except Exception:
                active_memory = None

        logger.info(
            "celery_task=run_supervisor task_id=%s status=running require_approval=%s",
            claimed_task_id,
            bool(require_approval),
        )
        final_state = active_runner(
            query=user_query,
            model=model,
            memory_service=active_memory,
            conversation_id=conversation_id,
            owner_id=str(task.owner_id) if task.owner_id is not None else None,
            task_id=claimed_task_id,
            require_approval=bool(require_approval),
            checkpointer=checkpointer,
            approval_service=approval_service,
        )

        wf_status = str(final_state.get("status") or "failed")
        if wf_status == "awaiting_approval":
            mark_awaiting_approval(db, claimed_task_id)
            logger.info(
                "celery_task=run_supervisor task_id=%s status=awaiting_approval",
                claimed_task_id,
            )
            return {
                "task_id": claimed_task_id,
                "status": "awaiting_approval",
                "executed": True,
                "approval_id": final_state.get("approval_id"),
            }

        if wf_status in {"completed", "completed_with_revision_notes"}:
            mark_completed(
                db,
                claimed_task_id,
                final_output=final_state.get("final_output", ""),
            )
            logger.info(
                "celery_task=run_supervisor task_id=%s status=completed",
                claimed_task_id,
            )
            return {
                "task_id": claimed_task_id,
                "status": "completed",
                "executed": True,
            }

        if wf_status == "rejected":
            mark_rejected(
                db,
                claimed_task_id,
                error_message=final_state.get("error") or "Human approval was rejected.",
            )
            logger.info(
                "celery_task=run_supervisor task_id=%s status=rejected",
                claimed_task_id,
            )
            return {
                "task_id": claimed_task_id,
                "status": "rejected",
                "executed": True,
            }

        err_msg = str(final_state.get("error") or "Supervisor workflow failed.")
        mark_failed(db, claimed_task_id, error_message=err_msg)
        logger.warning(
            "celery_task=run_supervisor task_id=%s status=failed",
            claimed_task_id,
        )
        return {
            "task_id": claimed_task_id,
            "status": "failed",
            "executed": True,
        }

    except SoftTimeLimitExceeded:
        if claimed_task_id is not None:
            _safe_mark_failed(
                db,
                claimed_task_id,
                error_message="Background task exceeded time limit.",
                log_prefix="run_supervisor",
            )
        logger.warning(
            "celery_task=run_supervisor task_id=%s status=failed reason=SoftTimeLimitExceeded",
            claimed_task_id or task_id,
        )
        return {
            "task_id": claimed_task_id or task_id,
            "status": "failed",
            "executed": True,
            "error": "Background task exceeded time limit.",
        }

    except Exception as exc:
        if claimed_task_id is not None:
            _safe_mark_failed(
                db,
                claimed_task_id,
                error_message=f"Background task failed ({type(exc).__name__}).",
                log_prefix="run_supervisor",
            )
        logger.warning(
            "celery_task=run_supervisor task_id=%s status=failed error_type=%s",
            claimed_task_id or task_id,
            type(exc).__name__,
        )
        return {
            "task_id": claimed_task_id or task_id,
            "status": "failed",
            "executed": True,
            "error": f"Background task failed ({type(exc).__name__}).",
        }

    finally:
        if checkpointer_manager is not None:
            try:
                checkpointer_manager.close()
            except Exception as exc:
                logger.warning(
                    "celery_task=run_supervisor status=checkpointer_close_error error_type=%s",
                    type(exc).__name__,
                )
        try:
            db.close()
        except Exception:
            pass


@celery_app.task(
    bind=True,
    name="agentos.tasks.run_supervisor_task",
    ignore_result=True,
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(),
)
def run_supervisor_task(
    self: Any,
    task_id: str,
    require_approval: bool = False,
) -> dict[str, Any]:
    """Celery entrypoint for executing a queued Supervisor AgentTask."""
    celery_id = getattr(getattr(self, "request", None), "id", None)
    return execute_supervisor_background_task(
        task_id=task_id,
        require_approval=bool(require_approval),
        celery_task_id=str(celery_id) if celery_id else None,
    )


def execute_supervisor_resume_task(
    task_id: str,
    approval_id: str,
    decision: str,
    *,
    celery_task_id: str | None = None,
    session_factory: Any | None = None,
    checkpointer_manager_factory: Any | None = None,
    workflow_resumer: Any | None = None,
    model: Any | None = None,
    memory_service: Any | None = None,
) -> dict[str, Any]:
    """Resume a paused `awaiting_approval` Supervisor AgentTask from its checkpoint."""
    cleaned_decision = (decision or "").strip().lower()
    if cleaned_decision != "approved":
        logger.warning(
            "celery_task=resume_supervisor task_id=%s status=skipped reason=non_approved_decision",
            task_id,
        )
        return {
            "task_id": task_id,
            "status": "skipped",
            "executed": False,
            "reason": "non_approved_decision",
        }

    active_session_factory = session_factory or get_session_factory()
    active_resumer = workflow_resumer or resume_supervisor_workflow
    db = active_session_factory()
    checkpointer_manager: Any | None = None
    claimed_task_id: str | None = None

    try:
        try:
            claim = claim_awaiting_task(
                db,
                task_id,
                celery_task_id=celery_task_id,
            )
        except (InvalidTaskIdError, TaskNotFoundError) as exc:
            logger.warning(
                "celery_task=resume_supervisor status=skipped reason=%s",
                type(exc).__name__,
            )
            return {
                "task_id": task_id,
                "status": "not_found",
                "executed": False,
            }

        if not claim.transitioned or claim.task is None:
            logger.info(
                "celery_task=resume_supervisor task_id=%s status=skipped current_status=%s",
                task_id,
                claim.status,
            )
            return {
                "task_id": task_id,
                "status": claim.status,
                "executed": False,
                "reason": "not_awaiting_approval",
            }

        task = claim.task
        claimed_task_id = task.id
        conversation_id = task.conversation_id

        try:
            approval_record = get_approval_request(db, approval_id)
        except (ApprovalNotFoundError, Exception) as exc:
            mark_failed(
                db,
                claimed_task_id,
                error_message="Approval record could not be validated for resume.",
            )
            logger.warning(
                "celery_task=resume_supervisor task_id=%s status=failed error_type=%s",
                claimed_task_id,
                type(exc).__name__,
            )
            return {
                "task_id": claimed_task_id,
                "status": "failed",
                "executed": False,
                "error": "Approval record could not be validated for resume.",
            }

        if str(approval_record.task_id) != claimed_task_id or approval_record.status != "approved":
            mark_failed(
                db,
                claimed_task_id,
                error_message="Persisted approval record does not permit resuming this task.",
            )
            logger.warning(
                "celery_task=resume_supervisor task_id=%s status=failed reason=approval_mismatch",
                claimed_task_id,
            )
            return {
                "task_id": claimed_task_id,
                "status": "failed",
                "executed": False,
                "error": "Persisted approval record does not permit resuming this task.",
            }

        # Verify authoritative ownership consistency directly from PostgreSQL.
        task_owner_id = str(task.owner_id) if task.owner_id is not None else None
        approval_owner_id = (
            str(approval_record.owner_id)
            if approval_record.owner_id is not None
            else None
        )
        if approval_owner_id != task_owner_id:
            mark_failed(
                db,
                claimed_task_id,
                error_message="Persisted approval ownership does not match the task owner.",
            )
            logger.warning(
                "celery_task=resume_supervisor task_id=%s status=failed reason=approval_owner_mismatch",
                claimed_task_id,
            )
            return {
                "task_id": claimed_task_id,
                "status": "failed",
                "executed": False,
                "error": "Persisted approval ownership does not match the task owner.",
            }

        manager_factory = (
            checkpointer_manager_factory or _default_checkpointer_manager_factory
        )
        checkpointer_manager = manager_factory()
        checkpointer = checkpointer_manager.open()
        approval_service = SQLAlchemyApprovalServiceAdapter(db)

        active_memory = memory_service
        if active_memory is None and conversation_id:
            try:
                from backend.memory.memory_service import get_memory_service

                active_memory = get_memory_service()
            except Exception:
                active_memory = None

        logger.info(
            "celery_task=resume_supervisor task_id=%s approval_id=%s status=running",
            claimed_task_id,
            approval_record.id,
        )
        final_state = active_resumer(
            task_id=claimed_task_id,
            resume_payload={"approval_id": str(approval_record.id), "decision": "approved"},
            checkpointer=checkpointer,
            approval_service=approval_service,
            model=model,
            memory_service=active_memory,
        )

        wf_status = str(final_state.get("status") or "failed")
        if wf_status == "awaiting_approval":
            mark_awaiting_approval(db, claimed_task_id)
            return {
                "task_id": claimed_task_id,
                "status": "awaiting_approval",
                "executed": True,
                "approval_id": final_state.get("approval_id"),
            }

        if wf_status in {"completed", "completed_with_revision_notes"}:
            mark_completed(
                db,
                claimed_task_id,
                final_output=final_state.get("final_output", ""),
            )
            logger.info(
                "celery_task=resume_supervisor task_id=%s status=completed",
                claimed_task_id,
            )
            return {
                "task_id": claimed_task_id,
                "status": "completed",
                "executed": True,
            }

        if wf_status == "rejected":
            mark_rejected(
                db,
                claimed_task_id,
                error_message=final_state.get("error") or "Human approval was rejected.",
            )
            return {
                "task_id": claimed_task_id,
                "status": "rejected",
                "executed": True,
            }

        err_msg = str(final_state.get("error") or "Resumed Supervisor workflow failed.")
        mark_failed(db, claimed_task_id, error_message=err_msg)
        logger.warning(
            "celery_task=resume_supervisor task_id=%s status=failed",
            claimed_task_id,
        )
        return {
            "task_id": claimed_task_id,
            "status": "failed",
            "executed": True,
        }

    except SoftTimeLimitExceeded:
        if claimed_task_id is not None:
            _safe_mark_failed(
                db,
                claimed_task_id,
                error_message="Resumed background task exceeded time limit.",
                log_prefix="resume_supervisor",
            )
        logger.warning(
            "celery_task=resume_supervisor task_id=%s status=failed reason=SoftTimeLimitExceeded",
            claimed_task_id or task_id,
        )
        return {
            "task_id": claimed_task_id or task_id,
            "status": "failed",
            "executed": True,
            "error": "Resumed background task exceeded time limit.",
        }

    except Exception as exc:
        if claimed_task_id is not None:
            _safe_mark_failed(
                db,
                claimed_task_id,
                error_message=f"Resumed background task failed ({type(exc).__name__}).",
                log_prefix="resume_supervisor",
            )
        logger.warning(
            "celery_task=resume_supervisor task_id=%s status=failed error_type=%s",
            claimed_task_id or task_id,
            type(exc).__name__,
        )
        return {
            "task_id": claimed_task_id or task_id,
            "status": "failed",
            "executed": True,
            "error": f"Resumed background task failed ({type(exc).__name__}).",
        }

    finally:
        if checkpointer_manager is not None:
            try:
                checkpointer_manager.close()
            except Exception as exc:
                logger.warning(
                    "celery_task=resume_supervisor status=checkpointer_close_error error_type=%s",
                    type(exc).__name__,
                )
        try:
            db.close()
        except Exception:
            pass


@celery_app.task(
    bind=True,
    name="agentos.tasks.resume_supervisor_task",
    ignore_result=True,
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(),
)
def resume_supervisor_task(
    self: Any,
    task_id: str,
    approval_id: str,
    decision: str,
) -> dict[str, Any]:
    """Celery entrypoint for resuming a paused HITL Supervisor AgentTask."""
    celery_id = getattr(getattr(self, "request", None), "id", None)
    return execute_supervisor_resume_task(
        task_id=task_id,
        approval_id=approval_id,
        decision=decision,
        celery_task_id=str(celery_id) if celery_id else None,
    )
