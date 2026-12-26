"""FastAPI router for the AgentOS Supervisor multi-agent orchestration endpoint."""

from typing import Any
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse

from backend.agents.supervisor_agent import run_supervisor_workflow
from backend.api.approvals import (
    SQLAlchemyApprovalServiceAdapter,
    get_workflow_checkpointer,
)
from backend.api.auth import get_current_user
from backend.database.session import get_db
from backend.models.database_models import AgentTask, User
from backend.models.agent_models import (
    ResearchSource,
    ReviewerResult,
    SupervisorRequest,
    SupervisorResponse,
)
from backend.services.conversation_service import (
    ConversationNotFoundError,
    InvalidConversationIdError,
    get_conversation_for_owner,
)
from backend.services.llm_service import (
    is_configuration_error_message,
    is_workflow_deadline_error_message,
)

router = APIRouter(prefix="/api/agents", tags=["Agents"])


def get_supervisor_model() -> Any | None:
    """Dependency hook for injecting a model into the Supervisor workflow in tests."""
    return None


def get_optional_memory_service() -> Any | None:
    """Dependency hook for injecting a MemoryService (overridden in tests)."""
    return None


def _build_failure_response(
    final_state: dict[str, Any],
    error_message: str,
    status_code: int,
) -> JSONResponse:
    """Build a structured failure response preserving partial results and sources."""
    partial_sources = [
        ResearchSource(**item).model_dump()
        for item in final_state.get("sources", [])
        if isinstance(item, dict)
    ]
    return JSONResponse(
        status_code=status_code,
        content={
            "detail": error_message,
            "status": "failed",
            "error": error_message,
            "last_completed_step": final_state.get("last_completed_step"),
            "elapsed_s": final_state.get("elapsed_s"),
            "research_result": final_state.get("research_result", ""),
            "analysis_result": final_state.get("analysis_result") or {},
            "writer_result": final_state.get("writer_result") or {},
            "final_output": final_state.get("final_output", ""),
            "sources": partial_sources,
            "reviewer_approved": False,
        },
    )


@router.post(
    "/supervisor",
    response_model=SupervisorResponse,
    summary="Run the Supervisor multi-agent workflow",
)
def run_supervisor(
    payload: SupervisorRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    model: Any | None = Depends(get_supervisor_model),
    memory_service: Any | None = Depends(get_optional_memory_service),
    checkpointer: Any | None = Depends(get_workflow_checkpointer),
) -> SupervisorResponse:
    """Orchestrate Research, Analysis, Writer, and Reviewer agents for a request."""
    task_id: str | None = None
    approval_service: Any | None = None
    db_gen = None
    db_session = None

    conv_id = (payload.conversation_id or "").strip() or None
    if conv_id is not None:
        db_provider = request.app.dependency_overrides.get(get_db, get_db)
        db_gen = db_provider()
        db_session = next(db_gen)
        try:
            get_conversation_for_owner(db_session, conv_id, str(current_user.id))
        except InvalidConversationIdError as exc:
            db_gen.close()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        except ConversationNotFoundError as exc:
            db_gen.close()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except Exception:
            db_gen.close()
            raise

    if payload.require_approval:
        if checkpointer is None:
            if db_gen is not None:
                db_gen.close()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Durable workflow checkpointing is not configured yet "
                    "(required for Human-in-the-Loop approval pause and resume)."
                ),
            )
        if db_session is None:
            db_provider = request.app.dependency_overrides.get(get_db, get_db)
            db_gen = db_provider()
            db_session = next(db_gen)
        task_id = str(uuid.uuid4())
        # Ensure the parent agent_tasks row exists before approval_requests FK insert.
        db_session.add(
            AgentTask(
                id=task_id,
                owner_id=str(current_user.id),
                conversation_id=conv_id,
                user_query=payload.query,
                status="awaiting_approval",
            )
        )
        db_session.commit()
        approval_service = SQLAlchemyApprovalServiceAdapter(db_session)

    try:
        active_memory = memory_service
        if active_memory is None and conv_id:
            try:
                from backend.memory.memory_service import get_memory_service

                active_memory = get_memory_service()
            except Exception:
                active_memory = None

        final_state = run_supervisor_workflow(
            query=payload.query,
            model=model,
            memory_service=active_memory,
            conversation_id=conv_id,
            owner_id=str(current_user.id),
            task_id=task_id,
            require_approval=payload.require_approval,
            checkpointer=checkpointer,
            approval_service=approval_service,
        )
    finally:
        if db_gen is not None:
            db_gen.close()

    if final_state["status"] == "awaiting_approval":
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=SupervisorResponse(
                query=final_state["user_query"],
                final_output="",
                status="awaiting_approval",
                plan=final_state.get("plan", []),
                specialist_results={
                    "research": final_state.get("research_result", ""),
                    "analysis": final_state.get("analysis_result") or {},
                    "writer": final_state.get("writer_result") or {},
                },
                review=None,
                sources=[
                    ResearchSource(**item)
                    for item in final_state.get("sources", [])
                    if isinstance(item, dict)
                ],
                retrieved_memories=final_state.get("retrieved_memories", []),
                memory_saved=False,
                memory_warning=final_state.get("memory_warning"),
                error=None,
                task_id=final_state.get("task_id"),
                approval_id=final_state.get("approval_id"),
                approval_status=final_state.get("approval_status", "pending"),
            ).model_dump(),
        )

    if final_state["status"] == "failed":
        error_message = final_state.get("error") or "Supervisor workflow failed."
        if is_configuration_error_message(error_message):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=error_message,
            )
        if is_workflow_deadline_error_message(error_message):
            return _build_failure_response(
                final_state,
                error_message,
                status.HTTP_504_GATEWAY_TIMEOUT,
            )
        return _build_failure_response(
            final_state,
            error_message,
            status.HTTP_502_BAD_GATEWAY,
        )

    review_raw = final_state.get("review_result") or None
    review = ReviewerResult(**review_raw) if isinstance(review_raw, dict) and review_raw else None

    sources = [
        ResearchSource(**item)
        for item in final_state.get("sources", [])
        if isinstance(item, dict)
    ]

    specialist_results = {
        "research": final_state.get("research_result", ""),
        "analysis": final_state.get("analysis_result") or {},
        "writer": final_state.get("writer_result") or {},
    }

    return SupervisorResponse(
        query=final_state["user_query"],
        final_output=final_state.get("final_output", ""),
        status=final_state["status"],
        plan=final_state.get("plan", []),
        specialist_results=specialist_results,
        review=review,
        sources=sources,
        retrieved_memories=final_state.get("retrieved_memories", []),
        memory_saved=bool(final_state.get("memory_saved", False)),
        memory_warning=final_state.get("memory_warning"),
        error=final_state.get("error"),
    )
