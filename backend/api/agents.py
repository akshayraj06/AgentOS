"""FastAPI router for AgentOS agent endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from backend.agents.research_agent import run_research_agent
from backend.api.auth import get_current_user
from backend.models.agent_models import ResearchRequest, ResearchResponse, ResearchSource
from backend.models.database_models import User
from backend.services.llm_service import is_configuration_error_message

router = APIRouter(prefix="/api/agents", tags=["Agents"])


def get_llm_model() -> Any | None:
    """Dependency hook for injecting a chat model (overridden in tests)."""
    return None


@router.post(
    "/research",
    response_model=ResearchResponse,
    summary="Run the Research Agent",
)
def run_research(
    payload: ResearchRequest,
    _current_user: User = Depends(get_current_user),
    model: Any | None = Depends(get_llm_model),
) -> ResearchResponse:
    """Execute the LangGraph Research Agent for the provided query."""
    final_state = run_research_agent(query=payload.query, model=model)

    if final_state["status"] != "completed":
        error_message = final_state.get("error") or "Research Agent execution failed."
        if is_configuration_error_message(error_message):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=error_message,
            )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=error_message,
        )

    sources = [
        ResearchSource(**item)
        for item in final_state.get("sources", [])
        if isinstance(item, dict)
    ]

    return ResearchResponse(
        query=final_state["user_query"],
        result=final_state["research_result"],
        status=final_state["status"],
        sources=sources,
    )
