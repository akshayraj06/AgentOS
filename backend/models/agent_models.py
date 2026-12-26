"""Pydantic schemas and shared multi-agent workflow state for AgentOS."""

from typing import Any, TypedDict

from pydantic import BaseModel, Field, field_validator


class ResearchSource(BaseModel):
    """A single source returned by a Research Agent tool call."""

    title: str = Field("", description="Title of the retrieved source.")
    url: str = Field("", description="URL of the retrieved source.")
    snippet: str = Field("", description="Short excerpt from the retrieved source.")


class ResearchRequest(BaseModel):
    """Request payload for invoking the Research Agent."""

    query: str = Field(
        ...,
        description="The research question or topic to investigate.",
        examples=["Explain the latest developments in artificial intelligence"],
    )
    conversation_id: str | None = Field(
        None,
        description="Optional conversation UUID for scoped semantic memory.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Ensure the query is not empty or whitespace-only."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")
        return cleaned


class ResearchResponse(BaseModel):
    """Response payload returned by the Research Agent endpoint."""

    query: str = Field(..., description="The normalized research query.")
    result: str = Field(..., description="The generated research summary.")
    status: str = Field(..., description="Execution status (e.g., 'completed').")
    sources: list[ResearchSource] = Field(
        default_factory=list,
        description="Web sources retrieved during research, if any.",
    )


class AnalysisResult(BaseModel):
    """Structured output produced by the Analysis Agent."""

    summary: str = Field("", description="High-level analytical summary.")
    key_findings: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    conclusions: list[str] = Field(default_factory=list)
    status: str = Field("pending", description="Execution status.")
    error: str | None = Field(None, description="Safe error message if failed.")


class WriterResult(BaseModel):
    """Structured output produced by the Writer Agent."""

    draft: str = Field("", description="Structured final draft.")
    status: str = Field("pending", description="Execution status.")
    error: str | None = Field(None, description="Safe error message if failed.")


class ReviewerResult(BaseModel):
    """Structured output produced by the Reviewer Agent."""

    approved: bool = Field(False, description="Whether the draft passed review.")
    feedback: str = Field("", description="Overall review feedback.")
    issues: list[str] = Field(default_factory=list, description="Specific issues found.")
    revised_draft: str | None = Field(
        None, description="Optional revised draft suggested by the reviewer."
    )
    status: str = Field("pending", description="Execution status.")
    error: str | None = Field(None, description="Safe error message if failed.")


class SupervisorRequest(ResearchRequest):
    """Request payload for invoking the Supervisor multi-agent workflow."""

    query: str = Field(
        ...,
        description="The user request to be orchestrated across specialist agents.",
        examples=[
            "Research the impact of AI agents in healthcare and prepare a structured report"
        ],
    )
    require_approval: bool = Field(
        False,
        description="When true, pause for human approval before finalizing output.",
    )


class SupervisorResponse(BaseModel):
    """Response payload returned by the Supervisor orchestration endpoint."""

    query: str = Field(..., description="Original user query.")
    final_output: str = Field("", description="Final approved or best-available output.")
    status: str = Field(..., description="Overall workflow status.")
    plan: list[str] = Field(
        default_factory=list,
        description="Specialist agents selected by the Supervisor.",
    )
    specialist_results: dict[str, Any] = Field(
        default_factory=dict,
        description="Outputs from Research, Analysis, and Writer agents.",
    )
    review: ReviewerResult | None = Field(
        None, description="Structured feedback from the Reviewer Agent."
    )
    sources: list[ResearchSource] = Field(
        default_factory=list,
        description="Sources collected during research, if any.",
    )
    retrieved_memories: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Conversation-scoped memories used as additional context.",
    )
    memory_saved: bool = Field(
        False,
        description="Whether a new curated memory was saved after completion.",
    )
    memory_warning: str | None = Field(
        None,
        description="Safe non-fatal warning if a memory operation was skipped.",
    )
    error: str | None = Field(None, description="Safe error message if failed.")
    task_id: str | None = Field(
        None,
        description="Stable workflow task ID when HITL approval is requested.",
    )
    approval_id: str | None = Field(
        None,
        description="Pending or decided approval request ID when HITL is enabled.",
    )
    approval_status: str | None = Field(
        None,
        description="Current human approval status when HITL is enabled.",
    )


class MultiAgentWorkflowState(TypedDict):
    """Shared state passed across the Supervisor and specialist agents in LangGraph."""

    user_query: str
    conversation_id: str | None
    memory_context: str
    retrieved_memories: list[dict[str, Any]]
    memory_saved: bool
    memory_warning: str | None
    plan: list[str]
    current_step_index: int
    next_agent: str
    research_result: str
    sources: list[dict[str, str]]
    analysis_result: dict[str, Any]
    writer_result: dict[str, Any]
    review_result: dict[str, Any]
    final_output: str
    revision_count: int
    max_revisions: int
    iterations: int
    max_iterations: int
    status: str
    error: str | None
    task_id: str | None
    require_approval: bool
    approval_id: str | None
    approval_status: str | None
