"""Pydantic v2 request and response schemas for background task APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TaskSubmitRequest(BaseModel):
    """Request payload for submitting a background Supervisor task."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Non-blank user query for the Supervisor workflow.",
    )
    conversation_id: str | None = Field(
        default=None,
        description="Optional existing conversation UUID.",
    )
    require_approval: bool = Field(
        default=False,
        description="When true, pause at HITL approval using durable checkpoints.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank.")
        return cleaned


class TaskSubmitResponse(BaseModel):
    """HTTP 202 response returned after a task is queued for background execution."""

    task_id: str
    celery_task_id: str
    conversation_id: str | None = None
    status: str
    require_approval: bool
    created_at: datetime


class TaskStatusResponse(BaseModel):
    """Safe durable status view of an AgentTask from PostgreSQL."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    conversation_id: str | None = None
    user_query: str
    status: str
    final_output: str | None = None
    celery_task_id: str | None = None
    error_message: str | None = None
    attempt_count: int = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class TaskListResponse(BaseModel):
    """Paginated list of durable AgentTask records."""

    items: list[TaskStatusResponse]
    total: int
    skip: int
    limit: int


class TaskDecisionRequest(BaseModel):
    """Request payload for approving or rejecting a paused background task."""

    decision: Literal["approved", "rejected"] = Field(
        ...,
        description="Must be strictly 'approved' or 'rejected'.",
    )
    approval_id: str | None = Field(
        default=None,
        max_length=36,
        description="Optional approval request UUID (defaults to latest pending for the task).",
    )
    decision_note: str | None = Field(default=None, max_length=2000)
    # Metadata only; authorization must come from `get_authorized_approver`.
    decided_by: str | None = Field(default=None, max_length=128)


class TaskDecisionResponse(BaseModel):
    """Response returned after deciding a paused background task."""

    task_id: str
    approval_id: str
    decision: Literal["approved", "rejected"]
    status: str
    celery_task_id: str | None = None
    message: str
    updated_at: datetime
