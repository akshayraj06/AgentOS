"""Pydantic schemas for Human-in-the-Loop (HITL) approval requests and decisions."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ApprovalStatus = Literal["pending", "approved", "rejected", "expired", "cancelled"]
ApprovalDecision = Literal["approved", "rejected"]

_DISALLOWED_PAYLOAD_KEYS = {
    "code",
    "python_code",
    "script",
    "shell",
    "command",
    "exec",
    "eval",
}


def _validate_safe_payload(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("action_payload must be a JSON object.")
    for key in value:
        if str(key).strip().lower() in _DISALLOWED_PAYLOAD_KEYS:
            raise ValueError(
                f"Disallowed executable payload field '{key}' is not permitted."
            )
    return value


class ApprovalRequestCreate(BaseModel):
    """Input schema for proposing a new action requiring human approval."""

    task_id: str = Field(..., min_length=1, max_length=36)
    approval_step: str = Field("default", min_length=1, max_length=64)
    conversation_id: str | None = Field(None, max_length=36)
    action_type: str = Field(..., min_length=1, max_length=64)
    action_summary: str = Field(..., min_length=1, max_length=255)
    action_payload: dict[str, Any] = Field(default_factory=dict)
    requested_by_agent: str = Field(..., min_length=1, max_length=64)
    expires_in_hours: float | None = Field(None, gt=0)

    @field_validator("approval_step", "action_type", "action_summary", "requested_by_agent")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
        return cleaned

    @field_validator("action_payload")
    @classmethod
    def validate_payload(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_safe_payload(value)


class ApprovalDecisionRequest(BaseModel):
    """Input schema for submitting a human approval or rejection decision."""

    decision: ApprovalDecision = Field(
        ...,
        description="Must be strictly 'approved' or 'rejected'.",
    )
    decision_note: str | None = Field(None, max_length=2000)
    # Note: `decided_by` is metadata only and MUST NOT be trusted as authentication.
    # Future API routes must derive the authenticated actor via an auth dependency.
    decided_by: str | None = Field(None, max_length=128)


class ApprovalRequestResponse(BaseModel):
    """Summary representation of an approval request."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    task_id: str
    approval_step: str
    conversation_id: str | None
    action_type: str
    action_summary: str
    requested_by_agent: str
    status: ApprovalStatus
    expires_at: datetime
    created_at: datetime
    decided_at: datetime | None


class ApprovalRequestDetail(ApprovalRequestResponse):
    """Detailed representation of an approval request including sanitized payload."""

    action_payload: dict[str, Any] = Field(default_factory=dict)
    decision_note: str | None = None
    decided_by: str | None = None


class ApprovalDecisionResponse(ApprovalRequestDetail):
    """Response returned after recording an approval decision."""

    workflow_status: str | None = Field(
        None,
        description="Resumed workflow status, or 'resume_unavailable' when no checkpointer is configured.",
    )
    resume_error: str | None = Field(
        None,
        description="Safe message if the decision was persisted but workflow resume could not run.",
    )


class ApprovalListResponse(BaseModel):
    """Paginated list of approval requests."""

    items: list[ApprovalRequestResponse]
    total: int
    skip: int
    limit: int
