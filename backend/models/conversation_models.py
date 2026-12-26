"""Pydantic schemas for persistent conversation and message API endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ConversationCreate(BaseModel):
    """Request payload for creating a conversation."""

    title: str = Field(
        ...,
        max_length=255,
        description="Short descriptive title for the conversation.",
        examples=["AI Agents in Healthcare"],
    )

    @field_validator("title")
    @classmethod
    def validate_non_empty_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Title must not be empty.")
        return cleaned


class ConversationOut(BaseModel):
    """Serialized conversation record."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated list of conversations."""

    items: list[ConversationOut]
    total: int
    skip: int
    limit: int


class MessageCreate(BaseModel):
    """Request payload for adding a message to a conversation."""

    role: Literal["user", "assistant", "system"] = Field(
        ...,
        description="Author role of the message.",
    )
    content: str = Field(
        ...,
        description="Text content of the message.",
    )

    @field_validator("content")
    @classmethod
    def validate_non_empty_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message content must not be empty.")
        return cleaned


class MessageOut(BaseModel):
    """Serialized message record."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    conversation_id: str
    role: str
    content: str
    created_at: datetime


class ConversationMessagesResponse(BaseModel):
    """Chronological list of messages for a conversation."""

    conversation_id: str
    messages: list[MessageOut]


class DeleteConversationResponse(BaseModel):
    """Confirmation payload after deleting a conversation."""

    status: str
    conversation_id: str
