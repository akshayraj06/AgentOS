"""Pydantic request and response schemas for semantic memory endpoints."""

from typing import Any

from pydantic import BaseModel, Field, field_validator


class MemoryCreate(BaseModel):
    """Request payload for storing a semantic memory."""

    content: str = Field(
        ...,
        description="Text content to embed and store in long-term memory.",
        examples=["AgentOS uses PostgreSQL for conversations and ChromaDB for vectors."],
    )
    conversation_id: str | None = Field(
        None,
        description="Optional PostgreSQL conversation UUID associated with this memory.",
    )
    source_type: str = Field(
        "manual",
        max_length=64,
        description="Origin of the memory (e.g., 'manual', 'conversation', 'research').",
    )

    @field_validator("content")
    @classmethod
    def validate_non_empty_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Memory content must not be empty.")
        return cleaned


class MemoryOut(BaseModel):
    """Serialized semantic memory record."""

    id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created: bool | None = None


class MemorySearchRequest(BaseModel):
    """Request payload for semantic similarity search."""

    query: str = Field(
        ...,
        description="Natural-language query to match against stored memories.",
    )
    top_k: int = Field(
        5,
        ge=1,
        le=50,
        description="Maximum number of matching memories to return.",
    )
    conversation_id: str | None = Field(
        None,
        description="Optional conversation ID filter.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        return cleaned


class MemorySearchMatch(BaseModel):
    """Single semantic search match with similarity score."""

    id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float


class MemorySearchResponse(BaseModel):
    """Response payload for semantic memory search."""

    query: str
    matches: list[MemorySearchMatch]


class MemoryDeleteResponse(BaseModel):
    """Confirmation payload after deleting a semantic memory."""

    status: str
    memory_id: str
