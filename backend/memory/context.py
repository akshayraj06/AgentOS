"""Reusable, secret-safe semantic memory helpers for AgentOS workflows."""

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 3
DEFAULT_MIN_SIMILARITY = 0.35
DEFAULT_MIN_MEMORY_LENGTH = 25

_SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-or-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bbearer\s+[A-Za-z0-9._-]{12,}\b", re.IGNORECASE),
    re.compile(
        r"\b(openai_api_key|google_api_key|gemini_api_key|openrouter_api_key|"
        r"anthropic_api_key|api[_-]?key|password|passwd|secret|"
        r"database_url|access[_-]?token)\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
    re.compile(r"postgres(?:ql)?(?:\+\w+)?://\S+", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def contains_sensitive_data(text: str) -> bool:
    """Return True if text appears to contain API keys, passwords, or credentials."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _SENSITIVE_PATTERNS)


def _normalize_similarity_score(item: dict[str, Any]) -> float:
    """Normalize a match's similarity score to [0.0, 1.0].

    `MemoryService.search_memories()` returns `score = max(0.0, 1.0 - cosine_distance)`.
    If a custom provider supplies only raw `distance`, convert it here.
    """
    if "score" in item and item["score"] is not None:
        raw_score = float(item["score"])
        return max(0.0, min(1.0, raw_score))
    if "distance" in item and item["distance"] is not None:
        raw_distance = float(item["distance"])
        return max(0.0, min(1.0, 1.0 - raw_distance))
    return 0.0


def format_memory_context(memories: list[dict[str, Any]]) -> str:
    """Format retrieved memories into a concise prompt-context block."""
    if not memories:
        return ""
    lines = ["Relevant Long-Term Memories (from this conversation):"]
    for item in memories:
        content = str(item.get("content") or "").strip()
        if content:
            lines.append(f"- {content}")
    return "\n".join(lines) if len(lines) > 1 else ""


def retrieve_memory_context(
    service: Any | None,
    query: str,
    conversation_id: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SIMILARITY,
    *,
    owner_id: str | None = None,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Safely retrieve conversation- and tenant-scoped memories above `min_score`.

    Conversation filtering is explicit: when `conversation_id` is absent or
    blank, no cross-conversation lookup is performed. When `owner_id` is
    supplied, it is passed to `search_memories` and defensively verified on
    every returned record.

    Returns:
        `(filtered_memories, formatted_context, warning_message)`
    """
    cleaned_query = (query or "").strip()
    conv_id = (conversation_id or "").strip()
    owner_str = (owner_id or "").strip() or None
    if service is None or not cleaned_query or not conv_id:
        return [], "", None

    try:
        search_kwargs: dict[str, Any] = {
            "query": cleaned_query,
            "top_k": top_k,
            "conversation_id": conv_id,
        }
        if owner_str is not None:
            search_kwargs["owner_id"] = owner_str
            search_kwargs["require_owner"] = True
        raw_matches = service.search_memories(**search_kwargs)
    except Exception as exc:
        logger.warning(
            "memory_retrieve skipped due to error=%s",
            type(exc).__name__,
        )
        return (
            [],
            "",
            "Memory retrieval was skipped due to a temporary service error.",
        )

    filtered: list[dict[str, Any]] = []
    for item in raw_matches or []:
        if not isinstance(item, dict):
            continue
        meta = item.get("metadata") or {}
        item_conv_id = str(meta.get("conversation_id") or "").strip()
        # Defensive isolation check: never surface another conversation's memory.
        if item_conv_id != conv_id:
            continue
        if owner_str is not None:
            item_owner_id = str(meta.get("owner_id") or "").strip()
            if not item_owner_id or item_owner_id != owner_str:
                continue
        score = _normalize_similarity_score(item)
        if score < min_score:
            continue
        content = str(item.get("content") or "").strip()
        if not content or contains_sensitive_data(content):
            continue
        filtered.append(
            {
                "id": str(item.get("id") or ""),
                "content": content,
                "score": round(score, 6),
                "metadata": meta,
            }
        )

    return filtered, format_memory_context(filtered), None


def should_save_memory(
    content: str,
    status: str,
    approved: bool = True,
    min_length: int = DEFAULT_MIN_MEMORY_LENGTH,
) -> bool:
    """Return True only for completed, approved, non-sensitive, substantive content."""
    if status != "completed" or not approved:
        return False
    cleaned = (content or "").strip()
    if len(cleaned) < min_length:
        return False
    if contains_sensitive_data(cleaned):
        return False
    return True


def save_workflow_memory(
    service: Any | None,
    content: str,
    conversation_id: str | None = None,
    source_type: str = "workflow_summary",
    status: str = "completed",
    approved: bool = True,
    min_length: int = DEFAULT_MIN_MEMORY_LENGTH,
    *,
    owner_id: str | None = None,
) -> tuple[bool, str | None]:
    """Safely store a curated workflow memory scoped to `conversation_id` and `owner_id`.

    Returns:
        `(memory_saved, warning_message)`
    """
    conv_id = (conversation_id or "").strip()
    owner_str = (owner_id or "").strip() or None
    if service is None or not conv_id:
        return False, None

    if not should_save_memory(
        content=content,
        status=status,
        approved=approved,
        min_length=min_length,
    ):
        return False, None

    try:
        add_kwargs: dict[str, Any] = {
            "content": content.strip(),
            "conversation_id": conv_id,
            "source_type": source_type,
        }
        if owner_str is not None:
            add_kwargs["owner_id"] = owner_str
            add_kwargs["require_owner"] = True
        record = service.add_memory(**add_kwargs)
        return bool(record.get("created", False)), None
    except Exception as exc:
        logger.warning(
            "memory_save skipped due to error=%s",
            type(exc).__name__,
        )
        return (
            False,
            "Memory storage was skipped due to a temporary service error.",
        )
