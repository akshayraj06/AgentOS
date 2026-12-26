"""Persistent conversation and message service backed by SQLAlchemy."""

from datetime import datetime, timezone
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.models.database_models import Conversation, Message

VALID_MESSAGE_ROLES = {"user", "assistant", "system"}


class InvalidConversationIdError(ValueError):
    """Raised when a conversation ID is not a valid UUID."""


class ConversationNotFoundError(LookupError):
    """Raised when a requested conversation does not exist."""


class InvalidMessageError(ValueError):
    """Raised when message role or content fails validation."""


def _validate_uuid(conversation_id: str) -> str:
    """Validate that `conversation_id` is a valid UUID string."""
    cleaned = (conversation_id or "").strip()
    try:
        return str(uuid.UUID(cleaned))
    except (ValueError, AttributeError) as exc:
        raise InvalidConversationIdError(
            "Invalid conversation ID format. Expected a valid UUID."
        ) from exc


def create_conversation(
    db: Session,
    title: str,
    *,
    owner_id: str | None = None,
) -> Conversation:
    """Create and persist a new conversation."""
    cleaned_title = (title or "").strip()
    if not cleaned_title:
        raise ValueError("Conversation title cannot be empty.")

    cleaned_owner_id = (owner_id or "").strip() or None
    conversation = Conversation(title=cleaned_title, owner_id=cleaned_owner_id)
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def get_conversation(db: Session, conversation_id: str) -> Conversation:
    """Retrieve a conversation by ID or raise if invalid or missing."""
    valid_id = _validate_uuid(conversation_id)
    conversation = db.get(Conversation, valid_id)
    if conversation is None:
        raise ConversationNotFoundError(f"Conversation '{valid_id}' was not found.")
    return conversation


def get_conversation_for_owner(
    db: Session,
    conversation_id: str,
    owner_id: str | None,
) -> Conversation:
    """Retrieve a conversation only if it strictly belongs to `owner_id`.

    Fails closed by raising ConversationNotFoundError (HTTP 404) when the
    conversation does not exist, has NULL ownership (legacy record), or
    belongs to another user.
    """
    valid_id = _validate_uuid(conversation_id)
    conversation = db.get(Conversation, valid_id)
    if (
        conversation is None
        or not owner_id
        or not conversation.owner_id
        or str(conversation.owner_id) != str(owner_id)
    ):
        raise ConversationNotFoundError(f"Conversation '{valid_id}' was not found.")
    return conversation


def list_conversations(
    db: Session,
    skip: int = 0,
    limit: int = 20,
    *,
    owner_id: str | None = None,
    require_owner: bool = False,
) -> tuple[list[Conversation], int]:
    """Return a paginated list of conversations and the total count.

    When `require_owner=True`, missing `owner_id` returns an empty result and
    NULL-owner historical conversations are never included.
    """
    safe_skip = max(0, skip)
    safe_limit = max(1, min(limit, 100))

    if require_owner and not owner_id:
        return [], 0

    filters = []
    if owner_id is not None:
        filters.append(Conversation.owner_id == str(owner_id))

    count_stmt = select(func.count()).select_from(Conversation)
    stmt = (
        select(Conversation)
        .order_by(Conversation.updated_at.desc(), Conversation.created_at.desc())
        .offset(safe_skip)
        .limit(safe_limit)
    )
    if filters:
        count_stmt = count_stmt.where(*filters)
        stmt = stmt.where(*filters)

    total = db.scalar(count_stmt) or 0
    items = list(db.scalars(stmt).all())
    return items, int(total)


def save_message(
    db: Session,
    conversation_id: str,
    role: str,
    content: str,
    *,
    owner_id: str | None = None,
    require_owner: bool = False,
) -> Message:
    """Save a message to an existing conversation and update its timestamp."""
    if require_owner or owner_id is not None:
        conversation = get_conversation_for_owner(db, conversation_id, owner_id)
    else:
        conversation = get_conversation(db, conversation_id)

    cleaned_role = (role or "").strip().lower()
    if cleaned_role not in VALID_MESSAGE_ROLES:
        raise InvalidMessageError(
            f"Invalid message role '{role}'. Must be one of: user, assistant, system."
        )

    cleaned_content = (content or "").strip()
    if not cleaned_content:
        raise InvalidMessageError("Message content cannot be empty.")

    message = Message(
        conversation_id=conversation.id,
        role=cleaned_role,
        content=cleaned_content,
    )
    conversation.updated_at = datetime.now(timezone.utc)
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def get_conversation_messages(
    db: Session,
    conversation_id: str,
    *,
    owner_id: str | None = None,
    require_owner: bool = False,
) -> list[Message]:
    """Retrieve all messages for a conversation in chronological order."""
    if require_owner or owner_id is not None:
        conversation = get_conversation_for_owner(db, conversation_id, owner_id)
    else:
        conversation = get_conversation(db, conversation_id)
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.asc(), Message.id.asc())
    )
    return list(db.scalars(stmt).all())


def delete_conversation(
    db: Session,
    conversation_id: str,
    *,
    owner_id: str | None = None,
    require_owner: bool = False,
) -> None:
    """Delete a conversation and its associated messages safely."""
    if require_owner or owner_id is not None:
        conversation = get_conversation_for_owner(db, conversation_id, owner_id)
    else:
        conversation = get_conversation(db, conversation_id)
    db.delete(conversation)
    db.commit()
