"""FastAPI router for persistent conversation and message endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user
from backend.database.config import DatabaseConfigurationError
from backend.database.session import get_db
from backend.models.conversation_models import (
    ConversationCreate,
    ConversationListResponse,
    ConversationMessagesResponse,
    ConversationOut,
    DeleteConversationResponse,
    MessageCreate,
    MessageOut,
)
from backend.models.database_models import User
from backend.services.conversation_service import (
    ConversationNotFoundError,
    InvalidConversationIdError,
    InvalidMessageError,
    create_conversation,
    delete_conversation,
    get_conversation_for_owner,
    get_conversation_messages,
    list_conversations,
    save_message,
)

router = APIRouter(prefix="/api/conversations", tags=["Conversations"])


def _handle_service_error(exc: Exception) -> HTTPException:
    """Map domain and database exceptions to safe HTTP responses."""
    if isinstance(exc, InvalidConversationIdError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, ConversationNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, InvalidMessageError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )
    if isinstance(exc, DatabaseConfigurationError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    if isinstance(exc, SQLAlchemyError):
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while processing the request.",
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An unexpected error occurred.",
    )


@router.post(
    "",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation",
)
async def create_conversation_endpoint(
    payload: ConversationCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationOut:
    """Create and persist a new conversation owned by the authenticated user."""
    try:
        record = create_conversation(
            db, title=payload.title, owner_id=str(current_user.id)
        )
        return ConversationOut.model_validate(record)
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.get(
    "",
    response_model=ConversationListResponse,
    summary="List conversations with pagination",
)
async def list_conversations_endpoint(
    skip: int = Query(0, ge=0, description="Number of records to skip."),
    limit: int = Query(20, ge=1, le=100, description="Maximum records to return."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationListResponse:
    """Return paginated conversations owned by the authenticated user."""
    try:
        items, total = list_conversations(
            db,
            skip=skip,
            limit=limit,
            owner_id=str(current_user.id),
            require_owner=True,
        )
        return ConversationListResponse(
            items=[ConversationOut.model_validate(item) for item in items],
            total=total,
            skip=skip,
            limit=limit,
        )
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.get(
    "/{conversation_id}",
    response_model=ConversationOut,
    summary="Get a conversation by ID",
)
async def get_conversation_endpoint(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationOut:
    """Retrieve a single conversation owned by the authenticated user."""
    try:
        record = get_conversation_for_owner(db, conversation_id, str(current_user.id))
        return ConversationOut.model_validate(record)
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.get(
    "/{conversation_id}/messages",
    response_model=ConversationMessagesResponse,
    summary="List messages in a conversation",
)
async def get_messages_endpoint(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationMessagesResponse:
    """Retrieve messages for a conversation owned by the authenticated user."""
    try:
        messages = get_conversation_messages(
            db,
            conversation_id,
            owner_id=str(current_user.id),
            require_owner=True,
        )
        return ConversationMessagesResponse(
            conversation_id=conversation_id,
            messages=[MessageOut.model_validate(msg) for msg in messages],
        )
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.post(
    "/{conversation_id}/messages",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
    summary="Add a message to a conversation",
)
async def add_message_endpoint(
    conversation_id: str,
    payload: MessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> MessageOut:
    """Save a new message inside a conversation owned by the authenticated user."""
    try:
        message = save_message(
            db,
            conversation_id=conversation_id,
            role=payload.role,
            content=payload.content,
            owner_id=str(current_user.id),
            require_owner=True,
        )
        return MessageOut.model_validate(message)
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.delete(
    "/{conversation_id}",
    response_model=DeleteConversationResponse,
    summary="Delete a conversation",
)
async def delete_conversation_endpoint(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DeleteConversationResponse:
    """Delete a conversation owned by the authenticated user and all its messages."""
    try:
        delete_conversation(
            db,
            conversation_id,
            owner_id=str(current_user.id),
            require_owner=True,
        )
        return DeleteConversationResponse(
            status="deleted",
            conversation_id=conversation_id,
        )
    except Exception as exc:
        raise _handle_service_error(exc) from exc
