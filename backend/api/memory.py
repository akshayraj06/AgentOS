"""FastAPI router for ChromaDB long-term semantic memory endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.api.auth import get_current_user
from backend.database.session import get_db
from backend.memory.memory_service import (
    InvalidMemoryContentError,
    MemoryNotFoundError,
    MemoryService,
    get_memory_service,
)
from backend.models.database_models import User
from backend.models.memory_models import (
    MemoryCreate,
    MemoryDeleteResponse,
    MemoryOut,
    MemorySearchMatch,
    MemorySearchRequest,
    MemorySearchResponse,
)
from backend.services.conversation_service import (
    ConversationNotFoundError,
    InvalidConversationIdError,
    get_conversation_for_owner,
)

router = APIRouter(prefix="/api/memory", tags=["Memory"])


def _verify_optional_conversation_owner(
    request: Request,
    conversation_id: str | None,
    owner_id: str,
) -> str | None:
    """Validate ownership when a client supplies a conversation_id."""
    cleaned = (conversation_id or "").strip()
    if not cleaned:
        return None
    db_provider = request.app.dependency_overrides.get(get_db, get_db)
    db_gen = db_provider()
    db_session = next(db_gen)
    try:
        conv = get_conversation_for_owner(db_session, cleaned, owner_id)
        return str(conv.id)
    except InvalidConversationIdError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    finally:
        db_gen.close()


def _handle_memory_error(exc: Exception) -> HTTPException:
    if isinstance(exc, InvalidMemoryContentError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )
    if isinstance(exc, MemoryNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An unexpected memory service error occurred.",
    )


@router.post(
    "",
    response_model=MemoryOut,
    status_code=status.HTTP_201_CREATED,
    summary="Store a semantic memory",
)
def add_memory_endpoint(
    payload: MemoryCreate,
    request: Request,
    current_user: User = Depends(get_current_user),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryOut:
    """Embed and store a memory scoped strictly to the authenticated user."""
    owner_id = str(current_user.id)
    conv_id = _verify_optional_conversation_owner(
        request, payload.conversation_id, owner_id
    )
    try:
        record = service.add_memory(
            content=payload.content,
            conversation_id=conv_id,
            source_type=payload.source_type,
            owner_id=owner_id,
            require_owner=True,
        )
        return MemoryOut(**record)
    except Exception as exc:
        raise _handle_memory_error(exc) from exc


@router.post(
    "/search",
    response_model=MemorySearchResponse,
    summary="Search semantic memories",
)
def search_memory_endpoint(
    payload: MemorySearchRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    service: MemoryService = Depends(get_memory_service),
) -> MemorySearchResponse:
    """Run tenant-isolated semantic similarity search for the authenticated user."""
    owner_id = str(current_user.id)
    conv_id = _verify_optional_conversation_owner(
        request, payload.conversation_id, owner_id
    )
    try:
        matches = service.search_memories(
            query=payload.query,
            top_k=payload.top_k,
            conversation_id=conv_id,
            owner_id=owner_id,
            require_owner=True,
        )
        return MemorySearchResponse(
            query=payload.query,
            matches=[MemorySearchMatch(**item) for item in matches],
        )
    except Exception as exc:
        raise _handle_memory_error(exc) from exc


@router.get(
    "/{memory_id}",
    response_model=MemoryOut,
    summary="Get a semantic memory by ID",
)
def get_memory_endpoint(
    memory_id: str,
    current_user: User = Depends(get_current_user),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryOut:
    """Retrieve a single stored memory owned by the authenticated user."""
    try:
        record = service.get_memory(
            memory_id,
            owner_id=str(current_user.id),
            require_owner=True,
        )
        return MemoryOut(**record)
    except Exception as exc:
        raise _handle_memory_error(exc) from exc


@router.delete(
    "/{memory_id}",
    response_model=MemoryDeleteResponse,
    summary="Delete a semantic memory",
)
def delete_memory_endpoint(
    memory_id: str,
    current_user: User = Depends(get_current_user),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryDeleteResponse:
    """Delete a stored memory owned by the authenticated user."""
    try:
        service.delete_memory(
            memory_id,
            owner_id=str(current_user.id),
            require_owner=True,
        )
        return MemoryDeleteResponse(status="deleted", memory_id=memory_id)
    except Exception as exc:
        raise _handle_memory_error(exc) from exc
