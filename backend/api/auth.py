"""FastAPI router and reusable dependency for Stage 1 authentication."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from backend.database.session import get_db
from backend.models.auth_models import LoginRequest, LogoutResponse, UserResponse
from backend.models.database_models import User
from backend.services.auth_service import (
    SESSION_COOKIE_NAME,
    authenticate_user,
    create_user_session,
    get_session_ttl_seconds,
    is_secure_cookie,
    resolve_user_from_token,
    revoke_session_by_token,
)
from backend.services.login_rate_limiter import (
    LoginRateLimiter,
    RateLimiterUnavailableError,
    get_login_rate_limiter,
)

INVALID_CREDENTIALS_MESSAGE = "Invalid email or password."
RATE_LIMITED_MESSAGE = "Too many failed login attempts. Please try again later."
RATE_LIMITER_UNAVAILABLE_MESSAGE = "Authentication service is temporarily unavailable."
UNAUTHENTICATED_MESSAGE = "Authentication required."

router = APIRouter(prefix="/api/auth", tags=["Auth"])


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    """Resolve and validate the authenticated user from the HttpOnly session cookie."""
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    user = resolve_user_from_token(db, raw_token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=UNAUTHENTICATED_MESSAGE,
        )
    return user


@router.post(
    "/login",
    response_model=UserResponse,
    summary="Authenticate and start a server-side session",
)
def login_endpoint(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    rate_limiter: LoginRateLimiter = Depends(get_login_rate_limiter),
) -> UserResponse:
    """Verify credentials, create a hashed PostgreSQL session, and set HttpOnly cookie."""
    # Never trust X-Forwarded-For or arbitrary client-controlled forwarding headers.
    client_ip = request.client.host if request.client and request.client.host else "unknown"
    try:
        retry_after, reservation = rate_limiter.reserve_attempt(
            client_ip, payload.email
        )
    except RateLimiterUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=RATE_LIMITER_UNAVAILABLE_MESSAGE,
            headers={"Retry-After": str(exc.retry_after_s)},
        ) from None

    if retry_after > 0:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=RATE_LIMITED_MESSAGE,
            headers={"Retry-After": str(retry_after)},
        )

    auth_succeeded = False
    try:
        user = authenticate_user(db, payload.email, payload.password)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=INVALID_CREDENTIALS_MESSAGE,
            )

        ttl_seconds = get_session_ttl_seconds()
        _session_row, raw_token = create_user_session(
            db,
            user.id,
            ttl_seconds=ttl_seconds,
        )
        auth_succeeded = True
    finally:
        rate_limiter.release_attempt(reservation, succeeded=auth_succeeded)

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=is_secure_cookie(),
        path="/",
        max_age=ttl_seconds,
    )
    return UserResponse.model_validate(user)


@router.post(
    "/logout",
    response_model=LogoutResponse,
    summary="Revoke the current session and clear the session cookie",
)
def logout_endpoint(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> LogoutResponse:
    """Revoke the server-side session if present and clear the client cookie."""
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if raw_token:
        revoke_session_by_token(db, raw_token)
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=is_secure_cookie(),
    )
    return LogoutResponse(message="Logged out.")


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Return the currently authenticated user",
)
def me_endpoint(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    """Return safe profile fields for the authenticated user."""
    return UserResponse.model_validate(current_user)
