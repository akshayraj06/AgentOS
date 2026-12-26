"""Server-side authentication and session service for AgentOS (Stage 1).

Security guarantees:
- Passwords hashed exclusively with Argon2id via `pwdlib[argon2]`.
- Raw session tokens are cryptographically random (`secrets.token_urlsafe(32)`)
  and NEVER stored in PostgreSQL or logged; only SHA-256 hex hashes are stored.
- Development auth bypass is fail-closed: disabled by default and permitted
  ONLY when `APP_ENV == "development"` AND `AUTH_DEV_BYPASS == "true"`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import secrets

from pwdlib import PasswordHash
from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session

from backend.models.database_models import User, UserSession

SESSION_COOKIE_NAME = "agentos_session"
DEFAULT_SESSION_TTL_HOURS = 24.0
VALID_USER_ROLES: frozenset[str] = frozenset({"user", "approver", "admin"})
APPROVER_ROLES: frozenset[str] = frozenset({"approver", "admin"})
_password_hasher = PasswordHash.recommended()


def validate_user_role(role: str) -> str:
    """Validate and normalize a user role."""
    cleaned = (role or "").strip().lower()
    if cleaned not in VALID_USER_ROLES:
        raise ValueError(
            f"Invalid user role '{role}'. Must be one of: user, approver, admin."
        )
    return cleaned


class AuthConfigurationError(RuntimeError):
    """Raised on invalid or unsafe authentication environment configuration."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_email(email: str) -> str:
    """Normalize and minimally validate an email address."""
    cleaned = (email or "").strip().lower()
    if not cleaned or "@" not in cleaned or cleaned.startswith("@") or cleaned.endswith("@"):
        raise ValueError("Invalid email address format.")
    return cleaned


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if not password:
        raise ValueError("Password must not be empty.")
    return _password_hasher.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2 hash safely."""
    if not plain_password or not password_hash:
        return False
    try:
        return bool(_password_hasher.verify(plain_password, password_hash))
    except Exception:
        return False


def generate_session_token() -> str:
    """Generate a cryptographically secure URL-safe random session token."""
    return secrets.token_urlsafe(32)


def hash_session_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of a raw session token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def get_app_env() -> str:
    """Return normalized APP_ENV, defaulting fail-closed to 'production'."""
    raw = os.getenv("APP_ENV", "").strip().lower()
    return raw if raw else "production"


def is_auth_dev_bypass_enabled() -> bool:
    """Return True ONLY when APP_ENV=='development' AND AUTH_DEV_BYPASS=='true'.

    In every other environment, setting AUTH_DEV_BYPASS=true is rejected.
    """
    env = get_app_env()
    bypass_raw = os.getenv("AUTH_DEV_BYPASS", "false").strip().lower()
    if bypass_raw in {"", "0", "false", "no", "off"}:
        return False
    if bypass_raw != "true":
        raise AuthConfigurationError(
            "AUTH_DEV_BYPASS must be explicitly 'true' or 'false'."
        )
    if env != "development":
        raise AuthConfigurationError(
            "AUTH_DEV_BYPASS is strictly forbidden outside APP_ENV=development."
        )
    return True


def is_secure_cookie() -> bool:
    """Mark session cookies Secure outside explicit local development."""
    return get_app_env() != "development"


def get_session_ttl_seconds() -> int:
    """Return configured session lifetime in seconds (default 24 hours)."""
    raw = os.getenv("SESSION_TTL_HOURS", "").strip()
    if not raw:
        return int(DEFAULT_SESSION_TTL_HOURS * 3600)
    try:
        hours = float(raw)
        if hours > 0:
            return int(hours * 3600)
    except ValueError:
        pass
    return int(DEFAULT_SESSION_TTL_HOURS * 3600)


def authenticate_user(db: Session, email: str, password: str) -> User | None:
    """Authenticate an active user by email and password, returning None on failure."""
    try:
        normalized = normalize_email(email)
    except ValueError:
        return None
    if not password:
        return None

    user = db.scalar(select(User).where(User.email == normalized))
    if user is None or not user.is_active:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


def create_user_session(
    db: Session,
    user_id: str,
    *,
    ttl_seconds: int | None = None,
    now: datetime | None = None,
) -> tuple[UserSession, str]:
    """Create a PostgreSQL session storing only the SHA-256 hash of the token."""
    raw_token = generate_session_token()
    token_hash = hash_session_token(raw_token)
    created_at = _as_utc(now) if now is not None else _utc_now()
    lifetime = ttl_seconds if ttl_seconds is not None and ttl_seconds > 0 else get_session_ttl_seconds()
    expires_at = created_at + timedelta(seconds=lifetime)

    session_row = UserSession(
        user_id=user_id,
        token_hash=token_hash,
        created_at=created_at,
        expires_at=expires_at,
        revoked_at=None,
    )
    db.add(session_row)
    db.commit()
    db.refresh(session_row)
    return session_row, raw_token


def get_active_session_by_token(
    db: Session,
    raw_token: str | None,
    *,
    now: datetime | None = None,
) -> UserSession | None:
    """Look up a non-revoked, unexpired session matching the raw token."""
    if not raw_token or not raw_token.strip():
        return None
    candidate_hash = hash_session_token(raw_token.strip())
    session_row = db.scalar(
        select(UserSession).where(UserSession.token_hash == candidate_hash)
    )
    if session_row is None:
        return None
    if not hmac.compare_digest(session_row.token_hash, candidate_hash):
        return None
    if session_row.revoked_at is not None:
        return None
    current_time = _as_utc(now) if now is not None else _utc_now()
    if _as_utc(session_row.expires_at) <= current_time:
        return None
    return session_row


def resolve_user_from_token(
    db: Session,
    raw_token: str | None,
    *,
    now: datetime | None = None,
) -> User | None:
    """Resolve the active User associated with a valid session token."""
    session_row = get_active_session_by_token(db, raw_token, now=now)
    if session_row is None:
        return None
    user = db.get(User, session_row.user_id)
    if user is None or not user.is_active:
        return None
    return user


def revoke_session_by_token(
    db: Session,
    raw_token: str | None,
    *,
    now: datetime | None = None,
) -> bool:
    """Idempotently revoke the session matching the raw token if present."""
    if not raw_token or not raw_token.strip():
        return False
    candidate_hash = hash_session_token(raw_token.strip())
    revoked_time = _as_utc(now) if now is not None else _utc_now()
    result = db.execute(
        update(UserSession)
        .where(
            UserSession.token_hash == candidate_hash,
            UserSession.revoked_at.is_(None),
        )
        .values(revoked_at=revoked_time)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    db.expire_all()
    return bool(result.rowcount)


def cleanup_expired_sessions(
    db: Session,
    *,
    now: datetime | None = None,
) -> int:
    """Explicitly delete expired and revoked UserSession rows.

    Must be invoked explicitly; never called automatically during startup,
    login, logout, or /api/auth/me. Active unexpired, non-revoked sessions
    are strictly preserved.
    """
    cutoff = _as_utc(now) if now is not None else _utc_now()
    result = db.execute(
        delete(UserSession)
        .where(
            or_(
                UserSession.expires_at <= cutoff,
                UserSession.revoked_at.is_not(None),
            )
        )
        .execution_options(synchronize_session=False)
    )
    db.commit()
    db.expire_all()
    return int(result.rowcount or 0)
