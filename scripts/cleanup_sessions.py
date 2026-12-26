"""Explicit maintenance CLI for inspecting or deleting expired/revoked sessions.

Usage:
    # Read-only inspection (default):
    python scripts/cleanup_sessions.py
    python scripts/cleanup_sessions.py --dry-run

    # Explicitly delete expired and revoked UserSession rows:
    python scripts/cleanup_sessions.py --apply

Safety guarantees:
- Defaults to read-only dry-run; never modifies data without `--apply`.
- Never prints DATABASE_URL, credentials, session tokens, hashes, or secrets.
- Always closes the database session in a `finally` block.
- Reuses `backend.services.auth_service.cleanup_expired_sessions()`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import func, or_, select
from sqlalchemy.exc import SQLAlchemyError

from backend.database.config import DatabaseConfigurationError
from backend.database.session import get_session_factory
from backend.models.database_models import UserSession
from backend.services.auth_service import cleanup_expired_sessions


def _count_eligible_sessions(db: Any, cutoff: datetime) -> int:
    """Return the read-only count of expired or revoked UserSession rows."""
    count = db.scalar(
        select(func.count(UserSession.id)).where(
            or_(
                UserSession.expires_at <= cutoff,
                UserSession.revoked_at.is_not(None),
            )
        )
    )
    return int(count or 0)


def main(
    argv: list[str] | None = None,
    *,
    session_factory: Callable[[], Any] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or clean up expired and revoked AgentOS user sessions."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Count eligible expired/revoked sessions without modifying data (default).",
    )
    group.add_argument(
        "--apply",
        action="store_true",
        help="Delete expired and revoked sessions using cleanup_expired_sessions().",
    )
    args = parser.parse_args(argv)

    active_factory = session_factory or get_session_factory()
    cutoff = datetime.now(timezone.utc)
    db: Any | None = None

    try:
        db = active_factory()
        if not args.apply:
            eligible = _count_eligible_sessions(db, cutoff)
            print(f"Eligible expired/revoked sessions: {eligible}")
            print("Dry run complete. No database changes were made.")
            return 0

        deleted = cleanup_expired_sessions(db, now=cutoff)
        print(f"Deleted expired/revoked sessions: {deleted}")
        return 0
    except DatabaseConfigurationError:
        print(
            "Session cleanup unavailable: database configuration error.",
            file=sys.stderr,
        )
        return 1
    except SQLAlchemyError as exc:
        if db is not None:
            try:
                db.rollback()
            except Exception:
                pass
        print(
            f"Session cleanup failed due to a database error ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        if db is not None:
            try:
                db.rollback()
            except Exception:
                pass
        print(
            f"Session cleanup failed unexpectedly ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return 1
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
