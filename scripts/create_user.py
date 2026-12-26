"""Interactive CLI for provisioning local AgentOS user accounts securely.

Usage:
    python scripts/create_user.py --email alice@example.com --role user
    python scripts/create_user.py --email approver@example.com --role approver
    python scripts/create_user.py --email admin@example.com --role admin

Safety guarantees:
- Passwords are collected interactively via `getpass` only (never CLI flags).
- Reuses `backend.services.auth_service` (`normalize_email`, `validate_user_role`,
  `hash_password` using Argon2id) and SQLAlchemy ORM `User`.
- Never prints plaintext passwords, password hashes, DATABASE_URL, or secrets.
- Prevents duplicate email creation and requires explicit interactive confirmation
  before creating an `admin` account.
- Always closes the database session in a `finally` block.
"""

from __future__ import annotations

import argparse
import getpass
from pathlib import Path
import sys
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from backend.database.config import DatabaseConfigurationError
from backend.database.session import get_session_factory
from backend.models.database_models import User
from backend.services.auth_service import (
    hash_password,
    normalize_email,
    validate_user_role,
)

MIN_PASSWORD_LENGTH = 8


def main(
    argv: list[str] | None = None,
    *,
    session_factory: Callable[[], Any] | None = None,
    password_fn: Callable[[str], str] | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Securely provision an AgentOS user account with interactive password input."
    )
    parser.add_argument(
        "--email",
        required=True,
        help="Email address for the new account (normalized to lowercase).",
    )
    parser.add_argument(
        "--role",
        default="user",
        choices=("user", "approver", "admin"),
        help="Account role (default: user).",
    )
    parser.add_argument(
        "--inactive",
        action="store_true",
        help="Create the account in an inactive state (default: active).",
    )
    args = parser.parse_args(argv)

    try:
        email = normalize_email(args.email)
        role = validate_user_role(args.role)
    except ValueError as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 2

    prompt_input = input_fn or input
    prompt_password = password_fn or getpass.getpass

    if role == "admin":
        confirmation = prompt_input(
            f"Confirm creating privileged ADMIN account '{email}' (type 'CREATE ADMIN' to proceed): "
        ).strip()
        if confirmation != "CREATE ADMIN":
            print("Admin account creation cancelled.")
            return 1

    try:
        password = prompt_password(f"Enter password for {email}: ")
        confirm_password = prompt_password("Confirm password: ")
    except (EOFError, KeyboardInterrupt):
        print("\nAccount creation cancelled.", file=sys.stderr)
        return 1

    if not password:
        print("Validation error: Password must not be empty.", file=sys.stderr)
        return 2
    if len(password) < MIN_PASSWORD_LENGTH:
        print(
            f"Validation error: Password must be at least {MIN_PASSWORD_LENGTH} characters.",
            file=sys.stderr,
        )
        return 2
    if password != confirm_password:
        print("Validation error: Passwords do not match.", file=sys.stderr)
        return 2

    active_factory = session_factory or get_session_factory()
    db: Any | None = None

    try:
        db = active_factory()
        existing = db.scalar(select(User.id).where(User.email == email))
        if existing is not None:
            print("Error: An account with that email already exists.", file=sys.stderr)
            return 1

        user = User(
            email=email,
            password_hash=hash_password(password),
            role=role,
            is_active=not args.inactive,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        print(
            f"Created account id={user.id} role={user.role} is_active={user.is_active}"
        )
        return 0
    except IntegrityError:
        if db is not None:
            try:
                db.rollback()
            except Exception:
                pass
        print("Error: An account with that email already exists.", file=sys.stderr)
        return 1
    except DatabaseConfigurationError:
        print(
            "Database configuration error. Verify DATABASE_URL is configured.",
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
            f"Database error while creating account ({type(exc).__name__}).",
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
