"""Database environment configuration helpers for AgentOS."""

import os

from dotenv import load_dotenv
from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import ArgumentError


class DatabaseConfigurationError(RuntimeError):
    """Raised when DATABASE_URL is missing, placeholder-only, or malformed."""


def _load_env() -> None:
    """Load environment variables from .env if present without overriding OS env."""
    load_dotenv(override=False)


def get_database_url() -> str:
    """Read and validate DATABASE_URL without exposing credentials in errors."""
    _load_env()
    raw_url = os.getenv("DATABASE_URL", "").strip()
    if not raw_url:
        raise DatabaseConfigurationError(
            "DATABASE_URL is not configured. Copy .env.example to .env and set "
            "a valid PostgreSQL connection string."
        )

    if "YOUR_PASSWORD" in raw_url:
        raise DatabaseConfigurationError(
            "DATABASE_URL still contains the placeholder 'YOUR_PASSWORD'. "
            "Update .env with your PostgreSQL password."
        )

    try:
        parsed = make_url(raw_url)
    except ArgumentError as exc:
        raise DatabaseConfigurationError(
            "DATABASE_URL is invalid. Expected format: "
            "postgresql+psycopg://user:password@localhost:5432/agentos_db"
        ) from exc

    if not parsed.drivername:
        raise DatabaseConfigurationError("DATABASE_URL must include a database driver.")

    return raw_url


def is_database_configured() -> bool:
    """Return True if DATABASE_URL is present and syntactically valid."""
    try:
        get_database_url()
        return True
    except DatabaseConfigurationError:
        return False
