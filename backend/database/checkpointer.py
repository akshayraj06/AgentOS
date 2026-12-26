"""Durable PostgreSQL LangGraph checkpointer service for AgentOS.

Manages a dedicated `psycopg_pool.ConnectionPool` and `PostgresSaver` instance
separate from the SQLAlchemy ORM engine/session used for business tables.

Important safety notes:
- Schema setup (`PostgresSaver.setup()`) is NEVER executed automatically on
  import or ordinary request handling. Use `scripts/setup_checkpoints.py`
  explicitly after reviewing the tables to be created.
- Connection strings, passwords, and raw database exceptions are NEVER logged
  or included in raised error messages.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from backend.database.config import DatabaseConfigurationError, get_database_url

logger = logging.getLogger(__name__)

# Tables managed exclusively by LangGraph's PostgresSaver.setup()
CHECKPOINT_TABLES: tuple[str, ...] = (
    "checkpoint_migrations",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
)

# Existing AgentOS business tables that must never conflict with checkpointing.
AGENTOS_BUSINESS_TABLES: tuple[str, ...] = (
    "conversations",
    "messages",
    "agent_tasks",
    "approval_requests",
    "alembic_version",
)

DEFAULT_POOL_MIN_SIZE = 1
DEFAULT_POOL_MAX_SIZE = 5
DEFAULT_POOL_TIMEOUT_S = 10.0


class CheckpointerUnavailableError(RuntimeError):
    """Raised when the durable PostgreSQL checkpointer cannot be initialized."""


def normalize_psycopg_conninfo(database_url: str) -> str:
    """Convert a SQLAlchemy PostgreSQL URL into a psycopg conninfo URI.

    Raises CheckpointerUnavailableError without echoing the input URL if the
    scheme is missing or not PostgreSQL.
    """
    raw = (database_url or "").strip()
    if not raw:
        raise CheckpointerUnavailableError(
            "DATABASE_URL is empty; PostgreSQL checkpointer cannot be configured."
        )

    if raw.startswith("postgresql+psycopg://"):
        return "postgresql://" + raw[len("postgresql+psycopg://") :]
    if raw.startswith("postgres+psycopg://"):
        return "postgresql://" + raw[len("postgres+psycopg://") :]
    if raw.startswith("postgresql://"):
        return raw
    if raw.startswith("postgres://"):
        return "postgresql://" + raw[len("postgres://") :]

    raise CheckpointerUnavailableError(
        "PostgreSQL checkpointer requires a postgresql:// or "
        "postgresql+psycopg:// DATABASE_URL."
    )


def _read_pool_int(env_name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= minimum else default


def _read_pool_float(env_name: str, default: float, minimum: float = 0.5) -> float:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value >= minimum else default


def is_checkpoint_enabled() -> bool:
    """Return True unless CHECKPOINTER_ENABLED is explicitly disabled."""
    raw = os.getenv("CHECKPOINTER_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


class PostgresCheckpointerManager:
    """Owns a dedicated psycopg ConnectionPool and a single PostgresSaver."""

    def __init__(
        self,
        database_url: str | None = None,
        *,
        min_size: int | None = None,
        max_size: int | None = None,
        timeout: float | None = None,
        pool_factory: Any | None = None,
        saver_factory: Any | None = None,
    ) -> None:
        self._explicit_database_url = database_url
        self._min_size = (
            min_size
            if min_size is not None
            else _read_pool_int("CHECKPOINT_POOL_MIN_SIZE", DEFAULT_POOL_MIN_SIZE)
        )
        self._max_size = (
            max_size
            if max_size is not None
            else _read_pool_int("CHECKPOINT_POOL_MAX_SIZE", DEFAULT_POOL_MAX_SIZE)
        )
        if self._max_size < self._min_size:
            self._max_size = self._min_size
        self._timeout = (
            timeout
            if timeout is not None
            else _read_pool_float("CHECKPOINT_POOL_TIMEOUT", DEFAULT_POOL_TIMEOUT_S)
        )
        self._pool_factory = pool_factory or ConnectionPool
        self._saver_factory = saver_factory or PostgresSaver
        self._pool: Any | None = None
        self._checkpointer: Any | None = None

    @property
    def is_open(self) -> bool:
        return self._pool is not None and self._checkpointer is not None

    def open(self) -> Any:
        """Open the dedicated connection pool and create the PostgresSaver.

        Idempotent: returns the existing saver instance when already open.
        Does NOT run `setup()` automatically.
        """
        if self._checkpointer is not None:
            return self._checkpointer

        try:
            db_url = (
                self._explicit_database_url
                if self._explicit_database_url is not None
                else get_database_url()
            )
            conninfo = normalize_psycopg_conninfo(db_url)
        except DatabaseConfigurationError as exc:
            raise CheckpointerUnavailableError(str(exc)) from exc

        try:
            pool = self._pool_factory(
                conninfo=conninfo,
                min_size=self._min_size,
                max_size=self._max_size,
                timeout=self._timeout,
                open=False,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                },
            )
            pool.open(wait=True, timeout=self._timeout)
            saver = self._saver_factory(pool)
        except Exception as exc:
            logger.warning(
                "checkpointer status=init_failed error_type=%s",
                type(exc).__name__,
            )
            raise CheckpointerUnavailableError(
                f"Failed to initialize PostgreSQL checkpointer ({type(exc).__name__})."
            ) from None

        self._pool = pool
        self._checkpointer = saver
        logger.info(
            "checkpointer status=opened backend=postgres min_size=%d max_size=%d",
            self._min_size,
            self._max_size,
        )
        return self._checkpointer

    def get_checkpointer(self) -> Any | None:
        """Return the active PostgresSaver instance if open, else None."""
        return self._checkpointer

    def close(self) -> None:
        """Close the dedicated connection pool safely and clear cached state."""
        pool = self._pool
        self._pool = None
        self._checkpointer = None
        if pool is not None:
            try:
                pool.close()
                logger.info("checkpointer status=closed backend=postgres")
            except Exception as exc:
                logger.warning(
                    "checkpointer status=close_error error_type=%s",
                    type(exc).__name__,
                )

    def inspect_existing_tables(self) -> dict[str, list[str]]:
        """Return which checkpoint tables and AgentOS tables currently exist."""
        if self._pool is None:
            raise CheckpointerUnavailableError(
                "Checkpointer pool is not open; call open() first."
            )
        all_names = list(CHECKPOINT_TABLES) + list(AGENTOS_BUSINESS_TABLES)
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = current_schema()
                      AND table_name = ANY(%s)
                    """,
                    (all_names,),
                )
                rows = cur.fetchall()
        found = {
            (row["table_name"] if isinstance(row, dict) else row[0])
            for row in rows
        }
        return {
            "existing_checkpoint_tables": sorted(found.intersection(CHECKPOINT_TABLES)),
            "missing_checkpoint_tables": sorted(set(CHECKPOINT_TABLES) - found),
            "existing_agentos_tables": sorted(found.intersection(AGENTOS_BUSINESS_TABLES)),
        }

    def setup_schema(self) -> dict[str, Any]:
        """Explicitly run `PostgresSaver.setup()` on the opened checkpointer.

        Never called automatically during import or FastAPI startup.
        """
        if self._checkpointer is None:
            raise CheckpointerUnavailableError(
                "Checkpointer is not open; call open() before setup_schema()."
            )
        before = self.inspect_existing_tables()
        overlap = set(CHECKPOINT_TABLES).intersection(AGENTOS_BUSINESS_TABLES)
        if overlap:
            raise CheckpointerUnavailableError(
                "Refusing to run checkpoint setup due to table name conflict."
            )
        self._checkpointer.setup()
        after = self.inspect_existing_tables()
        logger.info(
            "checkpointer status=schema_ready tables=%s",
            ",".join(after["existing_checkpoint_tables"]),
        )
        return {"before": before, "after": after}


_manager: PostgresCheckpointerManager | None = None
_override_checkpointer: Any | None = None


def get_checkpointer_manager() -> PostgresCheckpointerManager:
    """Return the process-wide PostgresCheckpointerManager instance."""
    global _manager
    if _manager is None:
        _manager = PostgresCheckpointerManager()
    return _manager


def init_checkpointer() -> Any | None:
    """Initialize the durable checkpointer during FastAPI lifespan startup.

    Returns the active checkpointer when available, or None if disabled,
    unconfigured, or unreachable (so unrelated endpoints like /health stay up).
    """
    if _override_checkpointer is not None:
        return _override_checkpointer
    if not is_checkpoint_enabled():
        logger.info("checkpointer status=disabled")
        return None
    try:
        return get_checkpointer_manager().open()
    except CheckpointerUnavailableError as exc:
        logger.warning("checkpointer status=unavailable reason=%s", type(exc).__name__)
        return None


def close_checkpointer() -> None:
    """Close the process-wide checkpointer manager during lifespan shutdown."""
    global _manager
    if _manager is not None:
        _manager.close()
        _manager = None


def get_active_checkpointer() -> Any | None:
    """Return the currently active checkpointer instance (or None)."""
    if _override_checkpointer is not None:
        return _override_checkpointer
    if _manager is None:
        return None
    return _manager.get_checkpointer()


def set_active_checkpointer(checkpointer: Any | None) -> None:
    """Inject or clear an explicit active checkpointer instance (for tests)."""
    global _override_checkpointer
    _override_checkpointer = checkpointer


def reset_checkpointer_state() -> None:
    """Close and clear all checkpointer module state (useful in tests)."""
    global _override_checkpointer
    _override_checkpointer = None
    close_checkpointer()
