"""Explicit, non-destructive setup CLI for LangGraph PostgreSQL checkpoints.

Usage:
    # Inspect current tables without modifying the database (default / safe):
    python scripts/setup_checkpoints.py --dry-run

    # Apply LangGraph's idempotent PostgresSaver.setup() migrations:
    python scripts/setup_checkpoints.py --apply

Safety guarantees:
- Never prints DATABASE_URL, passwords, or connection details.
- Never drops, truncates, or alters AgentOS business tables.
- Only creates/updates LangGraph's checkpoint tables:
  checkpoint_migrations, checkpoints, checkpoint_blobs, checkpoint_writes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.checkpointer import (
    CHECKPOINT_TABLES,
    CheckpointerUnavailableError,
    PostgresCheckpointerManager,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or initialize LangGraph PostgreSQL checkpoint tables."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Inspect existing tables without modifying the database (default).",
    )
    group.add_argument(
        "--apply",
        action="store_true",
        help="Run PostgresSaver.setup() to create missing checkpoint tables/indexes.",
    )
    args = parser.parse_args(argv)

    print(f"Target checkpoint tables: {', '.join(CHECKPOINT_TABLES)}")
    manager = PostgresCheckpointerManager(min_size=1, max_size=1)
    try:
        manager.open()
        status = manager.inspect_existing_tables()
        print(
            "Existing checkpoint tables: "
            f"{', '.join(status['existing_checkpoint_tables']) or '(none)'}"
        )
        print(
            "Missing checkpoint tables: "
            f"{', '.join(status['missing_checkpoint_tables']) or '(none)'}"
        )
        print(
            "Existing AgentOS tables (untouched): "
            f"{', '.join(status['existing_agentos_tables']) or '(none)'}"
        )

        if not args.apply:
            print("Dry run complete. No database changes were made.")
            return 0

        result = manager.setup_schema()
        print(
            "Checkpoint setup complete. Tables now present: "
            f"{', '.join(result['after']['existing_checkpoint_tables'])}"
        )
        return 0
    except CheckpointerUnavailableError as exc:
        print(f"Checkpointer setup unavailable: {exc}", file=sys.stderr)
        return 1
    finally:
        manager.close()


if __name__ == "__main__":
    raise SystemExit(main())
