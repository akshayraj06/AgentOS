"""Read-only background task inspection and dry-run stale-task recovery CLI.

Usage:
    # Read-only status summary and recent task metadata (default):
    python scripts/manage_background_tasks.py
    python scripts/manage_background_tasks.py --status queued

    # Dry-run stale-task analysis (read-only; never modifies DB or Redis):
    python scripts/manage_background_tasks.py --dry-run-recover
    python scripts/manage_background_tasks.py --dry-run-recover --queued-timeout 300 --running-timeout 600

Safety guarantees:
- Strictly read-only: never modifies PostgreSQL rows or Redis queues.
- Never prints user queries, task outputs, credentials, tokens, or DATABASE_URL.
- Never retries or requeues `rejected`, `awaiting_approval`, `completed`, `failed`,
  `cancelled`, or uncertain `running` tasks.
- Automatic `--execute` recovery is intentionally NOT implemented in this phase
  because the schema has no worker heartbeat/lease or transactional outbox column
  to guarantee safe automatic requeuing without duplicate execution risk.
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

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from backend.database.config import DatabaseConfigurationError
from backend.database.session import get_session_factory
from backend.models.database_models import AgentTask
from backend.services.task_service import (
    DEFAULT_STALE_QUEUED_TIMEOUT_S,
    DEFAULT_STALE_RUNNING_TIMEOUT_S,
    VALID_TASK_STATUSES,
    find_stale_tasks,
)

EXCLUDED_FROM_RECOVERY: frozenset[str] = frozenset(
    {"awaiting_approval", "rejected", "completed", "failed", "cancelled", "pending"}
)


def _fmt_dt(dt: datetime | None) -> str:
    return dt.isoformat() if dt is not None else "none"


def _inspect_tasks(
    db: Any,
    *,
    status_filter: str | None = None,
    limit: int = 25,
) -> int:
    counts_rows = db.execute(
        select(AgentTask.status, func.count(AgentTask.id))
        .group_by(AgentTask.status)
        .order_by(AgentTask.status)
    ).all()
    counts = {str(st): int(cnt) for st, cnt in counts_rows}
    total = sum(counts.values())
    print(f"Total tasks: {total}")
    print(f"Status breakdown: {counts}")

    stmt = select(AgentTask).order_by(AgentTask.updated_at.desc()).limit(max(1, min(limit, 200)))
    if status_filter:
        stmt = stmt.where(AgentTask.status == status_filter)
    rows = list(db.scalars(stmt).all())

    if not rows:
        print("No matching task rows found.")
        return 0

    print(f"Showing {len(rows)} task record(s) (queries and outputs redacted):")
    for task in rows:
        print(
            f"  id={task.id} status={task.status} attempts={task.attempt_count} "
            f"has_owner={task.owner_id is not None} "
            f"celery_id={task.celery_task_id or 'none'} "
            f"created_at={_fmt_dt(task.created_at)} "
            f"updated_at={_fmt_dt(task.updated_at)}"
        )
    return 0


def _dry_run_recover(
    db: Any,
    *,
    queued_timeout_s: float,
    running_timeout_s: float,
    now: datetime,
    limit: int = 100,
) -> int:
    stale = find_stale_tasks(
        db,
        queued_timeout_s=queued_timeout_s,
        running_timeout_s=running_timeout_s,
        now=now,
        limit=limit,
    )
    stale_queued = stale["stale_queued"]
    stale_running = stale["stale_running"]

    print(
        f"Dry-run stale-task scan (queued_timeout_s={queued_timeout_s}, "
        f"running_timeout_s={running_timeout_s}):"
    )
    print(f"  Stale queued candidates (manual review): {len(stale_queued)}")
    for task in stale_queued:
        print(
            f"    id={task.id} status=queued attempts={task.attempt_count} "
            f"has_owner={task.owner_id is not None} "
            f"celery_id={task.celery_task_id or 'none'} "
            f"updated_at={_fmt_dt(task.updated_at)} "
            f"eligibility=manual_review_only reason=no_broker_outbox_confirmation"
        )

    print(f"  Stale running (excluded from auto-recovery): {len(stale_running)}")
    for task in stale_running:
        print(
            f"    id={task.id} status=running attempts={task.attempt_count} "
            f"has_owner={task.owner_id is not None} "
            f"celery_id={task.celery_task_id or 'none'} "
            f"started_at={_fmt_dt(task.started_at)} "
            f"eligibility=ineligible reason=worker_liveness_uncertain_no_heartbeat"
        )

    print(
        "Excluded statuses (never auto-retried): "
        + ", ".join(sorted(EXCLUDED_FROM_RECOVERY))
    )
    print(
        "Dry run complete. No database rows or Redis queues were modified. "
        "Note: automatic execution recovery is intentionally deferred until "
        "worker heartbeat/lease and outbox columns are added."
    )
    return 0


def main(
    argv: list[str] | None = None,
    *,
    session_factory: Callable[[], Any] | None = None,
    now: datetime | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only AgentOS background task inspection and dry-run stale-task scanner."
    )
    parser.add_argument(
        "--dry-run-recover",
        action="store_true",
        help="Run read-only stale-task analysis without modifying PostgreSQL or Redis.",
    )
    parser.add_argument(
        "--status",
        choices=sorted(VALID_TASK_STATUSES),
        default=None,
        help="Filter inspected tasks by lifecycle status.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Maximum task rows to display during inspection (default: 25, max: 200).",
    )
    parser.add_argument(
        "--queued-timeout",
        type=float,
        default=DEFAULT_STALE_QUEUED_TIMEOUT_S,
        help=f"Seconds before a queued task is flagged stale (default: {DEFAULT_STALE_QUEUED_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--running-timeout",
        type=float,
        default=DEFAULT_STALE_RUNNING_TIMEOUT_S,
        help=f"Seconds before a running task is flagged stale (default: {DEFAULT_STALE_RUNNING_TIMEOUT_S}).",
    )
    args = parser.parse_args(argv)

    active_factory = session_factory or get_session_factory()
    cutoff_now = now or datetime.now(timezone.utc)
    db: Any | None = None

    try:
        db = active_factory()
        if args.dry_run_recover:
            return _dry_run_recover(
                db,
                queued_timeout_s=args.queued_timeout,
                running_timeout_s=args.running_timeout,
                now=cutoff_now,
                limit=max(1, min(args.limit, 500)),
            )
        return _inspect_tasks(db, status_filter=args.status, limit=args.limit)
    except DatabaseConfigurationError:
        print(
            "Database configuration error. Verify DATABASE_URL is configured.",
            file=sys.stderr,
        )
        return 1
    except SQLAlchemyError as exc:
        print(
            f"Database error while inspecting tasks ({type(exc).__name__}).",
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
