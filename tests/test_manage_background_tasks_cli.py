"""Isolated offline unit tests for scripts/manage_background_tasks.py."""

from __future__ import annotations

import contextlib
import io
from datetime import datetime, timedelta, timezone
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.models.database_models import AgentTask, Base
from scripts import manage_background_tasks


class TestManageBackgroundTasksCli(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)

        old = self.now - timedelta(hours=2)
        with self.Session() as db:
            db.add_all(
                [
                    AgentTask(
                        id="00000000-0000-0000-0000-000000000001",
                        user_query="SENSITIVE_QUERY_QUEUED",
                        status="queued",
                        attempt_count=0,
                        created_at=old,
                        updated_at=old,
                    ),
                    AgentTask(
                        id="00000000-0000-0000-0000-000000000002",
                        user_query="SENSITIVE_QUERY_RUNNING",
                        status="running",
                        attempt_count=1,
                        created_at=old,
                        updated_at=old,
                        started_at=old,
                    ),
                    AgentTask(
                        id="00000000-0000-0000-0000-000000000003",
                        user_query="SENSITIVE_QUERY_REJECTED",
                        status="rejected",
                        attempt_count=1,
                        created_at=old,
                        updated_at=old,
                    ),
                    AgentTask(
                        id="00000000-0000-0000-0000-000000000004",
                        user_query="SENSITIVE_QUERY_AWAITING",
                        status="awaiting_approval",
                        attempt_count=1,
                        created_at=old,
                        updated_at=old,
                    ),
                    AgentTask(
                        id="00000000-0000-0000-0000-000000000005",
                        user_query="SENSITIVE_QUERY_COMPLETED",
                        status="completed",
                        attempt_count=1,
                        final_output="SECRET_OUTPUT",
                        created_at=old,
                        updated_at=old,
                        completed_at=old,
                    ),
                ]
            )
            db.commit()

    def tearDown(self) -> None:
        self.engine.dispose()

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = manage_background_tasks.main(
                argv,
                session_factory=self.Session,
                now=self.now,
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def test_inspect_lists_safe_metadata_and_redacts_queries_and_outputs(self) -> None:
        code, out, err = self._run([])
        self.assertEqual(code, 0, err)
        self.assertIn("Total tasks: 5", out)
        self.assertIn("00000000-0000-0000-0000-000000000001", out)
        self.assertNotIn("SENSITIVE_QUERY", out)
        self.assertNotIn("SECRET_OUTPUT", out)

    def test_inspect_filters_by_status(self) -> None:
        code, out, _ = self._run(["--status", "rejected"])
        self.assertEqual(code, 0)
        self.assertIn("00000000-0000-0000-0000-000000000003", out)
        self.assertNotIn("00000000-0000-0000-0000-000000000001", out)

    def test_dry_run_recover_flags_stale_without_mutating_or_including_excluded_states(self) -> None:
        code, out, err = self._run(
            ["--dry-run-recover", "--queued-timeout", "60", "--running-timeout", "60"]
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Stale queued candidates (manual review): 1", out)
        self.assertIn("00000000-0000-0000-0000-000000000001", out)
        self.assertIn("Stale running (excluded from auto-recovery): 1", out)
        self.assertIn("00000000-0000-0000-0000-000000000002", out)
        self.assertNotIn("00000000-0000-0000-0000-000000000003", out)
        self.assertNotIn("00000000-0000-0000-0000-000000000004", out)
        self.assertNotIn("SENSITIVE_QUERY", out)
        self.assertIn("No database rows or Redis queues were modified", out)

        # Verify rows were NOT modified
        with self.Session() as db:
            queued = db.get(AgentTask, "00000000-0000-0000-0000-000000000001")
            self.assertEqual(queued.status, "queued")
            self.assertEqual(queued.attempt_count, 0)


if __name__ == "__main__":
    unittest.main()
