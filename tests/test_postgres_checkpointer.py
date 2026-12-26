"""Offline unit and integration tests for Phase 8.4 PostgreSQL checkpointing."""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from backend.api.approvals import (
    get_authorized_approver,
    get_workflow_checkpointer,
)
from backend.database.checkpointer import (
    CHECKPOINT_TABLES,
    CheckpointerUnavailableError,
    PostgresCheckpointerManager,
    close_checkpointer,
    get_active_checkpointer,
    init_checkpointer,
    normalize_psycopg_conninfo,
    reset_checkpointer_state,
    set_active_checkpointer,
)
from backend.main import app


class TestPostgresCheckpointerNormalization(unittest.TestCase):
    def test_converts_sqlalchemy_psycopg_url_to_psycopg_uri(self) -> None:
        self.assertEqual(
            normalize_psycopg_conninfo(
                "postgresql+psycopg://user:secret@localhost:5432/agentos_db"
            ),
            "postgresql://user:secret@localhost:5432/agentos_db",
        )
        self.assertEqual(
            normalize_psycopg_conninfo("postgres://user:secret@localhost:5432/agentos_db"),
            "postgresql://user:secret@localhost:5432/agentos_db",
        )
        self.assertEqual(
            normalize_psycopg_conninfo(
                "postgresql://user:secret@localhost:5432/agentos_db"
            ),
            "postgresql://user:secret@localhost:5432/agentos_db",
        )

    def test_rejects_non_postgres_url_without_leaking_credentials(self) -> None:
        secret = "SUPER_SECRET_PASSWORD_123"
        with self.assertRaises(CheckpointerUnavailableError) as ctx:
            normalize_psycopg_conninfo(f"sqlite:///tmp/{secret}.db")
        self.assertNotIn(secret, str(ctx.exception))


class TestPostgresCheckpointerManager(unittest.TestCase):
    def tearDown(self) -> None:
        reset_checkpointer_state()

    def test_open_idempotent_no_auto_setup_and_close(self) -> None:
        fake_pool = MagicMock()
        fake_saver = MagicMock()
        pool_factory = MagicMock(return_value=fake_pool)
        saver_factory = MagicMock(return_value=fake_saver)

        manager = PostgresCheckpointerManager(
            database_url="postgresql+psycopg://u:pw@localhost:5432/agentos_db",
            min_size=1,
            max_size=3,
            timeout=5.0,
            pool_factory=pool_factory,
            saver_factory=saver_factory,
        )
        first = manager.open()
        second = manager.open()

        self.assertIs(first, fake_saver)
        self.assertIs(second, fake_saver)
        pool_factory.assert_called_once()
        _, kwargs = pool_factory.call_args
        self.assertEqual(kwargs["conninfo"], "postgresql://u:pw@localhost:5432/agentos_db")
        self.assertEqual(kwargs["min_size"], 1)
        self.assertEqual(kwargs["max_size"], 3)
        self.assertFalse(kwargs["open"])
        self.assertEqual(
            kwargs["kwargs"],
            {
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
        fake_pool.open.assert_called_once_with(wait=True, timeout=5.0)
        saver_factory.assert_called_once_with(fake_pool)
        fake_saver.setup.assert_not_called()

        manager.close()
        fake_pool.close.assert_called_once()
        self.assertFalse(manager.is_open)
        self.assertIsNone(manager.get_checkpointer())

    def test_init_failure_does_not_leak_secret_in_error_or_logs(self) -> None:
        secret = "TOP_SECRET_DB_PASSWORD_XYZ"

        def failing_pool_factory(**_kwargs):
            raise RuntimeError(f"connection failed for postgresql://u:{secret}@host/db")

        manager = PostgresCheckpointerManager(
            database_url=f"postgresql+psycopg://u:{secret}@host/db",
            pool_factory=failing_pool_factory,
        )
        with self.assertLogs("backend.database.checkpointer", level=logging.WARNING) as cm:
            with self.assertRaises(CheckpointerUnavailableError) as ctx:
                manager.open()

        self.assertNotIn(secret, str(ctx.exception))
        for record in cm.output:
            self.assertNotIn(secret, record)

    def test_inspect_and_setup_schema_explicit_only(self) -> None:
        fake_cursor = MagicMock()
        fake_cursor.fetchall.side_effect = [
            [{"table_name": "conversations"}, {"table_name": "approval_requests"}],
            [{"table_name": "conversations"}, {"table_name": "approval_requests"}],
            [{"table_name": t} for t in CHECKPOINT_TABLES]
            + [{"table_name": "conversations"}],
        ]
        fake_conn = MagicMock()
        fake_conn.cursor.return_value.__enter__.return_value = fake_cursor
        fake_pool = MagicMock()
        fake_pool.connection.return_value.__enter__.return_value = fake_conn
        fake_saver = MagicMock()

        manager = PostgresCheckpointerManager(
            database_url="postgresql+psycopg://u:pw@localhost:5432/agentos_db",
            pool_factory=MagicMock(return_value=fake_pool),
            saver_factory=MagicMock(return_value=fake_saver),
        )
        manager.open()
        fake_saver.setup.assert_not_called()

        status = manager.inspect_existing_tables()
        self.assertEqual(status["existing_checkpoint_tables"], [])
        self.assertEqual(status["missing_checkpoint_tables"], sorted(CHECKPOINT_TABLES))
        self.assertEqual(
            status["existing_agentos_tables"],
            ["approval_requests", "conversations"],
        )

        result = manager.setup_schema()
        fake_saver.setup.assert_called_once()
        self.assertEqual(
            result["after"]["existing_checkpoint_tables"],
            sorted(CHECKPOINT_TABLES),
        )
        manager.close()


class TestCheckpointerDependencyAndLifespan(unittest.TestCase):
    def tearDown(self) -> None:
        reset_checkpointer_state()

    def test_dependency_returns_configured_instance(self) -> None:
        self.assertIsNone(get_workflow_checkpointer())
        sentinel = object()
        set_active_checkpointer(sentinel)
        self.assertIs(get_active_checkpointer(), sentinel)
        self.assertIs(get_workflow_checkpointer(), sentinel)

    def test_disabled_env_returns_none(self) -> None:
        with patch.dict("os.environ", {"CHECKPOINTER_ENABLED": "false"}):
            self.assertIsNone(init_checkpointer())
        self.assertIsNone(get_workflow_checkpointer())

    def test_fastapi_lifespan_initializes_and_closes_checkpointer(self) -> None:
        sentinel = object()
        with patch("backend.main.init_checkpointer", return_value=sentinel) as mock_init:
            with patch("backend.main.close_checkpointer") as mock_close:
                with TestClient(app) as client:
                    resp = client.get("/health")
                    self.assertEqual(resp.status_code, 200)
                mock_init.assert_called_once()
                mock_close.assert_called_once()

    def test_initial_execution_and_resume_share_exact_same_instance_and_thread(self) -> None:
        shared = MagicMock()
        set_active_checkpointer(shared)

        captured_run: dict = {}
        captured_resume: dict = {}

        def fake_run_workflow(**kwargs):
            captured_run.update(kwargs)
            return {
                "user_query": kwargs["query"],
                "status": "awaiting_approval",
                "plan": [],
                "research_result": "",
                "analysis_result": {},
                "writer_result": {},
                "sources": [],
                "retrieved_memories": [],
                "memory_warning": None,
                "task_id": kwargs["task_id"],
                "approval_id": "appr-1",
                "approval_status": "pending",
            }

        def fake_resume_workflow(**kwargs):
            captured_resume.update(kwargs)
            return {"status": "completed", "memory_saved": True}

        fake_record = MagicMock(
            id="appr-1",
            task_id="task-xyz",
            approval_step="final_output_review",
            conversation_id=None,
            action_type="finalize_output",
            action_summary="Finalize",
            action_payload={"proposed_output": "ok"},
            requested_by_agent="supervisor",
            status="approved",
            decision_note="LGTM",
            decided_by="alice",
            expires_at="2026-12-24T00:00:00+00:00",
            created_at="2026-12-23T00:00:00+00:00",
            decided_at="2026-12-23T00:05:00+00:00",
        )

        with patch("backend.main.init_checkpointer"), patch("backend.main.close_checkpointer"):
            with patch("backend.api.supervisor.run_supervisor_workflow", side_effect=fake_run_workflow):
                with patch("backend.api.approvals.get_approval_for_owner", return_value=fake_record):
                    with patch("backend.api.approvals.submit_approval_decision", return_value=fake_record):
                        with patch(
                            "backend.api.approvals.resume_supervisor_workflow",
                            side_effect=fake_resume_workflow,
                        ):
                            from backend.api.auth import get_current_user
                            from backend.database.session import get_db

                            app.dependency_overrides[get_db] = lambda: (yield MagicMock())
                            app.dependency_overrides[get_current_user] = lambda: MagicMock(
                                id="00000000-0000-0000-0000-000000000001",
                                role="approver",
                                is_active=True,
                            )
                            app.dependency_overrides[get_authorized_approver] = lambda: "test-approver"
                            try:
                                with TestClient(app) as client:
                                    r1 = client.post(
                                        "/api/agents/supervisor",
                                        json={"query": "Test HITL", "require_approval": True},
                                    )
                                    self.assertEqual(r1.status_code, 202)
                                    r2 = client.post(
                                        "/api/approvals/appr-1/decision",
                                        json={"decision": "approved", "decided_by": "alice"},
                                    )
                                    self.assertEqual(r2.status_code, 200)
                                    self.assertEqual(r2.json()["workflow_status"], "completed")
                            finally:
                                app.dependency_overrides.clear()

        self.assertIs(captured_run["checkpointer"], shared)
        self.assertIs(captured_resume["checkpointer"], shared)
        self.assertEqual(captured_resume["task_id"], "task-xyz")
        self.assertTrue(captured_run["task_id"])

    def test_setup_checkpoints_script_imports_backend_directly(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "setup_checkpoints.py"
        result = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--dry-run", result.stdout)
        self.assertIn("--apply", result.stdout)
