"""Phase 8.5 — Real PostgreSQL durable HITL restart-and-resume integration test.

Proves that a Supervisor workflow paused at LangGraph `interrupt()` survives a
simulated process restart (pool + checkpointer closed and recreated from scratch)
and resumes from PostgreSQL checkpoints for BOTH approved and rejected decisions.

Safety guarantees:
- Uses real PostgreSQL (`PostgresSaver` + `approval_requests` + `agent_tasks`).
- Uses ONLY deterministic fake/mocked LLM models (ZERO live LLM API calls).
- Never modifies `.env`, `.env.example`, `spec.md`, or existing records.
- Cleans up ONLY rows created by each test, scoped strictly by its unique `task_id`.
- Skips cleanly if PostgreSQL is unreachable or checkpoint tables are missing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

from dotenv import dotenv_values
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from sqlalchemy import func, select, text
from sqlalchemy.orm import sessionmaker

from backend.api.approvals import (
    get_authorized_approver,
    get_optional_approval_memory_service,
)
from backend.api.supervisor import get_optional_memory_service, get_supervisor_model
from backend.database.checkpointer import (
    CHECKPOINT_TABLES,
    CheckpointerUnavailableError,
    PostgresCheckpointerManager,
    reset_checkpointer_state,
    set_active_checkpointer,
)
from backend.database.config import DatabaseConfigurationError
from backend.database.session import create_db_engine, get_db
from backend.main import app
from backend.models.database_models import AgentTask, ApprovalRequest


class _SequentialFakeModel:
    """Deterministic fake chat model with zero network/API calls."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.call_count = 0

    def bind_tools(self, _tools):
        return self

    def invoke(self, _messages):
        self.call_count += 1
        return self._responses.pop(0)


class _SpyMemoryService:
    """In-memory spy verifying when semantic memory is saved."""

    def __init__(self) -> None:
        self.saved: list[str] = []

    def search_memories(self, query: str, top_k: int = 3, conversation_id: str | None = None):
        return []

    def add_memory(
        self,
        content: str,
        conversation_id: str | None = None,
        source_type: str = "manual",
    ):
        self.saved.append(content)
        return {"id": f"mem-{len(self.saved)}", "content": content, "created": True}


def _build_fake_pipeline_model(report_text: str) -> _SequentialFakeModel:
    return _SequentialFakeModel(
        [
            AIMessage(content="Deterministic research findings for Phase 8.5."),
            AIMessage(content=json.dumps({"summary": "Deterministic analysis summary."})),
            AIMessage(content=report_text),
            AIMessage(
                content=json.dumps(
                    {
                        "approved": True,
                        "feedback": "Verified by fake reviewer.",
                        "issues": [],
                        "revised_draft": None,
                    }
                )
            ),
        ]
    )


def _read_database_url_without_polluting_env() -> str | None:
    """Read DATABASE_URL from OS env or .env file without mutating os.environ."""
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url and "YOUR_PASSWORD" not in env_url:
        return env_url
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return None
    values = dotenv_values(env_path)
    raw = str(values.get("DATABASE_URL") or "").strip()
    if not raw or "YOUR_PASSWORD" in raw:
        return None
    return raw


def _count_checkpoints_for_thread(manager: PostgresCheckpointerManager, thread_id: str) -> int:
    assert manager._pool is not None
    with manager._pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS cnt FROM checkpoints WHERE thread_id = %s",
                (thread_id,),
            )
            row = cur.fetchone()
    return int(row["cnt"] if isinstance(row, dict) else row[0])


def _cleanup_test_task(database_url: str, session_factory: sessionmaker, task_id: str) -> None:
    """Delete ONLY PostgreSQL records belonging to this test's unique task_id."""
    manager = PostgresCheckpointerManager(database_url=database_url, min_size=1, max_size=1)
    try:
        manager.open()
        assert manager._pool is not None
        with manager._pool.connection() as conn:
            with conn.cursor() as cur:
                for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    cur.execute(
                        f"DELETE FROM {table} WHERE thread_id = %s",
                        (task_id,),
                    )
    finally:
        manager.close()

    session = session_factory()
    try:
        session.execute(
            text("DELETE FROM approval_requests WHERE task_id = :tid"),
            {"tid": task_id},
        )
        session.execute(
            text("DELETE FROM agent_tasks WHERE id = :tid"),
            {"tid": task_id},
        )
        session.commit()
    finally:
        session.close()


class TestHITLPostgresRestartIntegration(unittest.TestCase):
    """End-to-end HITL pause -> simulated restart -> resume against real PostgreSQL."""

    database_url: str = ""
    engine = None
    SessionLocal: sessionmaker | None = None

    @classmethod
    def setUpClass(cls) -> None:
        url = _read_database_url_without_polluting_env()
        if not url:
            raise unittest.SkipTest("PostgreSQL DATABASE_URL is not configured.")
        probe = PostgresCheckpointerManager(database_url=url, min_size=1, max_size=1)
        try:
            probe.open()
            status = probe.inspect_existing_tables()
            missing = set(CHECKPOINT_TABLES) - set(status["existing_checkpoint_tables"])
            if missing:
                raise unittest.SkipTest(
                    f"Checkpoint tables missing: {sorted(missing)}"
                )
        except (CheckpointerUnavailableError, DatabaseConfigurationError) as exc:
            raise unittest.SkipTest(f"PostgreSQL unavailable: {exc}")
        finally:
            probe.close()

        cls.database_url = url
        cls.engine = create_db_engine(url)
        with cls.engine.connect() as conn:
            col_exists = conn.execute(
                text(
                    """
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'agent_tasks'
                      AND column_name = 'celery_task_id'
                    """
                )
            ).first()
        if col_exists is None:
            cls.engine.dispose()
            cls.engine = None
            raise unittest.SkipTest(
                "Pending Alembic migration 0003_task_execution_metadata on PostgreSQL."
            )
        cls.SessionLocal = sessionmaker(
            bind=cls.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.engine is not None:
            cls.engine.dispose()
            cls.engine = None
        cls.SessionLocal = None

    def setUp(self) -> None:
        self._created_task_ids: list[str] = []
        reset_checkpointer_state()
        app.dependency_overrides.clear()

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        reset_checkpointer_state()
        assert self.SessionLocal is not None
        for tid in self._created_task_ids:
            _cleanup_test_task(self.database_url, self.SessionLocal, tid)

    def _override_get_db(self):
        assert self.SessionLocal is not None
        session = self.SessionLocal()
        try:
            yield session
        finally:
            session.close()

    def _run_pause_restart_resume(self, *, decision: str, report_text: str) -> None:
        assert self.SessionLocal is not None
        memory_spy = _SpyMemoryService()
        fake_model = _build_fake_pipeline_model(report_text)

        app.dependency_overrides[get_db] = self._override_get_db
        app.dependency_overrides[get_authorized_approver] = lambda: "test-approver"
        app.dependency_overrides[get_supervisor_model] = lambda: fake_model
        app.dependency_overrides[get_optional_memory_service] = lambda: memory_spy
        app.dependency_overrides[get_optional_approval_memory_service] = lambda: memory_spy

        # --- Phase 1: Initial process with Checkpointer Manager #1 ---
        manager_1 = PostgresCheckpointerManager(
            database_url=self.database_url, min_size=1, max_size=2
        )
        saver_1 = manager_1.open()
        set_active_checkpointer(saver_1)

        with TestClient(app) as client:
            pause_resp = client.post(
                "/api/agents/supervisor",
                json={
                    "query": f"Phase 8.5 restart test ({decision})",
                    "require_approval": True,
                },
            )

        self.assertEqual(pause_resp.status_code, 202, msg=pause_resp.text)
        body = pause_resp.json()
        task_id = body["task_id"]
        approval_id = body["approval_id"]
        self._created_task_ids.append(task_id)

        self.assertEqual(body["status"], "awaiting_approval")
        self.assertEqual(body["approval_status"], "pending")
        self.assertEqual(body["final_output"], "")
        self.assertFalse(body["memory_saved"])
        self.assertEqual(len(memory_spy.saved), 0)
        self.assertEqual(fake_model.call_count, 4)

        # Verify PostgreSQL checkpoint exists for thread_id == task_id
        ckpt_count = _count_checkpoints_for_thread(manager_1, task_id)
        self.assertGreater(ckpt_count, 0)

        # Verify PostgreSQL approval row is pending and parent AgentTask exists
        db = self.SessionLocal()
        try:
            task_row = db.get(AgentTask, task_id)
            self.assertIsNotNone(task_row)
            approval_row = db.get(ApprovalRequest, approval_id)
            self.assertIsNotNone(approval_row)
            self.assertEqual(approval_row.status, "pending")
            self.assertEqual(approval_row.task_id, task_id)
        finally:
            db.close()

        # --- Phase 2: Simulate process restart ---
        old_saver_id = id(saver_1)
        manager_1.close()
        reset_checkpointer_state()
        self.assertFalse(manager_1.is_open)

        # Create a brand-new checkpointer manager & pool pointing at the same DB
        manager_2 = PostgresCheckpointerManager(
            database_url=self.database_url, min_size=1, max_size=2
        )
        saver_2 = manager_2.open()
        self.assertNotEqual(id(saver_2), old_saver_id)
        set_active_checkpointer(saver_2)

        # --- Phase 3: Submit decision & resume via fresh checkpointer ---
        try:
            with TestClient(app) as client:
                decision_resp = client.post(
                    f"/api/approvals/{approval_id}/decision",
                    json={
                        "decision": decision,
                        "decision_note": f"Phase 8.5 {decision} decision",
                        "decided_by": "phase-8.5-test",
                    },
                )
        finally:
            manager_2.close()

        self.assertEqual(decision_resp.status_code, 200, msg=decision_resp.text)
        decided = decision_resp.json()
        self.assertEqual(decided["status"], decision)

        # Workflow MUST NOT have re-invoked the 4 specialist LLM calls on resume
        self.assertEqual(fake_model.call_count, 4)

        # Verify only ONE approval row exists for this task_id
        db = self.SessionLocal()
        try:
            total_approvals = db.scalar(
                select(func.count(ApprovalRequest.id)).where(
                    ApprovalRequest.task_id == task_id
                )
            )
            self.assertEqual(total_approvals, 1)
            refreshed = db.get(ApprovalRequest, approval_id)
            self.assertIsNotNone(refreshed)
            self.assertEqual(refreshed.status, decision)
        finally:
            db.close()

        if decision == "approved":
            self.assertEqual(decided["workflow_status"], "completed")
            # Without conversation_id, save_workflow_memory intentionally skips saving
            self.assertEqual(len(memory_spy.saved), 0)
        else:
            self.assertEqual(decided["workflow_status"], "rejected")
            self.assertEqual(len(memory_spy.saved), 0)

    def test_approved_workflow_survives_simulated_restart_and_resumes(self) -> None:
        self._run_pause_restart_resume(
            decision="approved",
            report_text="# Approved Report\n\nDurable restart verified.",
        )

    def test_rejected_workflow_survives_simulated_restart_and_terminates_safely(self) -> None:
        self._run_pause_restart_resume(
            decision="rejected",
            report_text="# Rejected Report\n\nMust not be saved or approved.",
        )
