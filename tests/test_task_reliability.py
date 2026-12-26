"""Offline tests for Phase 9.6.7 task reliability and failure recovery."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from celery.exceptions import SoftTimeLimitExceeded
from fastapi.testclient import TestClient
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.orm import sessionmaker

from backend.api.auth import get_current_user
from backend.api.approvals import get_authorized_approver
from backend.api.tasks import (
    RESUME_BROKER_UNAVAILABLE_MESSAGE,
    get_supervisor_resume_publisher,
)
from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.models.database_models import AgentTask, ApprovalRequest, User
from backend.services.approval_service import create_approval_request
from backend.services.auth_service import hash_password
from backend.services.task_service import (
    InvalidTaskIdError,
    TaskNotFoundError,
    TaskTransitionConflictError,
    claim_queued_task,
    create_task,
    find_stale_tasks,
    get_task,
    mark_awaiting_approval,
    mark_completed,
    mark_running,
)
from backend.tasks.supervisor_tasks import (
    RETRY_BASE_DELAY_S,
    RETRY_MAX_DELAY_S,
    _safe_mark_failed,
    compute_retry_backoff_s,
    execute_supervisor_background_task,
    is_transient_infra_error,
    resume_supervisor_task,
    run_supervisor_task,
)


class TestTaskReliabilityAndRecovery(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_reliability.db"
        self.engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

        def override_get_db():
            session = self.SessionLocal()
            try:
                yield session
            finally:
                session.close()

        db = self.SessionLocal()
        try:
            self.user = User(
                email="reliability@example.com",
                password_hash=hash_password("Pass!12345"),
                role="approver",
                is_active=True,
            )
            db.add(self.user)
            db.commit()
            db.refresh(self.user)
        finally:
            db.close()

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_current_user] = lambda: self.user
        app.dependency_overrides[get_authorized_approver] = lambda: "test-approver"
        self._cp_patches = [
            patch("backend.main.init_checkpointer"),
            patch("backend.main.close_checkpointer"),
        ]
        for p in self._cp_patches:
            p.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        for p in self._cp_patches:
            p.stop()
        app.dependency_overrides.clear()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def test_transient_vs_permanent_error_classification_and_backoff(self) -> None:
        # Clearly transient infrastructure errors
        self.assertTrue(is_transient_infra_error(OperationalError("SELECT 1", {}, Exception("db down"))))
        self.assertTrue(is_transient_infra_error(InterfaceError("SELECT 1", {}, Exception("conn lost"))))
        self.assertTrue(is_transient_infra_error(ConnectionError("redis down")))
        self.assertTrue(is_transient_infra_error(TimeoutError("timed out")))

        # Permanent / non-retryable errors
        self.assertFalse(is_transient_infra_error(InvalidTaskIdError("bad uuid")))
        self.assertFalse(is_transient_infra_error(TaskNotFoundError("missing")))
        self.assertFalse(is_transient_infra_error(TaskTransitionConflictError("conflict")))
        self.assertFalse(is_transient_infra_error(ValueError("bad input")))
        self.assertFalse(is_transient_infra_error(RuntimeError("workflow crash")))
        self.assertFalse(is_transient_infra_error(SoftTimeLimitExceeded()))

        # Bounded exponential backoff
        self.assertEqual(compute_retry_backoff_s(0), RETRY_BASE_DELAY_S)
        self.assertEqual(compute_retry_backoff_s(1), RETRY_BASE_DELAY_S * 2)
        self.assertEqual(compute_retry_backoff_s(2), RETRY_BASE_DELAY_S * 4)
        self.assertEqual(compute_retry_backoff_s(10), RETRY_MAX_DELAY_S)
        self.assertEqual(compute_retry_backoff_s(-1), RETRY_BASE_DELAY_S)

        # Blind automatic Celery retries remain intentionally disabled
        self.assertEqual(run_supervisor_task.autoretry_for, ())
        self.assertEqual(resume_supervisor_task.autoretry_for, ())

    def test_find_stale_tasks_is_read_only_and_ignores_awaiting_approval(self) -> None:
        now = datetime.now(timezone.utc)
        old_time = now - timedelta(minutes=20)
        fresh_time = now - timedelta(seconds=30)

        db = self.SessionLocal()
        try:
            t_stale_q = create_task(db, user_query="Stale queued", status="queued")
            t_fresh_q = create_task(db, user_query="Fresh queued", status="queued")
            t_stale_r = create_task(db, user_query="Stale running", status="queued")
            mark_running(db, t_stale_r.id)
            t_fresh_r = create_task(db, user_query="Fresh running", status="queued")
            mark_running(db, t_fresh_r.id)
            t_waiting = create_task(db, user_query="Waiting human", status="queued")
            mark_running(db, t_waiting.id)
            mark_awaiting_approval(db, t_waiting.id)
            t_done = create_task(db, user_query="Completed", status="queued")
            mark_running(db, t_done.id)
            mark_completed(db, t_done.id, final_output="OK")

            db.get(AgentTask, t_stale_q.id).updated_at = old_time
            db.get(AgentTask, t_fresh_q.id).updated_at = fresh_time
            db.get(AgentTask, t_stale_r.id).started_at = old_time
            db.get(AgentTask, t_fresh_r.id).started_at = fresh_time
            db.get(AgentTask, t_waiting.id).updated_at = old_time
            db.get(AgentTask, t_waiting.id).started_at = old_time
            db.commit()

            stale = find_stale_tasks(
                db,
                queued_timeout_s=300.0,
                running_timeout_s=600.0,
                now=now,
            )
            self.assertEqual([t.id for t in stale["stale_queued"]], [t_stale_q.id])
            self.assertEqual([t.id for t in stale["stale_running"]], [t_stale_r.id])

            # Read-only guarantee: statuses remain untouched.
            self.assertEqual(get_task(db, t_stale_q.id).status, "queued")
            self.assertEqual(get_task(db, t_stale_r.id).status, "running")
            self.assertEqual(get_task(db, t_waiting.id).status, "awaiting_approval")
            self.assertEqual(get_task(db, t_done.id).status, "completed")
        finally:
            db.close()

    def test_safe_mark_failed_rolls_back_and_survives_db_failure(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="DB failure", status="queued")
            claim_queued_task(db, task.id)
            task_id = task.id
        finally:
            db.close()

        class _BrokenSession:
            def __init__(self) -> None:
                self.rolled_back = False

            def rollback(self) -> None:
                self.rolled_back = True

            def execute(self, *_args, **_kwargs):
                raise OperationalError("UPDATE", {}, Exception("db unavailable"))

        broken = _BrokenSession()
        # Must swallow secondary DB error cleanly without raising.
        _safe_mark_failed(
            broken,
            task_id,
            error_message="boom",
            log_prefix="run_supervisor",
        )
        self.assertTrue(broken.rolled_back)

        # Original row remains intact in real DB.
        db = self.SessionLocal()
        try:
            self.assertEqual(get_task(db, task_id).status, "running")
        finally:
            db.close()

    def test_worker_db_rollback_on_workflow_exception(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Explode after DB error", status="queued")
            task_id = task.id
        finally:
            db.close()

        rollbacks = 0

        def _session_factory():
            sess = self.SessionLocal()
            real_rollback = sess.rollback

            def _tracked_rollback():
                nonlocal rollbacks
                rollbacks += 1
                return real_rollback()

            sess.rollback = _tracked_rollback  # type: ignore[method-assign]
            return sess

        result = execute_supervisor_background_task(
            task_id,
            session_factory=_session_factory,
            workflow_runner=lambda **_kw: (_ for _ in ()).throw(
                OperationalError("SELECT 1", {}, Exception("transient db drop"))
            ),
        )
        self.assertEqual(result["status"], "failed")
        self.assertGreaterEqual(rollbacks, 1)

        db = self.SessionLocal()
        try:
            stored = get_task(db, task_id)
            self.assertEqual(stored.status, "failed")
            self.assertIn("OperationalError", stored.error_message or "")
        finally:
            db.close()

    def test_approval_decision_remains_persisted_when_resume_broker_fails(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(
                db, user_query="Broker outage", owner_id=self.user.id, status="queued"
            )
            mark_running(db, task.id)
            mark_awaiting_approval(db, task.id)
            approval = create_approval_request(
                db,
                task_id=task.id,
                action_type="finalize_output",
                action_summary="Approve output",
                requested_by_agent="supervisor",
                approval_step="broker_outage_step",
            )
            task_id, approval_id = task.id, approval.id
        finally:
            db.close()

        def failing_publisher(**_kwargs):
            raise ConnectionError("redis unreachable")

        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: failing_publisher
        resp = self.client.post(
            f"/api/tasks/{task_id}/decision",
            json={"decision": "approved", "approval_id": approval_id},
        )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["detail"], RESUME_BROKER_UNAVAILABLE_MESSAGE)

        # Critical reliability invariant: approval is persisted and task stays awaiting_approval.
        db = self.SessionLocal()
        try:
            stored_approval = db.get(ApprovalRequest, approval_id)
            stored_task = get_task(db, task_id)
            self.assertEqual(stored_approval.status, "approved")
            self.assertEqual(stored_task.status, "awaiting_approval")
            self.assertIsNone(stored_task.completed_at)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
