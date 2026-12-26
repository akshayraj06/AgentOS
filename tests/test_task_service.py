"""Offline tests for Phase 9.3 AgentTask lifecycle and atomic state transitions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

from sqlalchemy.orm import sessionmaker

from backend.database.session import Base, create_db_engine
from backend.models.database_models import AgentTask
from backend.services.task_service import (
    InvalidTaskIdError,
    InvalidTaskStatusError,
    TaskNotFoundError,
    TaskTransitionConflictError,
    claim_queued_task,
    create_task,
    get_task,
    list_tasks,
    mark_awaiting_approval,
    mark_cancelled,
    mark_completed,
    mark_failed,
    mark_queued,
    mark_rejected,
    mark_running,
)


class TestAgentTaskLifecycleService(unittest.TestCase):
    """Test task CRUD, state transitions, secret redaction, and atomic claims."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_tasks.db"
        self.engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def tearDown(self) -> None:
        self.engine.dispose()
        self._tmpdir.cleanup()

    def test_create_get_and_list_tasks(self) -> None:
        db = self.SessionLocal()
        try:
            t1 = create_task(db, user_query="Task one", status="pending")
            t2 = create_task(
                db,
                user_query="Task two",
                status="queued",
                celery_task_id="celery-123",
            )
            fetched = get_task(db, t1.id)
            self.assertEqual(fetched.user_query, "Task one")
            self.assertEqual(fetched.status, "pending")
            self.assertEqual(fetched.attempt_count, 0)
            self.assertIsNone(fetched.started_at)
            self.assertIsNone(fetched.completed_at)

            items, total = list_tasks(db, skip=0, limit=10)
            self.assertEqual(total, 2)
            self.assertEqual({item.id for item in items}, {t1.id, t2.id})

            queued_items, queued_total = list_tasks(db, status="queued")
            self.assertEqual(queued_total, 1)
            self.assertEqual(queued_items[0].id, t2.id)
            self.assertEqual(queued_items[0].celery_task_id, "celery-123")
        finally:
            db.close()

    def test_invalid_ids_and_statuses_rejected(self) -> None:
        db = self.SessionLocal()
        try:
            with self.assertRaises(InvalidTaskIdError):
                get_task(db, "not-a-uuid")
            with self.assertRaises(TaskNotFoundError):
                get_task(db, "00000000-0000-0000-0000-000000000001")
            with self.assertRaises(InvalidTaskStatusError):
                create_task(db, user_query="Bad status", status="unknown_state")
            with self.assertRaises(InvalidTaskStatusError):
                list_tasks(db, status="unknown_state")
        finally:
            db.close()

    def test_valid_transitions_and_completed_flow(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Run workflow", status="pending")
            r_queued = mark_queued(db, task.id, celery_task_id="c-1")
            self.assertTrue(r_queued.transitioned)
            self.assertEqual(r_queued.task.status, "queued")
            self.assertEqual(r_queued.task.celery_task_id, "c-1")

            r_run = claim_queued_task(db, task.id)
            self.assertTrue(r_run.transitioned)
            self.assertEqual(r_run.task.status, "running")
            self.assertEqual(r_run.task.attempt_count, 1)
            self.assertIsNotNone(r_run.task.started_at)

            r_done = mark_completed(db, task.id, final_output="Verified report")
            self.assertTrue(r_done.transitioned)
            self.assertEqual(r_done.task.status, "completed")
            self.assertEqual(r_done.task.final_output, "Verified report")
            self.assertIsNotNone(r_done.task.completed_at)
        finally:
            db.close()

    def test_approval_and_rejection_transitions(self) -> None:
        db = self.SessionLocal()
        try:
            t_approve = create_task(db, user_query="HITL approve", status="queued")
            self.assertTrue(claim_queued_task(db, t_approve.id).transitioned)
            r_wait = mark_awaiting_approval(db, t_approve.id)
            self.assertTrue(r_wait.transitioned)
            self.assertEqual(r_wait.task.status, "awaiting_approval")
            r_resumed = mark_running(db, t_approve.id)
            self.assertTrue(r_resumed.transitioned)
            self.assertEqual(r_resumed.task.attempt_count, 2)
            r_comp = mark_completed(db, t_approve.id, final_output="Approved output")
            self.assertTrue(r_comp.transitioned)
            self.assertEqual(r_comp.task.status, "completed")

            t_reject = create_task(db, user_query="HITL reject", status="queued")
            self.assertTrue(claim_queued_task(db, t_reject.id).transitioned)
            self.assertTrue(mark_awaiting_approval(db, t_reject.id).transitioned)
            r_rej = mark_rejected(db, t_reject.id, error_message="Denied by reviewer")
            self.assertTrue(r_rej.transitioned)
            self.assertEqual(r_rej.task.status, "rejected")
            self.assertEqual(r_rej.task.final_output, "")
            self.assertIsNotNone(r_rej.task.completed_at)
        finally:
            db.close()

    def test_invalid_and_terminal_transitions_rejected(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Terminal test", status="queued")
            self.assertTrue(claim_queued_task(db, task.id).transitioned)
            self.assertTrue(
                mark_failed(db, task.id, error_message="API key=sk-secret1234567890123").transitioned
            )
            failed = get_task(db, task.id)
            self.assertNotIn("sk-secret1234567890123", failed.error_message or "")

            # Terminal state cannot move back to running/completed/cancelled
            res = mark_completed(db, task.id, final_output="should fail")
            self.assertFalse(res.transitioned)
            self.assertEqual(res.status, "failed")

            with self.assertRaises(TaskTransitionConflictError):
                mark_cancelled(db, task.id, raise_on_conflict=True)
        finally:
            db.close()

    def test_duplicate_claim_rejected(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Claim once", status="queued")
            first = claim_queued_task(db, task.id)
            second = claim_queued_task(db, task.id)
            self.assertTrue(first.transitioned)
            self.assertFalse(second.transitioned)
            self.assertEqual(second.task.attempt_count, 1)
            self.assertEqual(second.task.status, "running")
        finally:
            db.close()

    def test_concurrent_claim_allows_only_one_winner(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Race claim", status="queued")
            task_id = task.id
        finally:
            db.close()

        def worker(_idx: int) -> bool:
            session = self.SessionLocal()
            try:
                return claim_queued_task(session, task_id).transitioned
            finally:
                session.close()

        with ThreadPoolExecutor(max_workers=6) as executor:
            outcomes = list(executor.map(worker, range(6)))

        self.assertEqual(sum(1 for ok in outcomes if ok), 1)
        self.assertEqual(sum(1 for ok in outcomes if not ok), 5)

        db = self.SessionLocal()
        try:
            final_task = db.get(AgentTask, task_id)
            self.assertIsNotNone(final_task)
            self.assertEqual(final_task.status, "running")
            self.assertEqual(final_task.attempt_count, 1)
        finally:
            db.close()
