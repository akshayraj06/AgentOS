"""Offline tests for Phase 9.4 Celery Supervisor background task execution."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from celery.exceptions import SoftTimeLimitExceeded
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.orm import sessionmaker

from backend.database.session import Base, create_db_engine
from backend.models.database_models import AgentTask, ApprovalRequest
from backend.services.celery_app import celery_app
from backend.services.task_service import (
    create_task,
    get_task,
    mark_awaiting_approval,
    mark_completed,
    mark_running,
)
from backend.tasks.supervisor_tasks import (
    execute_supervisor_background_task,
    run_supervisor_task,
)


class _FakeModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.call_count = 0

    def bind_tools(self, _tools):
        return self

    def invoke(self, _messages):
        self.call_count += 1
        return self._responses.pop(0)


def _pipeline_model(output_text: str = "# Report\n\nVerified.") -> _FakeModel:
    return _FakeModel(
        [
            AIMessage(content="Research findings."),
            AIMessage(content=json.dumps({"summary": "Analysis summary."})),
            AIMessage(content=output_text),
            AIMessage(
                content=json.dumps(
                    {
                        "approved": True,
                        "feedback": "Looks good.",
                        "issues": [],
                        "revised_draft": None,
                    }
                )
            ),
        ]
    )


class _FakeCheckpointerManager:
    def __init__(self, checkpointer) -> None:
        self._checkpointer = checkpointer
        self.opened = False
        self.closed = False

    def open(self):
        self.opened = True
        return self._checkpointer

    def close(self) -> None:
        self.closed = True


class TestCelerySupervisorTasks(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_celery_tasks.db"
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

    def _tracking_session_factory(self):
        sessions: list = []

        def _factory():
            real_session = self.SessionLocal()
            original_close = real_session.close
            state = {"closed": False}

            def _tracked_close():
                state["closed"] = True
                return original_close()

            real_session.close = _tracked_close  # type: ignore[method-assign]
            sessions.append(state)
            return real_session

        return _factory, sessions

    def test_task_registered_in_celery_app(self) -> None:
        self.assertIn("backend.tasks.supervisor_tasks", celery_app.conf.include)
        self.assertIn("agentos.tasks.run_supervisor_task", celery_app.tasks)
        self.assertEqual(run_supervisor_task.name, "agentos.tasks.run_supervisor_task")
        self.assertTrue(run_supervisor_task.ignore_result)
        self.assertTrue(run_supervisor_task.acks_late)
        self.assertTrue(run_supervisor_task.reject_on_worker_lost)
        self.assertEqual(run_supervisor_task.autoretry_for, ())

    def test_queued_to_running_to_completed(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Research AI and write a report", status="queued")
            task_id = task.id
        finally:
            db.close()

        factory, sessions = self._tracking_session_factory()
        model = _pipeline_model("# Final Report\n\nAll good.")
        result = execute_supervisor_background_task(
            task_id,
            require_approval=False,
            celery_task_id="celery-ok-1",
            session_factory=factory,
            model=model,
        )
        self.assertTrue(result["executed"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(model.call_count, 4)
        self.assertTrue(sessions[0]["closed"])

        db = self.SessionLocal()
        try:
            stored = get_task(db, task_id)
            self.assertEqual(stored.status, "completed")
            self.assertEqual(stored.celery_task_id, "celery-ok-1")
            self.assertEqual(stored.attempt_count, 1)
            self.assertIn("Final Report", stored.final_output or "")
            self.assertIsNotNone(stored.started_at)
            self.assertIsNotNone(stored.completed_at)
        finally:
            db.close()

    def test_duplicate_delivery_of_completed_running_and_awaiting_tasks(self) -> None:
        db = self.SessionLocal()
        try:
            t_done = create_task(db, user_query="Done task", status="queued")
            mark_running(db, t_done.id)
            mark_completed(db, t_done.id, final_output="Already done")

            t_run = create_task(db, user_query="Running task", status="queued")
            mark_running(db, t_run.id)

            t_wait = create_task(db, user_query="Waiting task", status="queued")
            mark_running(db, t_wait.id)
            mark_awaiting_approval(db, t_wait.id)
            ids = (t_done.id, t_run.id, t_wait.id)
        finally:
            db.close()

        model = MagicMock()
        for tid, expected_status in zip(ids, ("completed", "running", "awaiting_approval")):
            res = execute_supervisor_background_task(
                tid,
                require_approval=False,
                session_factory=self.SessionLocal,
                model=model,
            )
            self.assertFalse(res["executed"])
            self.assertEqual(res["status"], expected_status)
            db = self.SessionLocal()
            try:
                stored = get_task(db, tid)
                self.assertEqual(stored.status, expected_status)
                self.assertEqual(stored.attempt_count, 1)
            finally:
                db.close()

        model.invoke.assert_not_called()

    def test_hitl_pause_persists_awaiting_approval_and_closes_checkpointer(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Research AI and write a report", status="queued")
            task_id = task.id
        finally:
            db.close()

        factory, sessions = self._tracking_session_factory()
        fake_mgr = _FakeCheckpointerManager(InMemorySaver())
        model = _pipeline_model("# Pending Draft\n\nNeeds human review.")

        result = execute_supervisor_background_task(
            task_id,
            require_approval=True,
            celery_task_id="celery-hitl-1",
            session_factory=factory,
            checkpointer_manager_factory=lambda: fake_mgr,
            model=model,
        )
        self.assertTrue(result["executed"])
        self.assertEqual(result["status"], "awaiting_approval")
        self.assertTrue(fake_mgr.opened)
        self.assertTrue(fake_mgr.closed)
        self.assertTrue(sessions[0]["closed"])

        db = self.SessionLocal()
        try:
            stored = get_task(db, task_id)
            self.assertEqual(stored.status, "awaiting_approval")
            self.assertEqual(stored.attempt_count, 1)
            approvals = db.query(ApprovalRequest).filter_by(task_id=task_id).all()
            self.assertEqual(len(approvals), 1)
            self.assertEqual(approvals[0].status, "pending")
        finally:
            db.close()

        # Duplicate delivery after pause must NOT re-execute the workflow
        dup = execute_supervisor_background_task(
            task_id,
            require_approval=True,
            session_factory=self.SessionLocal,
            checkpointer_manager_factory=lambda: fake_mgr,
            model=model,
        )
        self.assertFalse(dup["executed"])
        self.assertEqual(dup["status"], "awaiting_approval")
        self.assertEqual(model.call_count, 4)

    def test_workflow_failure_and_exception_sanitize_errors_and_cleanup(self) -> None:
        db = self.SessionLocal()
        try:
            t_fail = create_task(db, user_query="Fail gracefully", status="queued")
            t_exc = create_task(db, user_query="Crash gracefully", status="queued")
            fail_id, exc_id = t_fail.id, t_exc.id
        finally:
            db.close()

        secret = "sk-supersecretkey1234567890"
        factory_1, sessions_1 = self._tracking_session_factory()
        r1 = execute_supervisor_background_task(
            fail_id,
            session_factory=factory_1,
            workflow_runner=lambda **_kwargs: {
                "status": "failed",
                "error": f"Provider failed with key={secret}",
            },
        )
        self.assertEqual(r1["status"], "failed")
        self.assertTrue(sessions_1[0]["closed"])

        factory_2, sessions_2 = self._tracking_session_factory()
        fake_mgr = _FakeCheckpointerManager(InMemorySaver())

        def _exploding_runner(**_kwargs):
            raise RuntimeError(f"boom password={secret}")

        r2 = execute_supervisor_background_task(
            exc_id,
            require_approval=True,
            session_factory=factory_2,
            checkpointer_manager_factory=lambda: fake_mgr,
            workflow_runner=_exploding_runner,
        )
        self.assertEqual(r2["status"], "failed")
        self.assertTrue(fake_mgr.closed)
        self.assertTrue(sessions_2[0]["closed"])

        db = self.SessionLocal()
        try:
            s1 = get_task(db, fail_id)
            s2 = get_task(db, exc_id)
            self.assertEqual(s1.status, "failed")
            self.assertNotIn(secret, s1.error_message or "")
            self.assertEqual(s2.status, "failed")
            self.assertNotIn(secret, s2.error_message or "")
            self.assertIn("RuntimeError", s2.error_message or "")
        finally:
            db.close()

    def test_soft_time_limit_exceeded_marks_failed_and_cleans_up(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Slow task", status="queued")
            task_id = task.id
        finally:
            db.close()

        factory, sessions = self._tracking_session_factory()
        fake_mgr = _FakeCheckpointerManager(InMemorySaver())

        def _timeout_runner(**_kwargs):
            raise SoftTimeLimitExceeded()

        result = execute_supervisor_background_task(
            task_id,
            require_approval=True,
            session_factory=factory,
            checkpointer_manager_factory=lambda: fake_mgr,
            workflow_runner=_timeout_runner,
        )
        self.assertEqual(result["status"], "failed")
        self.assertTrue(fake_mgr.closed)
        self.assertTrue(sessions[0]["closed"])

        db = self.SessionLocal()
        try:
            stored = get_task(db, task_id)
            self.assertEqual(stored.status, "failed")
            self.assertEqual(stored.error_message, "Background task exceeded time limit.")
            self.assertIsNotNone(stored.completed_at)
        finally:
            db.close()

    def test_missing_or_invalid_task_id_exits_safely(self) -> None:
        r_bad = execute_supervisor_background_task(
            "not-a-uuid",
            session_factory=self.SessionLocal,
        )
        r_missing = execute_supervisor_background_task(
            "00000000-0000-0000-0000-000000000099",
            session_factory=self.SessionLocal,
        )
        self.assertFalse(r_bad["executed"])
        self.assertEqual(r_bad["status"], "not_found")
        self.assertFalse(r_missing["executed"])
        self.assertEqual(r_missing["status"], "not_found")
