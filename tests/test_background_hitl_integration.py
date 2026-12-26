"""Offline tests for Phase 9.6.6 Background Task + HITL integration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from celery.exceptions import SoftTimeLimitExceeded
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.orm import sessionmaker

from backend.api.auth import get_current_user
from backend.api.approvals import get_authorized_approver
from backend.api.tasks import (
    RESUME_BROKER_UNAVAILABLE_MESSAGE,
    get_supervisor_resume_publisher,
)
from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.models.database_models import ApprovalRequest, User
from backend.services.approval_service import create_approval_request
from backend.services.auth_service import hash_password
from backend.services.celery_app import celery_app
from backend.services.task_service import (
    claim_awaiting_task,
    create_task,
    get_task,
    mark_completed,
    mark_failed,
    mark_running,
)
from backend.tasks.supervisor_tasks import (
    execute_supervisor_background_task,
    execute_supervisor_resume_task,
    resume_supervisor_task,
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


def _pipeline_model(output_text: str = "# Approved Report\n\nComplete.") -> _FakeModel:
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
        self.open_count = 0
        self.close_count = 0

    def open(self):
        self.open_count += 1
        return self._checkpointer

    def close(self) -> None:
        self.close_count += 1


class TestBackgroundHITLIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_bg_hitl.db"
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
                email="bghitl@example.com",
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
        for p in getattr(self, "_cp_patches", ()):
            p.stop()
        app.dependency_overrides.clear()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def _tracking_session_factory(self):
        sessions: list[dict[str, bool]] = []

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

    def _pause_background_task(self, checkpointer: InMemorySaver) -> tuple[str, str]:
        db = self.SessionLocal()
        try:
            task = create_task(
                db,
                user_query="Research AI orchestration and prepare a report",
                owner_id=self.user.id,
                status="queued",
            )
            task_id = task.id
        finally:
            db.close()

        factory, sessions = self._tracking_session_factory()
        mgr = _FakeCheckpointerManager(checkpointer)
        model = _pipeline_model("# Pending Report\n\nNeeds human approval.")
        result = execute_supervisor_background_task(
            task_id,
            require_approval=True,
            celery_task_id="celery-pause-1",
            session_factory=factory,
            checkpointer_manager_factory=lambda: mgr,
            model=model,
        )
        self.assertTrue(result["executed"])
        self.assertEqual(result["status"], "awaiting_approval")
        self.assertTrue(result.get("approval_id"))
        self.assertEqual(mgr.open_count, 1)
        self.assertEqual(mgr.close_count, 1)
        self.assertTrue(sessions[0]["closed"])
        return task_id, str(result["approval_id"])

    def test_resume_task_registered_in_celery_app(self) -> None:
        self.assertIn("agentos.tasks.resume_supervisor_task", celery_app.tasks)
        self.assertEqual(resume_supervisor_task.name, "agentos.tasks.resume_supervisor_task")
        self.assertTrue(resume_supervisor_task.ignore_result)
        self.assertTrue(resume_supervisor_task.acks_late)
        self.assertTrue(resume_supervisor_task.reject_on_worker_lost)
        self.assertEqual(resume_supervisor_task.autoretry_for, ())

    def test_pause_persists_checkpoint_and_full_approve_resume_completes(self) -> None:
        checkpointer = InMemorySaver()
        task_id, approval_id = self._pause_background_task(checkpointer)

        # Checkpoint MUST exist for thread_id=task_id before resume runs.
        saved_cp = checkpointer.get({"configurable": {"thread_id": task_id}})
        self.assertIsNotNone(saved_cp)

        db = self.SessionLocal()
        try:
            paused_task = get_task(db, task_id)
            self.assertEqual(paused_task.status, "awaiting_approval")
            self.assertIsNone(paused_task.completed_at)
            self.assertFalse(paused_task.final_output)
        finally:
            db.close()

        # Approve via API -> publishes resume task and returns 202.
        published: list[dict] = []

        def fake_resume_publisher(**kwargs):
            published.append(kwargs)

        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: fake_resume_publisher
        app.dependency_overrides[get_authorized_approver] = lambda: "verified-reviewer"

        resp = self.client.post(
            f"/api/tasks/{task_id}/decision",
            json={
                "decision": "approved",
                "decision_note": "Looks accurate.",
                "decided_by": "spoofed-actor",
            },
        )
        self.assertEqual(resp.status_code, 202, msg=resp.text)
        body = resp.json()
        self.assertEqual(body["task_id"], task_id)
        self.assertEqual(body["approval_id"], approval_id)
        self.assertEqual(body["decision"], "approved")
        self.assertEqual(body["status"], "awaiting_approval")
        self.assertTrue(body["celery_task_id"])
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0]["task_id"], task_id)
        self.assertEqual(published[0]["approval_id"], approval_id)
        self.assertEqual(published[0]["decision"], "approved")
        self.assertEqual(published[0]["celery_task_id"], body["celery_task_id"])

        # Authorization hook must override untrusted decided_by.
        db = self.SessionLocal()
        try:
            approval = db.get(ApprovalRequest, approval_id)
            self.assertEqual(approval.status, "approved")
            self.assertEqual(approval.decided_by, "verified-reviewer")
        finally:
            db.close()

        # Execute resume task against the SAME persisted checkpoint.
        factory, sessions = self._tracking_session_factory()
        mgr = _FakeCheckpointerManager(checkpointer)
        resume_result = execute_supervisor_resume_task(
            task_id=task_id,
            approval_id=approval_id,
            decision="approved",
            celery_task_id=body["celery_task_id"],
            session_factory=factory,
            checkpointer_manager_factory=lambda: mgr,
            model=MagicMock(side_effect=AssertionError("Must not re-run specialists")),
        )
        self.assertTrue(resume_result["executed"])
        self.assertEqual(resume_result["status"], "completed")
        self.assertEqual(mgr.open_count, 1)
        self.assertEqual(mgr.close_count, 1)
        self.assertTrue(sessions[0]["closed"])

        # Task Status API reports completed with final_output preserved.
        status_resp = self.client.get(f"/api/tasks/{task_id}")
        self.assertEqual(status_resp.status_code, 200)
        st = status_resp.json()
        self.assertEqual(st["status"], "completed")
        self.assertEqual(st["attempt_count"], 2)
        self.assertEqual(st["celery_task_id"], body["celery_task_id"])
        self.assertIn("Pending Report", st["final_output"] or "")
        self.assertIsNotNone(st["completed_at"])

        # Duplicate Celery resume delivery must be a safe no-op.
        dup_result = execute_supervisor_resume_task(
            task_id=task_id,
            approval_id=approval_id,
            decision="approved",
            celery_task_id="celery-dup-2",
            session_factory=self.SessionLocal,
            checkpointer_manager_factory=lambda: mgr,
        )
        self.assertFalse(dup_result["executed"])
        self.assertEqual(dup_result["status"], "completed")

    def test_rejection_transitions_without_resuming(self) -> None:
        checkpointer = InMemorySaver()
        task_id, approval_id = self._pause_background_task(checkpointer)

        resume_called = False

        def spy_publisher(**_kwargs):
            nonlocal resume_called
            resume_called = True

        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: spy_publisher
        resp = self.client.post(
            f"/api/tasks/{task_id}/decision",
            json={"decision": "rejected", "decision_note": "Needs citations."},
        )
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        self.assertEqual(resp.json()["status"], "rejected")
        self.assertIsNone(resp.json()["celery_task_id"])
        self.assertFalse(resume_called)

        db = self.SessionLocal()
        try:
            task = get_task(db, task_id)
            self.assertEqual(task.status, "rejected")
            self.assertEqual(task.final_output, "")
            self.assertIn("Needs citations.", task.error_message or "")
            self.assertIsNotNone(task.completed_at)
        finally:
            db.close()

        # Direct resume call with rejected decision must exit safely.
        res = execute_supervisor_resume_task(
            task_id=task_id,
            approval_id=approval_id,
            decision="rejected",
            session_factory=self.SessionLocal,
        )
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "skipped")

    def test_decision_validation_and_non_awaiting_conflicts(self) -> None:
        # Missing / invalid task IDs
        self.assertEqual(
            self.client.post("/api/tasks/not-a-uuid/decision", json={"decision": "approved"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/tasks/00000000-0000-0000-0000-000000000099/decision",
                json={"decision": "approved"},
            ).status_code,
            404,
        )

        # Invalid decision payload
        checkpointer = InMemorySaver()
        task_id, approval_id = self._pause_background_task(checkpointer)
        self.assertEqual(
            self.client.post(f"/api/tasks/{task_id}/decision", json={"decision": "maybe"}).status_code,
            422,
        )

        # Approval from another task rejected with 404
        db = self.SessionLocal()
        try:
            other_task = create_task(
                db, user_query="Other", owner_id=self.user.id, status="queued"
            )
            other_approval = create_approval_request(
                db,
                task_id=other_task.id,
                action_type="finalize_output",
                action_summary="Other summary",
                requested_by_agent="supervisor",
                approval_step="other_step",
            )
            other_approval_id = other_approval.id
            queued_task = create_task(
                db, user_query="Queued", owner_id=self.user.id, status="queued"
            )
            done_task = create_task(
                db, user_query="Done", owner_id=self.user.id, status="queued"
            )
            mark_running(db, done_task.id)
            mark_completed(db, done_task.id, final_output="Done")
            failed_task = create_task(
                db, user_query="Failed", owner_id=self.user.id, status="queued"
            )
            mark_running(db, failed_task.id)
            mark_failed(db, failed_task.id, error_message="Oops")
            non_waiting_ids = (queued_task.id, done_task.id, failed_task.id)
        finally:
            db.close()

        self.assertEqual(
            self.client.post(
                f"/api/tasks/{task_id}/decision",
                json={"decision": "approved", "approval_id": other_approval_id},
            ).status_code,
            404,
        )

        # Non-awaiting tasks cannot be approved or rejected
        for non_waiting_id in non_waiting_ids:
            self.assertEqual(
                self.client.post(
                    f"/api/tasks/{non_waiting_id}/decision", json={"decision": "approved"}
                ).status_code,
                409,
            )
            self.assertEqual(
                self.client.post(
                    f"/api/tasks/{non_waiting_id}/decision", json={"decision": "rejected"}
                ).status_code,
                409,
            )

    def test_duplicate_and_concurrent_decisions_allow_only_one_winner(self) -> None:
        checkpointer = InMemorySaver()
        task_id, approval_id = self._pause_background_task(checkpointer)
        published_count = 0

        def fake_publisher(**_kwargs):
            nonlocal published_count
            published_count += 1

        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: fake_publisher

        def send_decision(dec: str) -> int:
            local_client = TestClient(app)
            return local_client.post(
                f"/api/tasks/{task_id}/decision",
                json={"decision": dec, "approval_id": approval_id},
            ).status_code

        with ThreadPoolExecutor(max_workers=2) as executor:
            statuses = list(executor.map(send_decision, ["approved", "rejected"]))

        self.assertEqual(statuses.count(409), 1)
        self.assertIn(statuses[0] if statuses[0] != 409 else statuses[1], (200, 202))
        if 202 in statuses:
            self.assertEqual(published_count, 1)
        else:
            self.assertEqual(published_count, 0)

        # Any subsequent duplicate must return 409.
        dup = self.client.post(
            f"/api/tasks/{task_id}/decision",
            json={"decision": "approved", "approval_id": approval_id},
        )
        self.assertEqual(dup.status_code, 409)

    def test_broker_failure_on_approve_preserves_awaiting_approval_and_allows_retry(self) -> None:
        checkpointer = InMemorySaver()
        task_id, approval_id = self._pause_background_task(checkpointer)

        def failing_publisher(**_kwargs):
            raise ConnectionError("redis://default:SECRET_PW@localhost:6379/0")

        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: failing_publisher
        resp = self.client.post(
            f"/api/tasks/{task_id}/decision",
            json={"decision": "approved", "approval_id": approval_id},
        )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["detail"], RESUME_BROKER_UNAVAILABLE_MESSAGE)
        self.assertNotIn("SECRET_PW", resp.text)

        db = self.SessionLocal()
        try:
            task = get_task(db, task_id)
            approval = db.get(ApprovalRequest, approval_id)
            self.assertEqual(approval.status, "approved")
            self.assertEqual(task.status, "awaiting_approval")
            self.assertIsNone(task.completed_at)
        finally:
            db.close()

        # Retry after broker recovers -> HTTP 202, then worker completes from checkpoint.
        published: list[dict] = []
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )
        retry_resp = self.client.post(
            f"/api/tasks/{task_id}/resume",
            params={"approval_id": approval_id},
        )
        self.assertEqual(retry_resp.status_code, 202, msg=retry_resp.text)
        retry_body = retry_resp.json()
        self.assertEqual(retry_body["task_id"], task_id)
        self.assertEqual(retry_body["approval_id"], approval_id)
        self.assertEqual(retry_body["status"], "awaiting_approval")
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0]["celery_task_id"], retry_body["celery_task_id"])

        # Execute worker on the retried message -> completes without re-running specialists.
        mgr = _FakeCheckpointerManager(checkpointer)
        worker_res = execute_supervisor_resume_task(
            task_id=task_id,
            approval_id=approval_id,
            decision="approved",
            celery_task_id=retry_body["celery_task_id"],
            session_factory=self.SessionLocal,
            checkpointer_manager_factory=lambda: mgr,
            model=MagicMock(side_effect=AssertionError("Must not re-run specialists")),
        )
        self.assertTrue(worker_res["executed"])
        self.assertEqual(worker_res["status"], "completed")

        # Repeated resume after completion -> 409 Conflict.
        after_resp = self.client.post(f"/api/tasks/{task_id}/resume")
        self.assertEqual(after_resp.status_code, 409)
        self.assertEqual(len(published), 1)

    def test_resume_endpoint_validation_and_duplicate_delivery_safety(self) -> None:
        checkpointer = InMemorySaver()
        task_id, approval_id = self._pause_background_task(checkpointer)
        published: list[dict] = []
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )

        # Pending approval cannot resume -> 409, no publish.
        self.assertEqual(self.client.post(f"/api/tasks/{task_id}/resume").status_code, 409)
        self.assertEqual(len(published), 0)

        # Approval belonging to another task -> 404, no publish.
        db = self.SessionLocal()
        try:
            other_task = create_task(
                db, user_query="Other", owner_id=self.user.id, status="queued"
            )
            other_approval = create_approval_request(
                db,
                task_id=other_task.id,
                action_type="finalize_output",
                action_summary="Other summary",
                requested_by_agent="supervisor",
                approval_step="other_resume_step",
            )
            other_approval_id = other_approval.id
        finally:
            db.close()
        self.assertEqual(
            self.client.post(
                f"/api/tasks/{task_id}/resume",
                params={"approval_id": other_approval_id},
            ).status_code,
            404,
        )
        self.assertEqual(len(published), 0)

        # Rejected approval cannot resume -> 409, no publish.
        rej_task_id, rej_approval_id = self._pause_background_task(InMemorySaver())
        self.assertEqual(
            self.client.post(
                f"/api/tasks/{rej_task_id}/decision",
                json={"decision": "rejected", "approval_id": rej_approval_id},
            ).status_code,
            200,
        )
        self.assertEqual(self.client.post(f"/api/tasks/{rej_task_id}/resume").status_code, 409)
        self.assertEqual(len(published), 0)

        # Expired approval cannot resume -> 409, no publish.
        exp_task_id, exp_approval_id = self._pause_background_task(InMemorySaver())
        from datetime import datetime, timedelta, timezone
        db = self.SessionLocal()
        try:
            row = db.get(ApprovalRequest, exp_approval_id)
            row.status = "expired"
            row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
            db.commit()
        finally:
            db.close()
        self.assertEqual(self.client.post(f"/api/tasks/{exp_task_id}/resume").status_code, 409)
        self.assertEqual(len(published), 0)

        # Concurrent resume worker claims allow exactly ONE execution.
        mgr = _FakeCheckpointerManager(checkpointer)
        # First approve via failing publisher so task stays awaiting_approval.
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **_kw: (_ for _ in ()).throw(ConnectionError("redis down"))
        )
        self.assertEqual(
            self.client.post(
                f"/api/tasks/{task_id}/decision",
                json={"decision": "approved", "approval_id": approval_id},
            ).status_code,
            503,
        )
        # Now broker recovers; two concurrent resume deliveries race on claim_awaiting_task().
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )
        self.assertEqual(self.client.post(f"/api/tasks/{task_id}/resume").status_code, 202)
        self.assertEqual(self.client.post(f"/api/tasks/{task_id}/resume").status_code, 202)
        self.assertEqual(len(published), 2)

        def _run_worker(msg: dict) -> bool:
            return bool(
                execute_supervisor_resume_task(
                    task_id=msg["task_id"],
                    approval_id=msg["approval_id"],
                    decision=msg["decision"],
                    celery_task_id=msg["celery_task_id"],
                    session_factory=self.SessionLocal,
                    checkpointer_manager_factory=lambda: mgr,
                )["executed"]
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(_run_worker, published))
        self.assertEqual(outcomes.count(True), 1)
        self.assertEqual(outcomes.count(False), 1)

    def test_resume_worker_exception_and_timeout_cleanup(self) -> None:
        checkpointer = InMemorySaver()
        task_id, approval_id = self._pause_background_task(checkpointer)
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (lambda **_kw: None)
        self.assertEqual(
            self.client.post(
                f"/api/tasks/{task_id}/decision",
                json={"decision": "approved", "approval_id": approval_id},
            ).status_code,
            202,
        )

        secret = "sk-resume-secret-1234567890"
        factory, sessions = self._tracking_session_factory()
        mgr = _FakeCheckpointerManager(checkpointer)

        def _boom(**_kwargs):
            raise RuntimeError(f"boom key={secret}")

        res = execute_supervisor_resume_task(
            task_id=task_id,
            approval_id=approval_id,
            decision="approved",
            session_factory=factory,
            checkpointer_manager_factory=lambda: mgr,
            workflow_resumer=_boom,
        )
        self.assertEqual(res["status"], "failed")
        self.assertEqual(mgr.close_count, 1)
        self.assertTrue(sessions[0]["closed"])

        db = self.SessionLocal()
        try:
            stored = get_task(db, task_id)
            self.assertEqual(stored.status, "failed")
            self.assertNotIn(secret, stored.error_message or "")
            self.assertIn("RuntimeError", stored.error_message or "")
        finally:
            db.close()

        # SoftTimeLimitExceeded path
        task_id2, approval_id2 = self._pause_background_task(InMemorySaver())
        self.assertEqual(
            self.client.post(
                f"/api/tasks/{task_id2}/decision",
                json={"decision": "approved", "approval_id": approval_id2},
            ).status_code,
            202,
        )
        mgr2 = _FakeCheckpointerManager(InMemorySaver())
        res2 = execute_supervisor_resume_task(
            task_id=task_id2,
            approval_id=approval_id2,
            decision="approved",
            session_factory=self.SessionLocal,
            checkpointer_manager_factory=lambda: mgr2,
            workflow_resumer=lambda **_kw: (_ for _ in ()).throw(SoftTimeLimitExceeded()),
        )
        self.assertEqual(res2["status"], "failed")
        self.assertEqual(mgr2.close_count, 1)

    def test_claim_awaiting_task_strict_atomic_guard(self) -> None:
        db = self.SessionLocal()
        try:
            t_queued = create_task(db, user_query="Still queued", status="queued")
            self.assertFalse(claim_awaiting_task(db, t_queued.id).transitioned)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
