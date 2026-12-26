"""Offline SQLite tests for Phase 8.1 HITL approval persistence and service."""

from datetime import datetime, timedelta, timezone
import tempfile
import threading
import unittest
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from backend.database.session import Base, create_db_engine
from backend.models.approval_models import (
    ApprovalDecisionRequest,
    ApprovalRequestCreate,
)
from backend.models.database_models import AgentTask, Conversation
from backend.services.approval_service import (
    ApprovalConflictError,
    ApprovalNotFoundError,
    InvalidApprovalDecisionError,
    InvalidApprovalIdError,
    create_approval_request,
    expire_pending_approvals,
    get_approval_request,
    list_approval_requests,
    submit_approval_decision,
)


class TestHITLApprovalService(unittest.TestCase):
    """Test ApprovalRequest CRUD, atomic concurrency, idempotency, and redaction."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_hitl.db"
        self.engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        self.db = self.SessionLocal()

        self.conversation = Conversation(title="HITL Test Conversation")
        self.db.add(self.conversation)
        self.db.commit()
        self.db.refresh(self.conversation)

        self.task = AgentTask(
            conversation_id=self.conversation.id,
            user_query="Publish final report",
            status="awaiting_approval",
        )
        self.db.add(self.task)
        self.db.commit()
        self.db.refresh(self.task)

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def _create_sample(self, **overrides):
        defaults = {
            "task_id": self.task.id,
            "conversation_id": self.conversation.id,
            "action_type": "final_report_publish",
            "action_summary": "Publish approved report to dashboard",
            "action_payload": {"target": "dashboard", "approval_step": "publish_v1"},
            "requested_by_agent": "supervisor",
        }
        defaults.update(overrides)
        return create_approval_request(self.db, **defaults)

    def test_create_and_retrieve_approval_request(self) -> None:
        created = self._create_sample()
        self.assertEqual(created.status, "pending")
        self.assertEqual(created.task_id, self.task.id)
        self.assertEqual(created.conversation_id, self.conversation.id)
        self.assertIsNone(created.decided_at)

        fetched = get_approval_request(self.db, created.id)
        self.assertEqual(fetched.id, created.id)
        self.assertEqual(fetched.action_summary, "Publish approved report to dashboard")

    def test_list_and_filter_approvals(self) -> None:
        a1 = self._create_sample(
            action_type="type_a",
            action_payload={"approval_step": "step_a"},
        )
        a2 = self._create_sample(
            action_type="type_b",
            action_payload={"approval_step": "step_b"},
        )
        submit_approval_decision(self.db, a1.id, "approved", decided_by="reviewer-1")

        all_items, total = list_approval_requests(self.db)
        self.assertEqual(total, 2)
        self.assertEqual(len(all_items), 2)

        pending, p_total = list_approval_requests(self.db, status="pending")
        self.assertEqual(p_total, 1)
        self.assertEqual(pending[0].id, a2.id)

        by_conv, c_total = list_approval_requests(
            self.db, conversation_id=self.conversation.id
        )
        self.assertEqual(c_total, 2)
        self.assertEqual(len(by_conv), 2)

    def test_successful_approval_and_rejection(self) -> None:
        a1 = self._create_sample(action_type="approve_me", approval_step="step_approve")
        approved = submit_approval_decision(
            self.db,
            a1.id,
            "approved",
            decision_note="Looks accurate.",
            decided_by="alice",
        )
        self.assertEqual(approved.status, "approved")
        self.assertEqual(approved.decided_by, "alice")
        self.assertIsNotNone(approved.decided_at)

        a2 = self._create_sample(action_type="reject_me", approval_step="step_reject")
        rejected = submit_approval_decision(
            self.db,
            a2.id,
            "rejected",
            decision_note="Needs citations.",
            decided_by="bob",
        )
        self.assertEqual(rejected.status, "rejected")
        self.assertEqual(rejected.decision_note, "Needs citations.")

    def test_duplicate_decision_is_rejected(self) -> None:
        req = self._create_sample()
        submit_approval_decision(self.db, req.id, "approved")

        with self.assertRaises(ApprovalConflictError):
            submit_approval_decision(self.db, req.id, "rejected")

    def test_expired_approval_is_rejected_and_marked_expired(self) -> None:
        req = self._create_sample()
        future = datetime.now(timezone.utc) + timedelta(hours=25)

        with self.assertRaises(ApprovalConflictError):
            submit_approval_decision(self.db, req.id, "approved", now=future)

        refreshed = get_approval_request(self.db, req.id)
        self.assertEqual(refreshed.status, "expired")

    def test_expire_pending_approvals_batch(self) -> None:
        req = self._create_sample()
        future = datetime.now(timezone.utc) + timedelta(hours=25)
        count = expire_pending_approvals(self.db, now=future)
        self.assertEqual(count, 1)
        self.assertEqual(get_approval_request(self.db, req.id).status, "expired")

    def test_concurrent_decision_attempts_allow_only_one(self) -> None:
        req = self._create_sample()
        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        lock = threading.Lock()

        def worker(decision: str) -> None:
            session = self.SessionLocal()
            try:
                barrier.wait(timeout=2)
                submit_approval_decision(session, req.id, decision)
                with lock:
                    outcomes.append("ok")
            except ApprovalConflictError:
                with lock:
                    outcomes.append("conflict")
            finally:
                session.close()

        t1 = threading.Thread(target=worker, args=("approved",))
        t2 = threading.Thread(target=worker, args=("rejected",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(sorted(outcomes), ["conflict", "ok"])

    def test_idempotent_creation_for_same_task_and_step(self) -> None:
        first = self._create_sample(approval_step="publish_v1")
        second = self._create_sample(approval_step="publish_v1")
        self.assertEqual(first.id, second.id)
        self.assertEqual(first.approval_step, "publish_v1")

        other = self._create_sample(approval_step="publish_v2")
        self.assertNotEqual(first.id, other.id)

    def test_different_tasks_can_use_same_approval_step(self) -> None:
        second_task = AgentTask(
            conversation_id=self.conversation.id,
            user_query="Second task",
            status="awaiting_approval",
        )
        self.db.add(second_task)
        self.db.commit()
        self.db.refresh(second_task)

        r1 = self._create_sample(task_id=self.task.id, approval_step="shared_step")
        r2 = self._create_sample(task_id=second_task.id, approval_step="shared_step")
        self.assertNotEqual(r1.id, r2.id)
        self.assertEqual(r1.approval_step, "shared_step")
        self.assertEqual(r2.approval_step, "shared_step")

    def test_decided_step_raises_conflict_instead_of_returning_stale_approval(
        self,
    ) -> None:
        created = self._create_sample(approval_step="already_done")
        submit_approval_decision(self.db, created.id, "approved")

        with self.assertRaises(ApprovalConflictError):
            self._create_sample(approval_step="already_done")

    def test_concurrent_creation_prevents_duplicates_via_unique_constraint(
        self,
    ) -> None:
        barrier = threading.Barrier(2)
        created_ids: list[str] = []
        lock = threading.Lock()

        def worker() -> None:
            session = self.SessionLocal()
            try:
                barrier.wait(timeout=2)
                req = create_approval_request(
                    session,
                    task_id=self.task.id,
                    conversation_id=self.conversation.id,
                    action_type="final_report_publish",
                    action_summary="Publish concurrently",
                    approval_step="race_step",
                    requested_by_agent="supervisor",
                )
                with lock:
                    created_ids.append(req.id)
            finally:
                session.close()

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(len(created_ids), 2)
        self.assertEqual(created_ids[0], created_ids[1])
        items, total = list_approval_requests(self.db, task_id=self.task.id)
        self.assertEqual(total, 1)
        self.assertEqual(items[0].id, created_ids[0])

    def test_secret_redaction_in_payload_and_decision_note(self) -> None:
        fake_gem = "AIzaSySecretGeminiHitlKey0001"
        fake_or = "sk-or-v1-secretopenrouterhitl0001"
        req = self._create_sample(
            action_summary=f"Action with {fake_gem}",
            action_payload={
                "api_key": fake_gem,
                "nested": {"note": f"Bearer {fake_or}"},
                "password": "super-secret-password",
                "safe_field": "kept-value",
            },
        )
        self.assertNotIn(fake_gem, req.action_summary)
        self.assertEqual(req.action_payload["api_key"], "[REDACTED]")
        self.assertEqual(req.action_payload["password"], "[REDACTED]")
        self.assertNotIn(fake_or, req.action_payload["nested"]["note"])
        self.assertEqual(req.action_payload["safe_field"], "kept-value")

        decided = submit_approval_decision(
            self.db,
            req.id,
            "approved",
            decision_note=f"Approved without leaking {fake_or}",
        )
        self.assertNotIn(fake_or, decided.decision_note or "")
        self.assertIn("[REDACTED]", decided.decision_note or "")

    def test_invalid_decisions_and_disallowed_payload_keys(self) -> None:
        req = self._create_sample()
        with self.assertRaises(InvalidApprovalDecisionError):
            submit_approval_decision(self.db, req.id, "maybe")

        with self.assertRaises(ValidationError):
            ApprovalDecisionRequest(decision="maybe")  # type: ignore[arg-type]

        with self.assertRaises(ValidationError):
            ApprovalRequestCreate(
                task_id=self.task.id,
                action_type="run",
                action_summary="Run script",
                action_payload={"python_code": "import os"},
                requested_by_agent="supervisor",
            )

    def test_unknown_and_invalid_approval_ids(self) -> None:
        with self.assertRaises(ApprovalNotFoundError):
            get_approval_request(self.db, "11111111-1111-1111-1111-111111111111")

        with self.assertRaises(InvalidApprovalIdError):
            get_approval_request(self.db, "not-a-uuid")


if __name__ == "__main__":
    unittest.main()
