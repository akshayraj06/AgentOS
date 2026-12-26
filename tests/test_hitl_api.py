"""Offline API tests for Phase 8.3 FastAPI HITL approval endpoints."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
import uuid

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.orm import sessionmaker

from backend.api.auth import get_current_user
from backend.api.approvals import (
    get_authorized_approver,
    get_optional_approval_memory_service,
    get_workflow_checkpointer,
)
from backend.api.supervisor import (
    get_optional_memory_service,
    get_supervisor_model,
)
from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.models.database_models import AgentTask, ApprovalRequest, Conversation, User
from backend.services.approval_service import create_approval_request
from backend.services.auth_service import hash_password


class _SequentialModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, _messages):
        return self._responses.pop(0)


class _InMemoryMemoryService:
    def __init__(self) -> None:
        self.saved: list[str] = []

    def search_memories(
        self,
        query: str,
        top_k: int = 3,
        conversation_id: str | None = None,
        *,
        owner_id: str | None = None,
        require_owner: bool = False,
    ):
        return []

    def add_memory(
        self,
        content: str,
        conversation_id: str | None = None,
        source_type: str = "manual",
        *,
        owner_id: str | None = None,
        require_owner: bool = False,
    ):
        self.saved.append(content)
        return {"id": f"mem-{len(self.saved)}", "content": content, "created": True}


def _full_pipeline_model() -> _SequentialModel:
    return _SequentialModel(
        [
            AIMessage(content="Research findings about AgentOS."),
            AIMessage(content=json.dumps({"summary": "Analysis summary."})),
            AIMessage(content="# Final Report\n\nVerified content ready for approval."),
            AIMessage(
                content=json.dumps(
                    {
                        "approved": True,
                        "feedback": "Looks complete.",
                        "issues": [],
                        "revised_draft": None,
                    }
                )
            ),
        ]
    )


class TestHITLApprovalsAPI(unittest.TestCase):
    """Test /api/approvals and opt-in Supervisor HITL API using SQLite and TestClient."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_hitl_api.db"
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

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_authorized_approver] = lambda: "test-approver"
        self.client = TestClient(app)

        db = self.SessionLocal()
        self.user = User(
            email="hitl-api@example.com",
            password_hash=hash_password("Pass!12345"),
            role="approver",
            is_active=True,
        )
        db.add(self.user)
        db.commit()
        db.refresh(self.user)
        self.conv = Conversation(
            title="HITL API Conversation",
            owner_id=self.user.id,
        )
        db.add(self.conv)
        db.commit()
        db.refresh(self.conv)

        self.task = AgentTask(
            owner_id=self.user.id,
            conversation_id=self.conv.id,
            user_query="Publish report",
            status="awaiting_approval",
        )
        db.add(self.task)
        db.commit()
        db.refresh(self.task)
        db.close()

        app.dependency_overrides[get_current_user] = lambda: self.user

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def _seed_approval(self, **overrides) -> ApprovalRequest:
        db = self.SessionLocal()
        try:
            defaults = {
                "task_id": self.task.id,
                "conversation_id": self.conv.id,
                "action_type": "finalize_output",
                "action_summary": "Approve report output",
                "action_payload": {"proposed_output": "Draft content"},
                "requested_by_agent": "supervisor",
                "approval_step": f"step_{uuid.uuid4().hex[:8]}",
            }
            defaults.update(overrides)
            return create_approval_request(db, **defaults)
        finally:
            db.close()

    def test_list_filter_paginate_and_get_approval_detail(self) -> None:
        a1 = self._seed_approval(approval_step="s1")
        a2 = self._seed_approval(approval_step="s2")
        self.client.post(
            f"/api/approvals/{a1.id}/decision",
            json={"decision": "approved"},
        )

        all_resp = self.client.get("/api/approvals?skip=0&limit=10")
        self.assertEqual(all_resp.status_code, 200)
        self.assertEqual(all_resp.json()["total"], 2)

        pending_resp = self.client.get(
            f"/api/approvals?status=pending&conversation_id={self.conv.id}&task_id={self.task.id}"
        )
        self.assertEqual(pending_resp.status_code, 200)
        self.assertEqual(pending_resp.json()["total"], 1)
        self.assertEqual(pending_resp.json()["items"][0]["id"], a2.id)

        detail = self.client.get(f"/api/approvals/{a2.id}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["action_payload"]["proposed_output"], "Draft content")

        missing = self.client.get("/api/approvals/99999999-9999-9999-9999-999999999999")
        self.assertEqual(missing.status_code, 404)

    def test_secret_redaction_in_approval_api_responses(self) -> None:
        fake_key = "sk-or-v1-neverexposethiskey99999"
        rec = self._seed_approval(
            action_summary=f"Summary with {fake_key}",
            action_payload={"api_key": fake_key, "note": f"Bearer {fake_key}"},
        )
        detail = self.client.get(f"/api/approvals/{rec.id}")
        self.assertEqual(detail.status_code, 200)
        self.assertNotIn(fake_key, detail.text)
        self.assertEqual(detail.json()["action_payload"]["api_key"], "[REDACTED]")

    def test_approve_reject_duplicate_expired_and_invalid_decisions(self) -> None:
        rec = self._seed_approval(approval_step="decide_once")
        ok_resp = self.client.post(
            f"/api/approvals/{rec.id}/decision",
            json={"decision": "approved", "decision_note": "Approved."},
        )
        self.assertEqual(ok_resp.status_code, 200)
        self.assertEqual(ok_resp.json()["status"], "approved")
        # No checkpointer configured -> honestly reports resume_unavailable.
        self.assertEqual(ok_resp.json()["workflow_status"], "resume_unavailable")

        dup_resp = self.client.post(
            f"/api/approvals/{rec.id}/decision",
            json={"decision": "rejected"},
        )
        self.assertEqual(dup_resp.status_code, 409)

        expired_rec = self._seed_approval(approval_step="expired_step")
        db = self.SessionLocal()
        row = db.get(ApprovalRequest, expired_rec.id)
        row.expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        db.commit()
        db.close()

        exp_resp = self.client.post(
            f"/api/approvals/{expired_rec.id}/decision",
            json={"decision": "approved"},
        )
        self.assertEqual(exp_resp.status_code, 409)

        invalid_resp = self.client.post(
            f"/api/approvals/{self._seed_approval(approval_step='bad_dec').id}/decision",
            json={"decision": "maybe"},
        )
        self.assertEqual(invalid_resp.status_code, 422)

    def test_authorization_dependency_overrides_untrusted_decided_by(self) -> None:
        rec = self._seed_approval(approval_step="auth_hook")
        app.dependency_overrides[get_authorized_approver] = lambda: "verified-admin"

        resp = self.client.post(
            f"/api/approvals/{rec.id}/decision",
            json={"decision": "approved", "decided_by": "spoofed-user"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["decided_by"], "verified-admin")

    def test_supervisor_require_approval_returns_503_without_checkpointer(self) -> None:
        app.dependency_overrides[get_supervisor_model] = _full_pipeline_model
        resp = self.client.post(
            "/api/agents/supervisor",
            json={
                "query": "Research AI orchestration and prepare a report",
                "require_approval": True,
            },
        )
        self.assertEqual(resp.status_code, 503)
        self.assertIn("checkpointing is not configured", resp.json()["detail"].lower())

    def test_supervisor_pause_202_and_resume_approved_and_rejected(self) -> None:
        checkpointer = InMemorySaver()
        mem = _InMemoryMemoryService()
        app.dependency_overrides[get_workflow_checkpointer] = lambda: checkpointer
        app.dependency_overrides[get_supervisor_model] = _full_pipeline_model
        app.dependency_overrides[get_optional_memory_service] = lambda: mem
        app.dependency_overrides[get_optional_approval_memory_service] = lambda: mem

        # Pause on require_approval=True -> HTTP 202 awaiting_approval, no memory saved.
        pause_resp = self.client.post(
            "/api/agents/supervisor",
            json={
                "query": "Research AI orchestration and prepare a report",
                "conversation_id": self.conv.id,
                "require_approval": True,
            },
        )
        self.assertEqual(pause_resp.status_code, 202)
        paused = pause_resp.json()
        self.assertEqual(paused["status"], "awaiting_approval")
        self.assertEqual(paused["final_output"], "")
        self.assertFalse(paused["memory_saved"])
        self.assertEqual(len(mem.saved), 0)
        approval_id = paused["approval_id"]

        # Approve and resume -> completes and saves memory.
        decision_resp = self.client.post(
            f"/api/approvals/{approval_id}/decision",
            json={"decision": "approved"},
        )
        self.assertEqual(decision_resp.status_code, 200)
        self.assertEqual(decision_resp.json()["workflow_status"], "completed")
        self.assertEqual(len(mem.saved), 1)

        # Second workflow rejected -> never saves memory.
        mem2 = _InMemoryMemoryService()
        app.dependency_overrides[get_supervisor_model] = _full_pipeline_model
        app.dependency_overrides[get_optional_memory_service] = lambda: mem2
        app.dependency_overrides[get_optional_approval_memory_service] = lambda: mem2
        pause2 = self.client.post(
            "/api/agents/supervisor",
            json={
                "query": "Research AI orchestration and prepare a report",
                "conversation_id": self.conv.id,
                "require_approval": True,
            },
        )
        self.assertEqual(pause2.status_code, 202)
        reject_resp = self.client.post(
            f"/api/approvals/{pause2.json()['approval_id']}/decision",
            json={"decision": "rejected"},
        )
        self.assertEqual(reject_resp.status_code, 200)
        self.assertEqual(reject_resp.json()["workflow_status"], "rejected")
        self.assertEqual(len(mem2.saved), 0)


if __name__ == "__main__":
    unittest.main()
