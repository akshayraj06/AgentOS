"""Offline tests for Phase 10.11.10 Stage 3B task & approval ownership enforcement."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.api.tasks import (
    RESUME_BROKER_UNAVAILABLE_MESSAGE,
    get_supervisor_resume_publisher,
    get_supervisor_task_publisher,
)
from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.models.database_models import AgentTask, ApprovalRequest, User
from backend.services.approval_service import create_approval_request
from backend.services.auth_service import (
    SESSION_COOKIE_NAME,
    create_user_session,
    hash_password,
)
from backend.services.task_service import (
    create_task,
    get_task,
    mark_awaiting_approval,
    mark_running,
)
from backend.tasks.supervisor_tasks import (
    execute_supervisor_background_task,
    execute_supervisor_resume_task,
)


class _DummyCheckpointerManager:
    def open(self):
        return object()

    def close(self) -> None:
        return None


class TestOwnershipEnforcement(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_ownership_enforcement.db"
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
        self._patches = [
            patch("backend.main.init_checkpointer"),
            patch("backend.main.close_checkpointer"),
        ]
        for p in self._patches:
            p.start()

        db = self.SessionLocal()
        try:
            pw_hash = hash_password("Test-Password!123")
            self.user_a = User(
                email="alice@example.com", password_hash=pw_hash, role="user", is_active=True
            )
            self.user_b = User(
                email="bob@example.com", password_hash=pw_hash, role="user", is_active=True
            )
            self.approver = User(
                email="approver@example.com",
                password_hash=pw_hash,
                role="approver",
                is_active=True,
            )
            self.admin = User(
                email="admin@example.com",
                password_hash=pw_hash,
                role="admin",
                is_active=True,
            )
            db.add_all([self.user_a, self.user_b, self.approver, self.admin])
            db.commit()
            for u in (self.user_a, self.user_b, self.approver, self.admin):
                db.refresh(u)

            _, self.token_a = create_user_session(db, self.user_a.id)
            _, self.token_b = create_user_session(db, self.user_b.id)
            _, self.token_approver = create_user_session(db, self.approver.id)
            _, self.token_admin = create_user_session(db, self.admin.id)
        finally:
            db.close()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        app.dependency_overrides.clear()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def _client(self, token: str | None = None) -> TestClient:
        client = TestClient(app)
        if token is not None:
            client.cookies.set(SESSION_COOKIE_NAME, token)
            client.headers.update({"Origin": "http://testserver"})
        return client

    def _seed_task_and_approval(
        self,
        owner_id: str | None,
        *,
        step: str = "s1",
        query: str = "Task query",
        approval_status: str = "pending",
    ) -> tuple[str, str]:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query=query, owner_id=owner_id, status="queued")
            mark_running(db, task.id)
            mark_awaiting_approval(db, task.id)
            approval = create_approval_request(
                db,
                task_id=task.id,
                action_type="finalize_output",
                action_summary="Approve draft",
                requested_by_agent="supervisor",
                approval_step=step,
            )
            if approval_status != "pending":
                approval.status = approval_status
                db.commit()
            return task.id, approval.id
        finally:
            db.close()

    def test_unauthenticated_task_and_approval_endpoints_return_401(self) -> None:
        task_id, approval_id = self._seed_task_and_approval(self.user_a.id, step="u1")
        anon = self._client()
        self.assertEqual(
            anon.post("/api/tasks/supervisor", json={"query": "hello"}).status_code, 401
        )
        self.assertEqual(anon.get("/api/tasks").status_code, 401)
        self.assertEqual(anon.get(f"/api/tasks/{task_id}").status_code, 401)
        self.assertEqual(
            anon.post(f"/api/tasks/{task_id}/decision", json={"decision": "approved"}).status_code,
            401,
        )
        self.assertEqual(anon.post(f"/api/tasks/{task_id}/resume").status_code, 401)
        self.assertEqual(anon.get("/api/approvals").status_code, 401)
        self.assertEqual(anon.get(f"/api/approvals/{approval_id}").status_code, 401)
        self.assertEqual(
            anon.post(
                f"/api/approvals/{approval_id}/decision", json={"decision": "approved"}
            ).status_code,
            401,
        )

    def test_submit_derives_owner_from_session_and_ignores_client_spoof(self) -> None:
        published: list[dict] = []
        app.dependency_overrides[get_supervisor_task_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )
        resp = self._client(self.token_a).post(
            "/api/tasks/supervisor",
            json={
                "query": "Alice task",
                "owner_id": self.user_b.id,
                "user_id": self.user_b.id,
            },
        )
        self.assertEqual(resp.status_code, 202, msg=resp.text)
        task_id = resp.json()["task_id"]
        self.assertEqual(len(published), 1)
        self.assertNotIn("owner_id", published[0])

        db = self.SessionLocal()
        try:
            task = get_task(db, task_id)
            self.assertEqual(task.owner_id, self.user_a.id)
        finally:
            db.close()

    def test_cross_user_task_read_and_list_isolation(self) -> None:
        task_a, _ = self._seed_task_and_approval(self.user_a.id, step="a1", query="A")
        task_b, _ = self._seed_task_and_approval(self.user_b.id, step="b1", query="B")
        task_legacy, _ = self._seed_task_and_approval(None, step="l1", query="Legacy")

        client_a = self._client(self.token_a)
        self.assertEqual(client_a.get(f"/api/tasks/{task_a}").status_code, 200)
        self.assertEqual(client_a.get(f"/api/tasks/{task_b}").status_code, 404)
        self.assertEqual(client_a.get(f"/api/tasks/{task_legacy}").status_code, 404)

        listed_a = client_a.get("/api/tasks")
        self.assertEqual(listed_a.status_code, 200)
        ids_a = [item["id"] for item in listed_a.json()["items"]]
        self.assertEqual(ids_a, [task_a])
        self.assertEqual(listed_a.json()["total"], 1)

    def test_approval_list_and_detail_scoped_by_parent_task_owner(self) -> None:
        task_a, approval_a = self._seed_task_and_approval(self.user_a.id, step="aa1")
        _, approval_b = self._seed_task_and_approval(self.user_b.id, step="bb1")
        _, approval_legacy = self._seed_task_and_approval(None, step="ll1")

        # Even if approval_b.owner_id were tampered to user_a, parent task owner wins!
        db = self.SessionLocal()
        try:
            row_b = db.get(ApprovalRequest, approval_b)
            row_b.owner_id = self.user_a.id
            db.commit()
        finally:
            db.close()

        client_a = self._client(self.token_a)
        list_resp = client_a.get("/api/approvals")
        self.assertEqual(list_resp.status_code, 200)
        self.assertEqual([item["id"] for item in list_resp.json()["items"]], [approval_a])
        self.assertEqual(list_resp.json()["total"], 1)

        self.assertEqual(client_a.get(f"/api/approvals/{approval_a}").status_code, 200)
        self.assertEqual(client_a.get(f"/api/approvals/{approval_b}").status_code, 404)
        self.assertEqual(client_a.get(f"/api/approvals/{approval_legacy}").status_code, 404)

        # Ensure task_a still visible to user_a
        self.assertEqual(client_a.get(f"/api/tasks/{task_a}").status_code, 200)

    def test_approver_admin_and_user_cannot_bypass_ownership_or_legacy_null(self) -> None:
        task_a, approval_a = self._seed_task_and_approval(self.user_a.id, step="own_a")
        task_legacy, approval_legacy = self._seed_task_and_approval(None, step="own_null")

        published: list[dict] = []
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )

        # Normal user B cannot decide user A's approval/task (403 role denial).
        client_b = self._client(self.token_b)
        self.assertEqual(
            client_b.post(
                f"/api/tasks/{task_a}/decision", json={"decision": "approved"}
            ).status_code,
            403,
        )
        self.assertEqual(
            client_b.post(
                f"/api/approvals/{approval_a}/decision", json={"decision": "approved"}
            ).status_code,
            403,
        )

        # Approver and Admin roles DO NOT bypass ownership or NULL-owner legacy isolation -> 404.
        for tok in (self.token_approver, self.token_admin):
            c = self._client(tok)
            self.assertEqual(c.get(f"/api/tasks/{task_a}").status_code, 404)
            self.assertEqual(c.get(f"/api/tasks/{task_legacy}").status_code, 404)
            self.assertEqual(c.get("/api/tasks").json()["total"], 0)
            self.assertEqual(c.get(f"/api/approvals/{approval_a}").status_code, 404)
            self.assertEqual(c.get(f"/api/approvals/{approval_legacy}").status_code, 404)
            self.assertEqual(c.get("/api/approvals").json()["total"], 0)
            self.assertEqual(
                c.post(
                    f"/api/tasks/{task_a}/decision",
                    json={"decision": "approved", "approval_id": approval_a},
                ).status_code,
                404,
            )
            self.assertEqual(
                c.post(
                    f"/api/tasks/{task_legacy}/decision",
                    json={"decision": "approved", "approval_id": approval_legacy},
                ).status_code,
                404,
            )
            self.assertEqual(
                c.post(
                    f"/api/approvals/{approval_a}/decision",
                    json={"decision": "approved"},
                ).status_code,
                404,
            )
            self.assertEqual(
                c.post(f"/api/tasks/{task_a}/resume").status_code,
                404,
            )
            self.assertEqual(
                c.post(f"/api/tasks/{task_legacy}/resume").status_code,
                404,
            )

        self.assertEqual(len(published), 0)

        db = self.SessionLocal()
        try:
            self.assertEqual(get_task(db, task_a).status, "awaiting_approval")
            self.assertEqual(get_task(db, task_legacy).status, "awaiting_approval")
            self.assertEqual(db.get(ApprovalRequest, approval_a).status, "pending")
            self.assertEqual(db.get(ApprovalRequest, approval_legacy).status, "pending")
        finally:
            db.close()

    def test_create_approval_derives_authoritative_owner_from_task(self) -> None:
        db = self.SessionLocal()
        try:
            task = create_task(db, user_query="Owner check", owner_id=self.user_a.id, status="queued")
            approval = create_approval_request(
                db,
                task_id=task.id,
                action_type="finalize_output",
                action_summary="Summary",
                requested_by_agent="supervisor",
                approval_step="forged_owner_step",
                owner_id=self.user_b.id,  # forged value must be ignored
            )
            self.assertEqual(approval.owner_id, self.user_a.id)
        finally:
            db.close()

    def test_celery_background_and_resume_enforce_db_ownership(self) -> None:
        # 1. Background execution derives approval owner strictly from PostgreSQL task row.
        db = self.SessionLocal()
        try:
            task = create_task(
                db, user_query="BG owned task", owner_id=self.user_a.id, status="queued"
            )
            task_id = task.id
        finally:
            db.close()

        def fake_runner(**kwargs):
            svc = kwargs["approval_service"]
            svc.create_approval_request(
                task_id=kwargs["task_id"],
                action_type="finalize_output",
                action_summary="Approve BG",
                requested_by_agent="supervisor",
                approval_step="bg_step",
                owner_id=self.user_b.id,  # forged inside workflow call
            )
            return {"status": "awaiting_approval"}

        res = execute_supervisor_background_task(
            task_id,
            require_approval=True,
            celery_task_id="cel-bg-1",
            session_factory=self.SessionLocal,
            checkpointer_manager_factory=_DummyCheckpointerManager,
            workflow_runner=fake_runner,
        )
        self.assertEqual(res["status"], "awaiting_approval")

        db = self.SessionLocal()
        try:
            approval = (
                db.query(ApprovalRequest).filter(ApprovalRequest.task_id == task_id).one()
            )
            self.assertEqual(approval.owner_id, self.user_a.id)
            approval.status = "approved"
            # Tamper approval.owner_id to simulate mismatched ownership during resume
            approval.owner_id = self.user_b.id
            db.commit()
            approval_id = approval.id
        finally:
            db.close()

        resumed_called = False

        def fake_resumer(**_kwargs):
            nonlocal resumed_called
            resumed_called = True
            return {"status": "completed", "final_output": "ok"}

        resume_res = execute_supervisor_resume_task(
            task_id,
            approval_id,
            "approved",
            celery_task_id="cel-res-1",
            session_factory=self.SessionLocal,
            checkpointer_manager_factory=_DummyCheckpointerManager,
            workflow_resumer=fake_resumer,
        )
        self.assertEqual(resume_res["status"], "failed")
        self.assertFalse(resume_res["executed"])
        self.assertFalse(resumed_called)

    def test_owner_approver_resume_recovery_and_concurrency_intact(self) -> None:
        task_id, approval_id = self._seed_task_and_approval(
            self.approver.id, step="rec_step"
        )
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **_kw: (_ for _ in ()).throw(ConnectionError("broker down"))
        )
        client = self._client(self.token_approver)
        fail_resp = client.post(
            f"/api/tasks/{task_id}/decision",
            json={"decision": "approved", "approval_id": approval_id},
        )
        self.assertEqual(fail_resp.status_code, 503)
        self.assertEqual(fail_resp.json()["detail"], RESUME_BROKER_UNAVAILABLE_MESSAGE)

        published: list[dict] = []
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )
        self.assertEqual(client.post(f"/api/tasks/{task_id}/resume").status_code, 202)
        self.assertEqual(len(published), 1)

        # Duplicate concurrent decision -> exactly 1 winner, 1 409.
        t_race, a_race = self._seed_task_and_approval(
            self.approver.id, step="race_own"
        )

        def send(dec: str) -> int:
            return self._client(self.token_approver).post(
                f"/api/tasks/{t_race}/decision",
                json={"decision": dec, "approval_id": a_race},
            ).status_code

        with ThreadPoolExecutor(max_workers=2) as executor:
            codes = list(executor.map(send, ["approved", "rejected"]))
        self.assertEqual(codes.count(409), 1)


if __name__ == "__main__":
    unittest.main()
