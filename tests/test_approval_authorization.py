"""Offline tests for Phase 10.11.7 fail-closed approval authorization & roles."""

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
)
from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.models.database_models import ApprovalRequest, User
from backend.services.approval_service import create_approval_request
from backend.services.auth_service import (
    SESSION_COOKIE_NAME,
    create_user_session,
    hash_password,
    validate_user_role,
)
from backend.services.task_service import (
    create_task,
    get_task,
    mark_awaiting_approval,
    mark_running,
)


class TestApprovalAuthorization(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_approval_auth.db"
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
            self.normal_user = User(email="user@example.com", password_hash=pw_hash, role="user", is_active=True)
            self.approver_user = User(email="approver@example.com", password_hash=pw_hash, role="approver", is_active=True)
            self.admin_user = User(email="admin@example.com", password_hash=pw_hash, role="admin", is_active=True)
            self.inactive_approver = User(email="inactive@example.com", password_hash=pw_hash, role="approver", is_active=False)
            db.add_all([self.normal_user, self.approver_user, self.admin_user, self.inactive_approver])
            db.commit()
            for u in (self.normal_user, self.approver_user, self.admin_user, self.inactive_approver):
                db.refresh(u)

            _, self.user_token = create_user_session(db, self.normal_user.id)
            _, self.approver_token = create_user_session(db, self.approver_user.id)
            _, self.admin_token = create_user_session(db, self.admin_user.id)
            _, self.inactive_token = create_user_session(db, self.inactive_approver.id)
        finally:
            db.close()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        app.dependency_overrides.clear()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def _client_with_token(self, token: str | None = None) -> TestClient:
        client = TestClient(app)
        if token is not None:
            client.cookies.set(SESSION_COOKIE_NAME, token)
            client.headers.update({"Origin": "http://testserver"})
        return client

    def _seed_waiting_task(
        self, step: str = "s1", owner_id: str | None = None
    ) -> tuple[str, str]:
        db = self.SessionLocal()
        try:
            resolved_owner = owner_id if owner_id is not None else self.approver_user.id
            task = create_task(
                db, user_query="Need approval", owner_id=resolved_owner, status="queued"
            )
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
            return task.id, approval.id
        finally:
            db.close()

    def test_role_validation_and_default(self) -> None:
        self.assertEqual(validate_user_role("user"), "user")
        self.assertEqual(validate_user_role("APPROVER"), "approver")
        self.assertEqual(validate_user_role("admin"), "admin")
        with self.assertRaises(ValueError):
            validate_user_role("superuser")

        db = self.SessionLocal()
        try:
            u = User(email="default@example.com", password_hash=hash_password("Pass!1234"))
            db.add(u)
            db.commit()
            db.refresh(u)
            self.assertEqual(u.role, "user")
        finally:
            db.close()

    def test_unauthenticated_invalid_inactive_and_user_role_denied(self) -> None:
        task_id, approval_id = self._seed_waiting_task()
        published: list[dict] = []
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )

        # Missing session -> 401
        self.assertEqual(
            self._client_with_token().post(
                f"/api/tasks/{task_id}/decision", json={"decision": "approved"}
            ).status_code,
            401,
        )
        # Invalid session -> 401
        self.assertEqual(
            self._client_with_token("bogus-token").post(
                f"/api/tasks/{task_id}/decision", json={"decision": "approved"}
            ).status_code,
            401,
        )
        # Inactive approver -> 401
        self.assertEqual(
            self._client_with_token(self.inactive_token).post(
                f"/api/tasks/{task_id}/decision", json={"decision": "approved"}
            ).status_code,
            401,
        )
        # Normal user role -> 403 on both approve and reject (no mutation!)
        user_client = self._client_with_token(self.user_token)
        self.assertEqual(
            user_client.post(
                f"/api/tasks/{task_id}/decision", json={"decision": "approved"}
            ).status_code,
            403,
        )
        self.assertEqual(
            user_client.post(
                f"/api/tasks/{task_id}/decision", json={"decision": "rejected"}
            ).status_code,
            403,
        )
        self.assertEqual(
            self._client_with_token().post(f"/api/tasks/{task_id}/resume").status_code,
            401,
        )
        self.assertEqual(
            user_client.post(f"/api/tasks/{task_id}/resume").status_code,
            403,
        )
        self.assertEqual(len(published), 0)

        db = self.SessionLocal()
        try:
            self.assertEqual(get_task(db, task_id).status, "awaiting_approval")
            self.assertEqual(db.get(ApprovalRequest, approval_id).status, "pending")
        finally:
            db.close()

    def test_approver_and_admin_allowed_and_forged_decided_by_ignored(self) -> None:
        t1, a1 = self._seed_waiting_task(
            step="approver_step", owner_id=self.approver_user.id
        )
        t2, a2 = self._seed_waiting_task(
            step="admin_step", owner_id=self.admin_user.id
        )
        published: list[dict] = []
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )

        r1 = self._client_with_token(self.approver_token).post(
            f"/api/tasks/{t1}/decision",
            json={"decision": "approved", "approval_id": a1, "decided_by": "forged-admin"},
        )
        self.assertEqual(r1.status_code, 202, msg=r1.text)

        r2 = self._client_with_token(self.admin_token).post(
            f"/api/tasks/{t2}/decision",
            json={"decision": "approved", "approval_id": a2, "decided_by": "forged-root"},
        )
        self.assertEqual(r2.status_code, 202, msg=r2.text)
        self.assertEqual(len(published), 2)

        db = self.SessionLocal()
        try:
            self.assertEqual(db.get(ApprovalRequest, a1).decided_by, self.approver_user.id)
            self.assertEqual(db.get(ApprovalRequest, a2).decided_by, self.admin_user.id)
        finally:
            db.close()

    def test_authorized_rejection_and_concurrent_decisions(self) -> None:
        t_rej, a_rej = self._seed_waiting_task(step="rej_step")
        published: list[dict] = []
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )

        r_rej = self._client_with_token(self.approver_token).post(
            f"/api/tasks/{t_rej}/decision",
            json={"decision": "rejected", "approval_id": a_rej},
        )
        self.assertEqual(r_rej.status_code, 200)
        self.assertEqual(len(published), 0)

        # Concurrent approve vs reject by authorized owners -> exactly 1 winner, 1 409.
        t_race, a_race = self._seed_waiting_task(
            step="race_step", owner_id=self.approver_user.id
        )

        def send(tok: str, dec: str) -> int:
            return self._client_with_token(tok).post(
                f"/api/tasks/{t_race}/decision",
                json={"decision": dec, "approval_id": a_race},
            ).status_code

        with ThreadPoolExecutor(max_workers=2) as executor:
            statuses = list(
                executor.map(
                    lambda pair: send(pair[0], pair[1]),
                    [(self.approver_token, "approved"), (self.approver_token, "rejected")],
                )
            )
        self.assertEqual(statuses.count(409), 1)

    def test_authorized_resume_and_broker_failure_preservation(self) -> None:
        task_id, approval_id = self._seed_waiting_task(step="resume_step")
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **_kw: (_ for _ in ()).throw(ConnectionError("redis down"))
        )

        fail_resp = self._client_with_token(self.approver_token).post(
            f"/api/tasks/{task_id}/decision",
            json={"decision": "approved", "approval_id": approval_id},
        )
        self.assertEqual(fail_resp.status_code, 503)
        self.assertEqual(fail_resp.json()["detail"], RESUME_BROKER_UNAVAILABLE_MESSAGE)

        # Broker recovers -> authorized resume succeeds with 202.
        published: list[dict] = []
        app.dependency_overrides[get_supervisor_resume_publisher] = lambda: (
            lambda **kw: published.append(kw)
        )
        self.assertEqual(
            self._client_with_token(self.user_token).post(f"/api/tasks/{task_id}/resume").status_code,
            403,
        )
        ok_resp = self._client_with_token(self.approver_token).post(
            f"/api/tasks/{task_id}/resume"
        )
        self.assertEqual(ok_resp.status_code, 202)
        self.assertEqual(len(published), 1)


if __name__ == "__main__":
    unittest.main()
