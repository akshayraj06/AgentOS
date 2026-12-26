"""Offline tests for Phase 9.5 background task submission and status APIs."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.api.auth import get_current_user
from backend.api.tasks import BROKER_UNAVAILABLE_MESSAGE, get_supervisor_task_publisher
from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.models.database_models import AgentTask, Conversation, User
from backend.services.auth_service import hash_password
from backend.services.task_service import create_task, mark_failed, mark_queued, mark_running


class TestTasksAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_tasks_api.db"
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
        self.client = TestClient(app)

        db = self.SessionLocal()
        try:
            self.user = User(
                email="tasks-api@example.com",
                password_hash=hash_password("Pass!12345"),
                role="user",
                is_active=True,
            )
            self.user = User(
                email="tasks-api@example.com",
                password_hash=hash_password("Pass!12345"),
                role="user",
                is_active=True,
            )
            db.add(self.user)
            db.commit()
            db.refresh(self.user)
            self.conv = Conversation(
                title="Phase 9.5 Conversation",
                owner_id=self.user.id,
            )
            db.add(self.conv)
            db.commit()
            db.refresh(self.conv)
        finally:
            db.close()

        app.dependency_overrides[get_current_user] = lambda: self.user

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def test_submit_commits_queued_before_publishing_and_returns_202(self) -> None:
        observed: dict = {}

        def fake_publisher(*, task_id: str, require_approval: bool, celery_task_id: str):
            # Open a brand-new DB session to prove `queued` is ALREADY COMMITTED.
            check_db = self.SessionLocal()
            try:
                row = check_db.get(AgentTask, task_id)
                observed["exists"] = row is not None
                observed["status_before_publish"] = row.status if row else None
                observed["celery_id_before_publish"] = (
                    row.celery_task_id if row else None
                )
            finally:
                check_db.close()
            observed["published_task_id"] = task_id
            observed["published_celery_id"] = celery_task_id
            observed["require_approval"] = require_approval

        app.dependency_overrides[get_supervisor_task_publisher] = lambda: fake_publisher

        resp = self.client.post(
            "/api/tasks/supervisor",
            json={
                "query": "Research LangGraph task queues",
                "conversation_id": self.conv.id,
                "require_approval": False,
            },
        )
        self.assertEqual(resp.status_code, 202, msg=resp.text)
        data = resp.json()
        self.assertEqual(data["status"], "queued")
        self.assertEqual(data["conversation_id"], self.conv.id)
        self.assertFalse(data["require_approval"])
        self.assertEqual(data["task_id"], observed["published_task_id"])
        self.assertEqual(data["celery_task_id"], observed["published_celery_id"])
        self.assertTrue(observed["exists"])
        self.assertEqual(observed["status_before_publish"], "queued")
        self.assertEqual(
            observed["celery_id_before_publish"], data["celery_task_id"]
        )

    def test_submit_with_require_approval_true_forwarded(self) -> None:
        captured: dict = {}

        def fake_publisher(*, task_id: str, require_approval: bool, celery_task_id: str):
            captured["require_approval"] = require_approval

        app.dependency_overrides[get_supervisor_task_publisher] = lambda: fake_publisher
        resp = self.client.post(
            "/api/tasks/supervisor",
            json={"query": "Draft report needing approval", "require_approval": True},
        )
        self.assertEqual(resp.status_code, 202)
        self.assertTrue(resp.json()["require_approval"])
        self.assertTrue(captured["require_approval"])

    def test_broker_failure_marks_failed_and_returns_safe_503(self) -> None:
        secret = "redis://default:TOP_SECRET_REDIS_PW@broker:6379/0"

        def failing_publisher(**_kwargs):
            raise ConnectionError(f"cannot reach {secret}")

        app.dependency_overrides[get_supervisor_task_publisher] = lambda: failing_publisher
        resp = self.client.post(
            "/api/tasks/supervisor",
            json={"query": "Task when Redis is down"},
        )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["detail"], BROKER_UNAVAILABLE_MESSAGE)
        self.assertNotIn("TOP_SECRET_REDIS_PW", resp.text)

        db = self.SessionLocal()
        try:
            tasks = db.query(AgentTask).all()
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0].status, "failed")
            self.assertEqual(tasks[0].error_message, BROKER_UNAVAILABLE_MESSAGE)
        finally:
            db.close()

    def test_invalid_query_and_conversation_validation(self) -> None:
        called = False

        def spy_publisher(**_kwargs):
            nonlocal called
            called = True

        app.dependency_overrides[get_supervisor_task_publisher] = lambda: spy_publisher

        r_blank = self.client.post("/api/tasks/supervisor", json={"query": "   "})
        self.assertEqual(r_blank.status_code, 422)

        r_long = self.client.post("/api/tasks/supervisor", json={"query": "x" * 4001})
        self.assertEqual(r_long.status_code, 422)

        r_bad_uuid = self.client.post(
            "/api/tasks/supervisor",
            json={"query": "Valid query", "conversation_id": "not-a-uuid"},
        )
        self.assertEqual(r_bad_uuid.status_code, 400)

        r_unknown_conv = self.client.post(
            "/api/tasks/supervisor",
            json={
                "query": "Valid query",
                "conversation_id": "00000000-0000-0000-0000-000000000099",
            },
        )
        self.assertEqual(r_unknown_conv.status_code, 404)
        self.assertFalse(called)

    def test_get_task_status_success_redaction_and_errors(self) -> None:
        secret = "sk-secret-api-key-1234567890"
        db = self.SessionLocal()
        try:
            t = create_task(
                db, user_query="Inspect status", owner_id=self.user.id, status="queued"
            )
            mark_running(db, t.id)
            mark_failed(db, t.id, error_message=f"error key={secret}")
            # Simulate legacy unsanitized text directly in DB to verify response redaction
            row = db.get(AgentTask, t.id)
            row.error_message = f"legacy leak key={secret}"
            db.commit()
            tid = t.id
        finally:
            db.close()

        r_ok = self.client.get(f"/api/tasks/{tid}")
        self.assertEqual(r_ok.status_code, 200)
        body = r_ok.json()
        self.assertEqual(body["id"], tid)
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["attempt_count"], 1)
        self.assertNotIn(secret, body["error_message"] or "")

        self.assertEqual(self.client.get("/api/tasks/not-a-uuid").status_code, 400)
        self.assertEqual(
            self.client.get("/api/tasks/00000000-0000-0000-0000-000000000099").status_code,
            404,
        )

    def test_list_tasks_pagination_filters_and_invalid_status(self) -> None:
        db = self.SessionLocal()
        try:
            t1 = create_task(
                db,
                user_query="Q1",
                owner_id=self.user.id,
                conversation_id=self.conv.id,
                status="pending",
            )
            mark_queued(db, t1.id, celery_task_id="c1")
            t2 = create_task(
                db, user_query="Q2", owner_id=self.user.id, status="pending"
            )
            mark_queued(db, t2.id, celery_task_id="c2")
            mark_running(db, t2.id)
            t3 = create_task(
                db,
                user_query="Q3",
                owner_id=self.user.id,
                conversation_id=self.conv.id,
                status="queued",
            )
        finally:
            db.close()

        r_all = self.client.get("/api/tasks?skip=0&limit=2")
        self.assertEqual(r_all.status_code, 200)
        data = r_all.json()
        self.assertEqual(data["total"], 3)
        self.assertEqual(len(data["items"]), 2)
        self.assertEqual(data["skip"], 0)
        self.assertEqual(data["limit"], 2)

        r_status = self.client.get("/api/tasks?status=queued")
        self.assertEqual(r_status.status_code, 200)
        self.assertEqual(r_status.json()["total"], 2)

        r_conv = self.client.get(f"/api/tasks?conversation_id={self.conv.id}")
        self.assertEqual(r_conv.status_code, 200)
        self.assertEqual(r_conv.json()["total"], 2)

        r_bad_status = self.client.get("/api/tasks?status=bogus")
        self.assertEqual(r_bad_status.status_code, 400)

    def test_health_and_existing_routes_remain_registered(self) -> None:
        self.assertEqual(self.client.get("/health").status_code, 200)
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/agents/supervisor", paths)
        self.assertIn("/api/approvals", paths)
        self.assertIn("/api/tasks/supervisor", paths)
        self.assertIn("/api/tasks/{task_id}", paths)
        self.assertIn("/api/tasks", paths)
