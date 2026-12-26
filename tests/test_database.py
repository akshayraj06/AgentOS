"""Offline unit and API tests for PostgreSQL config, ORM models, and conversations.

Uses an isolated in-memory SQLite database so production PostgreSQL is never touched.
"""

from datetime import datetime, timedelta, timezone
import os
import unittest
from unittest.mock import patch
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import sessionmaker

from backend.database.config import (
    DatabaseConfigurationError,
    get_database_url,
    is_database_configured,
)
from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.models.database_models import AgentTask, Conversation, Message
from backend.services.conversation_service import (
    ConversationNotFoundError,
    InvalidConversationIdError,
    InvalidMessageError,
    create_conversation,
    delete_conversation,
    get_conversation,
    get_conversation_messages,
    list_conversations,
    save_message,
)


def _create_sqlite_session_factory():
    """Create an isolated in-memory SQLite engine with foreign keys enabled."""
    engine = create_db_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    from sqlalchemy.pool import StaticPool

    engine.dispose()
    from sqlalchemy import create_engine

    shared_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(shared_engine, "connect")
    def _enable_shared_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=shared_engine)
    factory = sessionmaker(
        bind=shared_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    return shared_engine, factory


class TestDatabaseConfig(unittest.TestCase):
    """Verify DATABASE_URL validation and secret-safe error messages."""

    def test_missing_database_url_raises_error(self) -> None:
        with (
            patch("backend.database.config.load_dotenv"),
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
        ):
            self.assertFalse(is_database_configured())
            with self.assertRaises(DatabaseConfigurationError):
                get_database_url()

    def test_placeholder_password_rejected_without_leaking_url(self) -> None:
        sample = "postgresql+psycopg://agentos_user:YOUR_PASSWORD@localhost:5432/agentos_db"
        with (
            patch("backend.database.config.load_dotenv"),
            patch.dict(os.environ, {"DATABASE_URL": sample}, clear=False),
        ):
            self.assertFalse(is_database_configured())
            with self.assertRaises(DatabaseConfigurationError) as ctx:
                get_database_url()
            self.assertIn("YOUR_PASSWORD", str(ctx.exception))

    def test_malformed_url_rejected_safely(self) -> None:
        with (
            patch("backend.database.config.load_dotenv"),
            patch.dict(os.environ, {"DATABASE_URL": "not_a_valid_url"}, clear=False),
        ):
            with self.assertRaises(DatabaseConfigurationError) as ctx:
                get_database_url()
            self.assertNotIn("not_a_valid_url", str(ctx.exception))

    def test_valid_database_url_accepted(self) -> None:
        sample = "postgresql+psycopg://agentos_user:local_dev@localhost:5432/agentos_db"
        with (
            patch("backend.database.config.load_dotenv"),
            patch.dict(os.environ, {"DATABASE_URL": sample}, clear=False),
        ):
            self.assertTrue(is_database_configured())
            self.assertEqual(get_database_url(), sample)


class TestDatabaseModelsAndService(unittest.TestCase):
    """Verify ORM relationships and conversation_service operations on SQLite."""

    def setUp(self) -> None:
        self.engine, self.SessionLocal = _create_sqlite_session_factory()
        self.db = self.SessionLocal()

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def test_model_relationships_and_cascade(self) -> None:
        conv = create_conversation(self.db, "Relationship Test")
        msg = save_message(self.db, conv.id, "user", "Hello AgentOS")
        task = AgentTask(
            conversation_id=conv.id,
            user_query="Research AI",
            status="completed",
            final_output="Done",
        )
        self.db.add(task)
        self.db.commit()
        self.db.refresh(conv)

        self.assertEqual(len(conv.messages), 1)
        self.assertEqual(conv.messages[0].id, msg.id)
        self.assertEqual(len(conv.tasks), 1)
        self.assertEqual(conv.tasks[0].user_query, "Research AI")

    def test_message_creation_validation_and_chronological_ordering(self) -> None:
        conv = create_conversation(self.db, "Ordering Test")
        t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)

        m1 = Message(
            conversation_id=conv.id,
            role="user",
            content="First",
            created_at=t0,
        )
        m2 = Message(
            conversation_id=conv.id,
            role="assistant",
            content="Second",
            created_at=t0 + timedelta(seconds=5),
        )
        m3 = Message(
            conversation_id=conv.id,
            role="system",
            content="Third",
            created_at=t0 + timedelta(seconds=10),
        )
        # Insert out of order to verify ORDER BY created_at ASC
        self.db.add_all([m3, m1, m2])
        self.db.commit()

        ordered = get_conversation_messages(self.db, conv.id)
        self.assertEqual([m.content for m in ordered], ["First", "Second", "Third"])

        with self.assertRaises(InvalidMessageError):
            save_message(self.db, conv.id, "invalid_role", "Hello")

        with self.assertRaises(InvalidMessageError):
            save_message(self.db, conv.id, "user", "   ")

    def test_list_conversations_pagination(self) -> None:
        for i in range(5):
            create_conversation(self.db, f"Conv {i}")

        page1, total1 = list_conversations(self.db, skip=0, limit=2)
        page2, total2 = list_conversations(self.db, skip=2, limit=2)

        self.assertEqual(total1, 5)
        self.assertEqual(total2, 5)
        self.assertEqual(len(page1), 2)
        self.assertEqual(len(page2), 2)
        self.assertNotEqual(page1[0].id, page2[0].id)

    def test_invalid_and_missing_conversation_ids(self) -> None:
        with self.assertRaises(InvalidConversationIdError):
            get_conversation(self.db, "not-a-uuid")

        missing_id = str(uuid.uuid4())
        with self.assertRaises(ConversationNotFoundError):
            get_conversation(self.db, missing_id)

    def test_delete_conversation_cascades_messages(self) -> None:
        conv = create_conversation(self.db, "Delete Me")
        save_message(self.db, conv.id, "user", "Temp message")

        delete_conversation(self.db, conv.id)

        with self.assertRaises(ConversationNotFoundError):
            get_conversation(self.db, conv.id)
        self.assertEqual(self.db.query(Message).count(), 0)


class TestConversationEndpoints(unittest.TestCase):
    """Verify /api/conversations FastAPI endpoints against SQLite."""

    def setUp(self) -> None:
        self.engine, self.SessionLocal = _create_sqlite_session_factory()

        from backend.api.auth import get_current_user
        from backend.models.database_models import User
        from backend.services.auth_service import hash_password

        db = self.SessionLocal()
        try:
            self.user = User(
                email="db-test@example.com",
                password_hash=hash_password("Pass!12345"),
                role="user",
                is_active=True,
            )
            db.add(self.user)
            db.commit()
            db.refresh(self.user)
        finally:
            db.close()

        def override_get_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_current_user] = lambda: self.user
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        self.engine.dispose()

    def test_conversation_crud_and_messages_flow(self) -> None:
        # 1. Create conversation
        create_res = self.client.post(
            "/api/conversations", json={"title": "Healthcare Research"}
        )
        self.assertEqual(create_res.status_code, 201)
        conv = create_res.json()
        conv_id = conv["id"]
        self.assertEqual(conv["title"], "Healthcare Research")

        # 2. List conversations
        list_res = self.client.get("/api/conversations?skip=0&limit=10")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual(list_res.json()["total"], 1)

        # 3. Get single conversation
        get_res = self.client.get(f"/api/conversations/{conv_id}")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.json()["id"], conv_id)

        # 4. Add messages
        msg1 = self.client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"role": "user", "content": "What are AI agents?"},
        )
        self.assertEqual(msg1.status_code, 201)
        msg2 = self.client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"role": "assistant", "content": "AI agents are autonomous workflows."},
        )
        self.assertEqual(msg2.status_code, 201)

        # 5. Retrieve messages
        msgs_res = self.client.get(f"/api/conversations/{conv_id}/messages")
        self.assertEqual(msgs_res.status_code, 200)
        contents = [m["content"] for m in msgs_res.json()["messages"]]
        self.assertEqual(
            contents,
            ["What are AI agents?", "AI agents are autonomous workflows."],
        )

        # 6. Delete conversation
        del_res = self.client.delete(f"/api/conversations/{conv_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(del_res.json()["status"], "deleted")

        # 7. Confirm 404 after delete
        after_del = self.client.get(f"/api/conversations/{conv_id}")
        self.assertEqual(after_del.status_code, 404)

    def test_invalid_uuid_and_missing_conversation_responses(self) -> None:
        bad_res = self.client.get("/api/conversations/invalid-id")
        self.assertEqual(bad_res.status_code, 400)

        missing_res = self.client.get(f"/api/conversations/{uuid.uuid4()}")
        self.assertEqual(missing_res.status_code, 404)


if __name__ == "__main__":
    unittest.main()
