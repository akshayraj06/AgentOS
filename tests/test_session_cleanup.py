"""Isolated offline tests for Stage 5D expired/revoked session cleanup helper."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from backend.database.session import Base, create_db_engine
from backend.models.database_models import User, UserSession
from backend.services.auth_service import (
    cleanup_expired_sessions,
    create_user_session,
    hash_password,
    revoke_session_by_token,
)


class TestSessionCleanup(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_session_cleanup.db"
        self.engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        db = self.SessionLocal()
        try:
            self.user = User(
                email="cleanup@example.com",
                password_hash=hash_password("Test-Pass!123"),
                role="user",
                is_active=True,
            )
            db.add(self.user)
            db.commit()
            db.refresh(self.user)
        finally:
            db.close()

    def tearDown(self) -> None:
        self.engine.dispose()
        self._tmpdir.cleanup()

    def test_empty_table_returns_zero(self) -> None:
        db = self.SessionLocal()
        try:
            self.assertEqual(cleanup_expired_sessions(db), 0)
        finally:
            db.close()

    def test_deletes_expired_and_revoked_preserves_active_and_is_idempotent(self) -> None:
        base_now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
        db = self.SessionLocal()
        try:
            # 2 expired sessions (one strictly past, one at exact boundary)
            expired_1, _ = create_user_session(
                db, self.user.id, ttl_seconds=60, now=base_now - timedelta(minutes=10)
            )
            expired_2, _ = create_user_session(
                db, self.user.id, ttl_seconds=60, now=base_now - timedelta(seconds=60)
            )
            # 1 unexpired but explicitly revoked session
            revoked_row, revoked_tok = create_user_session(
                db, self.user.id, ttl_seconds=3600, now=base_now
            )
            self.assertTrue(revoke_session_by_token(db, revoked_tok, now=base_now))
            # 1 active unexpired, non-revoked session
            active_row, _ = create_user_session(
                db, self.user.id, ttl_seconds=3600, now=base_now
            )

            expired_1_id = expired_1.id
            expired_2_id = expired_2.id
            revoked_id = revoked_row.id
            active_id = active_row.id

            # Timezone-aware non-UTC cutoff representing the exact same instant
            plus_530 = timezone(timedelta(hours=5, minutes=30))
            deleted = cleanup_expired_sessions(db, now=base_now.astimezone(plus_530))
            self.assertEqual(deleted, 3)

            remaining_ids = list(db.scalars(select(UserSession.id)).all())
            self.assertEqual(remaining_ids, [active_id])
            self.assertNotIn(expired_1_id, remaining_ids)
            self.assertNotIn(expired_2_id, remaining_ids)
            self.assertNotIn(revoked_id, remaining_ids)

            # Repeating cleanup is safe and returns 0
            self.assertEqual(cleanup_expired_sessions(db, now=base_now), 0)
            self.assertEqual(db.scalar(select(func.count(User.id))), 1)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
