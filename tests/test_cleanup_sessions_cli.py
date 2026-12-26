"""Isolated offline tests for Stage 6B.2 scripts/cleanup_sessions.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from backend.database.session import Base, create_db_engine
from backend.models.database_models import User, UserSession
from backend.services.auth_service import (
    create_user_session,
    hash_password,
    revoke_session_by_token,
)
from scripts import cleanup_sessions


class TestCleanupSessionsCLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_cleanup_cli.db"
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
                email="cli@example.com",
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

    def _seed_mixed_sessions(self) -> tuple[str, int]:
        now = datetime.now(timezone.utc)
        db = self.SessionLocal()
        try:
            create_user_session(db, self.user.id, ttl_seconds=60, now=now - timedelta(hours=2))
            _, rev_tok = create_user_session(db, self.user.id, ttl_seconds=3600, now=now)
            revoke_session_by_token(db, rev_tok, now=now)
            active_row, _ = create_user_session(db, self.user.id, ttl_seconds=3600, now=now)
            return active_row.id, 2
        finally:
            db.close()

    def test_default_and_explicit_dry_run_count_without_modifying(self) -> None:
        active_id, expected_eligible = self._seed_mixed_sessions()
        closed_flags: list[bool] = []

        def tracked_factory():
            session = self.SessionLocal()
            original_close = session.close

            def wrapped_close():
                closed_flags.append(True)
                original_close()

            session.close = wrapped_close  # type: ignore[method-assign]
            return session

        for argv in ([], ["--dry-run"]):
            stdout = io.StringIO()
            with (
                patch("scripts.cleanup_sessions.cleanup_expired_sessions") as mock_cleanup,
                redirect_stdout(stdout),
            ):
                rc = cleanup_sessions.main(argv, session_factory=tracked_factory)
            self.assertEqual(rc, 0)
            mock_cleanup.assert_not_called()
            out = stdout.getvalue()
            self.assertIn(f"Eligible expired/revoked sessions: {expected_eligible}", out)
            self.assertIn("Dry run complete. No database changes were made.", out)

        self.assertEqual(len(closed_flags), 2)
        db = self.SessionLocal()
        try:
            self.assertEqual(db.scalar(select(func.count(UserSession.id))), 3)
            self.assertIsNotNone(db.get(UserSession, active_id))
        finally:
            db.close()

    def test_apply_invokes_cleanup_once_and_preserves_active_session(self) -> None:
        active_id, expected_deleted = self._seed_mixed_sessions()
        stdout = io.StringIO()
        with (
            patch(
                "scripts.cleanup_sessions.cleanup_expired_sessions",
                wraps=cleanup_sessions.cleanup_expired_sessions,
            ) as spy_cleanup,
            redirect_stdout(stdout),
        ):
            rc = cleanup_sessions.main(["--apply"], session_factory=self.SessionLocal)

        self.assertEqual(rc, 0)
        spy_cleanup.assert_called_once()
        self.assertIn(f"Deleted expired/revoked sessions: {expected_deleted}", stdout.getvalue())

        db = self.SessionLocal()
        try:
            self.assertEqual(list(db.scalars(select(UserSession.id)).all()), [active_id])
        finally:
            db.close()

    def test_empty_database_returns_zero_in_both_modes(self) -> None:
        out_dry = io.StringIO()
        with redirect_stdout(out_dry):
            self.assertEqual(
                cleanup_sessions.main([], session_factory=self.SessionLocal), 0
            )
        self.assertIn("Eligible expired/revoked sessions: 0", out_dry.getvalue())

        out_apply = io.StringIO()
        with redirect_stdout(out_apply):
            self.assertEqual(
                cleanup_sessions.main(["--apply"], session_factory=self.SessionLocal), 0
            )
        self.assertIn("Deleted expired/revoked sessions: 0", out_apply.getvalue())

    def test_database_error_returns_nonzero_hides_secret_and_closes_session(self) -> None:
        secret = "SUPER_SECRET_DB_PASSWORD_999"
        fake_db = MagicMock()
        fake_db.scalar.side_effect = OperationalError(
            "SELECT", {}, Exception(f"postgresql://user:{secret}@db:5432/agentos")
        )
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            rc = cleanup_sessions.main([], session_factory=lambda: fake_db)

        self.assertEqual(rc, 1)
        err_text = stderr.getvalue()
        self.assertIn("database error", err_text.lower())
        self.assertNotIn(secret, err_text)
        fake_db.rollback.assert_called_once()
        fake_db.close.assert_called_once()

    def test_invalid_arguments_rejected_by_argparse(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            cleanup_sessions.main(["--invalid-flag"], session_factory=self.SessionLocal)
        self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
