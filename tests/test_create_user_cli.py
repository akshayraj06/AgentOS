"""Isolated offline unit tests for scripts/create_user.py (zero live PostgreSQL)."""

from __future__ import annotations

import contextlib
import io
import unittest

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from backend.models.database_models import Base, User
from scripts import create_user


class TestCreateUserCli(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def tearDown(self) -> None:
        self.engine.dispose()

    def _run(self, argv: list[str], passwords: list[str], inputs: list[str] | None = None):
        pw_iter = iter(passwords)
        in_iter = iter(inputs or [])
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = create_user.main(
                argv,
                session_factory=self.Session,
                password_fn=lambda _prompt: next(pw_iter),
                input_fn=lambda _prompt: next(in_iter),
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def test_creates_user_with_argon2_hash_and_no_secret_output(self) -> None:
        secret = "SuperStrongPass!99"
        code, out, err = self._run(
            ["--email", "  Alice@Example.COM ", "--role", "approver"],
            [secret, secret],
        )
        self.assertEqual(code, 0, err)
        self.assertIn("role=approver", out)
        self.assertIn("is_active=True", out)
        self.assertNotIn(secret, out)
        self.assertNotIn("$argon2", out)

        with self.Session() as db:
            user = db.scalar(select(User).where(User.email == "alice@example.com"))
            self.assertIsNotNone(user)
            self.assertEqual(user.role, "approver")
            self.assertTrue(user.is_active)
            self.assertTrue(user.password_hash.startswith("$argon2id$"))

    def test_rejects_duplicate_email(self) -> None:
        code1, _, _ = self._run(
            ["--email", "dup@example.com", "--role", "user"],
            ["StrongPass!1", "StrongPass!1"],
        )
        self.assertEqual(code1, 0)
        code2, _, err2 = self._run(
            ["--email", "DUP@example.com", "--role", "user"],
            ["StrongPass!2", "StrongPass!2"],
        )
        self.assertEqual(code2, 1)
        self.assertIn("already exists", err2)

    def test_admin_requires_explicit_confirmation(self) -> None:
        code_cancel, out_cancel, _ = self._run(
            ["--email", "admin@example.com", "--role", "admin"],
            [],
            inputs=["no"],
        )
        self.assertEqual(code_cancel, 1)
        self.assertIn("cancelled", out_cancel.lower())

        code_ok, out_ok, _ = self._run(
            ["--email", "admin@example.com", "--role", "admin"],
            ["AdminStrong!123", "AdminStrong!123"],
            inputs=["CREATE ADMIN"],
        )
        self.assertEqual(code_ok, 0)
        self.assertIn("role=admin", out_ok)

    def test_rejects_invalid_email_and_password_mismatch(self) -> None:
        code_bad_email, _, _ = self._run(["--email", "not-an-email"], [])
        self.assertEqual(code_bad_email, 2)

        code_short, _, err_short = self._run(
            ["--email", "u@example.com"], ["short", "short"]
        )
        self.assertEqual(code_short, 2)
        self.assertIn("at least 8", err_short)

        code_mismatch, _, err_mismatch = self._run(
            ["--email", "u@example.com"], ["StrongPass!1", "StrongPass!2"]
        )
        self.assertEqual(code_mismatch, 2)
        self.assertIn("do not match", err_mismatch)


if __name__ == "__main__":
    unittest.main()
