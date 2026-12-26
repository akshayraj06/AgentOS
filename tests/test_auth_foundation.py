"""Offline tests for Phase 10.11.6 Stage 1 authentication foundation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.models.database_models import User, UserSession
from backend.services.auth_service import (
    SESSION_COOKIE_NAME,
    AuthConfigurationError,
    create_user_session,
    get_app_env,
    hash_password,
    hash_session_token,
    is_auth_dev_bypass_enabled,
    is_secure_cookie,
    resolve_user_from_token,
    revoke_session_by_token,
    verify_password,
)


class TestAuthFoundation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_auth.db"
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
        self.client = TestClient(app)

        self.password = "Strong-Test-Password!987"
        self.email = "alice@example.com"
        self.inactive_email = "inactive@example.com"

        db = self.SessionLocal()
        try:
            self.active_user = User(
                email=self.email,
                password_hash=hash_password(self.password),
                is_active=True,
            )
            self.inactive_user = User(
                email=self.inactive_email,
                password_hash=hash_password(self.password),
                is_active=False,
            )
            db.add_all([self.active_user, self.inactive_user])
            db.commit()
            db.refresh(self.active_user)
            db.refresh(self.inactive_user)
        finally:
            db.close()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        app.dependency_overrides.clear()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def test_password_hashing_and_verification(self) -> None:
        hashed = hash_password(self.password)
        self.assertNotEqual(hashed, self.password)
        self.assertIn("argon2", hashed.lower())
        self.assertTrue(verify_password(self.password, hashed))
        self.assertFalse(verify_password("wrong-password", hashed))
        self.assertFalse(verify_password("", hashed))
        self.assertFalse(verify_password(self.password, "not-a-valid-hash"))

    def test_login_sets_httponly_cookie_stores_only_hash_and_me_works(self) -> None:
        with patch.dict("os.environ", {"APP_ENV": "development"}, clear=False):
            resp = self.client.post(
                "/api/auth/login",
                json={"email": "  Alice@Example.COM ", "password": self.password},
            )
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        body = resp.json()
        self.assertEqual(body["email"], self.email)
        self.assertTrue(body["is_active"])
        self.assertNotIn("password", body)
        self.assertNotIn("password_hash", body)
        self.assertNotIn("token", body)

        set_cookie = resp.headers.get("set-cookie", "")
        self.assertIn(f"{SESSION_COOKIE_NAME}=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=lax", set_cookie)

        raw_token = resp.cookies.get(SESSION_COOKIE_NAME)
        self.assertIsNotNone(raw_token)
        assert raw_token is not None
        self.assertNotIn(raw_token, resp.text)

        # Database stores ONLY the SHA-256 hash, never the raw token.
        db = self.SessionLocal()
        try:
            row = db.scalar(select(UserSession))
            self.assertIsNotNone(row)
            assert row is not None
            self.assertNotEqual(row.token_hash, raw_token)
            self.assertEqual(row.token_hash, hash_session_token(raw_token))
        finally:
            db.close()

        me_resp = self.client.get("/api/auth/me")
        self.assertEqual(me_resp.status_code, 200)
        self.assertEqual(me_resp.json()["email"], self.email)
        self.assertNotIn("password_hash", me_resp.json())

    def test_invalid_login_and_inactive_user_return_401(self) -> None:
        r_wrong_pw = self.client.post(
            "/api/auth/login",
            json={"email": self.email, "password": "incorrect"},
        )
        r_unknown = self.client.post(
            "/api/auth/login",
            json={"email": "nobody@example.com", "password": self.password},
        )
        r_inactive = self.client.post(
            "/api/auth/login",
            json={"email": self.inactive_email, "password": self.password},
        )
        for r in (r_wrong_pw, r_unknown, r_inactive):
            self.assertEqual(r.status_code, 401)
            self.assertEqual(r.json()["detail"], r_wrong_pw.json()["detail"])

    def test_missing_expired_and_revoked_sessions_return_401(self) -> None:
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)

        db = self.SessionLocal()
        try:
            past = datetime.now(timezone.utc) - timedelta(hours=2)
            _expired_row, expired_token = create_user_session(
                db, self.active_user.id, ttl_seconds=60, now=past
            )
            _revoked_row, revoked_token = create_user_session(db, self.active_user.id)
            self.assertTrue(revoke_session_by_token(db, revoked_token))
            self.assertIsNone(resolve_user_from_token(db, expired_token))
            self.assertIsNone(resolve_user_from_token(db, revoked_token))
        finally:
            db.close()

        c1 = TestClient(app)
        c1.cookies.set(SESSION_COOKIE_NAME, expired_token)
        self.assertEqual(c1.get("/api/auth/me").status_code, 401)

        c2 = TestClient(app)
        c2.cookies.set(SESSION_COOKIE_NAME, revoked_token)
        self.assertEqual(c2.get("/api/auth/me").status_code, 401)

    def test_logout_revokes_session_and_clears_cookie(self) -> None:
        with patch.dict("os.environ", {"APP_ENV": "development"}, clear=False):
            login_resp = self.client.post(
                "/api/auth/login",
                json={"email": self.email, "password": self.password},
            )
        self.assertEqual(login_resp.status_code, 200)
        token = login_resp.cookies.get(SESSION_COOKIE_NAME)
        assert token is not None

        logout_resp = self.client.post(
            "/api/auth/logout",
            headers={"Origin": "http://testserver"},
        )
        self.assertEqual(logout_resp.status_code, 200)
        self.assertEqual(logout_resp.json()["message"], "Logged out.")

        db = self.SessionLocal()
        try:
            row = db.scalar(
                select(UserSession).where(
                    UserSession.token_hash == hash_session_token(token)
                )
            )
            self.assertIsNotNone(row)
            assert row is not None
            self.assertIsNotNone(row.revoked_at)
        finally:
            db.close()

        # Replaying the revoked cookie must return 401.
        replay = TestClient(app)
        replay.cookies.set(SESSION_COOKIE_NAME, token)
        self.assertEqual(replay.get("/api/auth/me").status_code, 401)

    def test_dev_bypass_and_secure_cookie_fail_closed(self) -> None:
        with patch.dict("os.environ", {"APP_ENV": "", "AUTH_DEV_BYPASS": ""}, clear=False):
            self.assertEqual(get_app_env(), "production")
            self.assertFalse(is_auth_dev_bypass_enabled())
            self.assertTrue(is_secure_cookie())

        with patch.dict(
            "os.environ",
            {"APP_ENV": "development", "AUTH_DEV_BYPASS": "true"},
            clear=False,
        ):
            self.assertTrue(is_auth_dev_bypass_enabled())
            self.assertFalse(is_secure_cookie())

        with patch.dict(
            "os.environ",
            {"APP_ENV": "development", "AUTH_DEV_BYPASS": "false"},
            clear=False,
        ):
            self.assertFalse(is_auth_dev_bypass_enabled())

        with patch.dict(
            "os.environ",
            {"APP_ENV": "production", "AUTH_DEV_BYPASS": "true"},
            clear=False,
        ):
            with self.assertRaises(AuthConfigurationError):
                is_auth_dev_bypass_enabled()

        with patch.dict(
            "os.environ",
            {"APP_ENV": "staging", "AUTH_DEV_BYPASS": "true"},
            clear=False,
        ):
            with self.assertRaises(AuthConfigurationError):
                is_auth_dev_bypass_enabled()

        with patch.dict(
            "os.environ",
            {"APP_ENV": "development", "AUTH_DEV_BYPASS": "yes"},
            clear=False,
        ):
            with self.assertRaises(AuthConfigurationError):
                is_auth_dev_bypass_enabled()

    def test_production_login_sets_secure_cookie(self) -> None:
        with patch.dict("os.environ", {"APP_ENV": "production"}, clear=False):
            resp = self.client.post(
                "/api/auth/login",
                json={"email": self.email, "password": self.password},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Secure", resp.headers.get("set-cookie", ""))


if __name__ == "__main__":
    unittest.main()
