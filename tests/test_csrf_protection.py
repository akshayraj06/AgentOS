"""Isolated offline tests for Stage 5B fail-closed CSRF Origin/Referer protection."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api.auth import get_current_user
from backend.database.session import get_db
from backend.main import app
from backend.middleware.security import parse_origin
from backend.services.auth_service import SESSION_COOKIE_NAME


class TestCSRFProtection(unittest.TestCase):
    def setUp(self) -> None:
        self._patches = [
            patch("backend.main.init_checkpointer"),
            patch("backend.main.close_checkpointer"),
        ]
        for p in self._patches:
            p.start()

        def override_get_db():
            yield MagicMock()

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_current_user] = lambda: MagicMock(
            id="00000000-0000-0000-0000-0000000000c1",
            email="csrf-user@example.com",
            role="user",
            is_active=True,
            created_at="2026-12-26T00:00:00+00:00",
        )

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        app.dependency_overrides.clear()

    def _cookie_client(self, base_url: str = "http://127.0.0.1:8000") -> TestClient:
        client = TestClient(app, base_url=base_url)
        client.cookies.set(SESSION_COOKIE_NAME, "dummy-session-cookie-value")
        return client

    def test_parse_origin_normalizes_ports_and_rejects_unsafe_values(self) -> None:
        self.assertEqual(
            parse_origin("HTTPS://Example.COM"),
            ("https", "example.com", 443),
        )
        self.assertEqual(
            parse_origin("http://127.0.0.1:8000/api/auth/logout"),
            ("http", "127.0.0.1", 8000),
        )
        self.assertIsNone(parse_origin(None))
        self.assertIsNone(parse_origin("null"))
        self.assertIsNone(parse_origin("*"))
        self.assertIsNone(parse_origin("https://*.example.com"))
        self.assertIsNone(parse_origin("javascript:alert(1)"))

    def test_same_origin_post_accepted_and_gets_security_headers(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            with patch("backend.api.auth.revoke_session_by_token"):
                client = self._cookie_client()
                resp = client.post(
                    "/api/auth/logout",
                    headers={"Origin": "http://127.0.0.1:8000"},
                )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(resp.headers.get("Cache-Control"), "no-store")

    def test_cross_origin_post_rejected_with_403_and_ignores_forwarded_host(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            client = self._cookie_client()
            resp = client.post(
                "/api/auth/logout",
                headers={
                    "Origin": "https://evil.example.com",
                    "X-Forwarded-Host": "evil.example.com",
                    "X-Forwarded-Proto": "https",
                },
            )
        self.assertEqual(resp.status_code, 403)
        self.assertIn("CSRF", resp.json()["detail"])
        self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(resp.headers.get("Cache-Control"), "no-store")

    def test_same_origin_referer_accepted_when_origin_absent(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            with patch("backend.api.auth.revoke_session_by_token"):
                client = self._cookie_client()
                resp = client.post(
                    "/api/auth/logout",
                    headers={"Referer": "http://127.0.0.1:8000/dashboard"},
                )
        self.assertEqual(resp.status_code, 200)

    def test_cross_origin_referer_rejected_with_403(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            client = self._cookie_client()
            resp = client.post(
                "/api/auth/logout",
                headers={"Referer": "https://attacker.example.org/phish"},
            )
        self.assertEqual(resp.status_code, 403)

    def test_invalid_origin_does_not_fall_back_to_referer(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            client = self._cookie_client()
            resp = client.post(
                "/api/auth/logout",
                headers={
                    "Origin": "null",
                    "Referer": "http://127.0.0.1:8000/dashboard",
                },
            )
        self.assertEqual(resp.status_code, 403)

    def test_missing_origin_and_referer_rejected_for_cookie_authenticated_unsafe(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            client = self._cookie_client()
            resp = client.post("/api/auth/logout")
        self.assertEqual(resp.status_code, 403)
        self.assertIn("missing Origin or Referer", resp.json()["detail"])

    def test_safe_methods_unaffected_without_origin_or_referer(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            client = self._cookie_client()
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/api/auth/me").status_code, 200)

    def test_unauthenticated_login_remains_usable_without_csrf_headers(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            with patch("backend.api.auth.authenticate_user", return_value=None):
                client = TestClient(app, base_url="http://127.0.0.1:8000")
                resp = client.post(
                    "/api/auth/login",
                    json={"email": "nobody@example.com", "password": "wrong"},
                )
        # Reaches auth endpoint and returns 401 (not blocked with 403 CSRF)
        self.assertEqual(resp.status_code, 401)

    def test_vite_dev_proxy_origin_allowed_only_in_development(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "development"}, clear=False):
            with patch("backend.api.auth.revoke_session_by_token"):
                dev_client = self._cookie_client()
                dev_resp = dev_client.post(
                    "/api/auth/logout",
                    headers={"Origin": "http://127.0.0.1:5173"},
                )
        self.assertEqual(dev_resp.status_code, 200)

        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            prod_client = self._cookie_client()
            prod_resp = prod_client.post(
                "/api/auth/logout",
                headers={"Origin": "http://127.0.0.1:5173"},
            )
        self.assertEqual(prod_resp.status_code, 403)


if __name__ == "__main__":
    unittest.main()
