"""Isolated offline tests for Stage 5A HTTP security response headers."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.database.session import get_db
from backend.main import app


class TestSecurityHeaders(unittest.TestCase):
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

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        app.dependency_overrides.clear()

    def _assert_baseline_headers(self, headers) -> None:
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(
            headers.get("Referrer-Policy"),
            "strict-origin-when-cross-origin",
        )

    def test_baseline_headers_on_success_and_no_unnecessary_no_store(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "development"}, clear=False):
            client = TestClient(app, base_url="http://testserver")
            resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self._assert_baseline_headers(resp.headers)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertNotIn("Strict-Transport-Security", resp.headers)

    def test_headers_on_error_responses(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "development"}, clear=False):
            client = TestClient(app, base_url="http://testserver")
            resp = client.get("/nonexistent-route-check")
        self.assertEqual(resp.status_code, 404)
        self._assert_baseline_headers(resp.headers)
        self.assertNotIn("Strict-Transport-Security", resp.headers)

    def test_auth_endpoints_set_cache_control_no_store(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "development"}, clear=False):
            client = TestClient(app, base_url="http://testserver")
            resp = client.get("/api/auth/me")
        self.assertEqual(resp.status_code, 401)
        self._assert_baseline_headers(resp.headers)
        self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
        self.assertNotIn("Strict-Transport-Security", resp.headers)

    def test_hsts_absent_in_development_even_on_https(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "development"}, clear=False):
            client = TestClient(app, base_url="https://testserver")
            resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self._assert_baseline_headers(resp.headers)
        self.assertNotIn("Strict-Transport-Security", resp.headers)

    def test_hsts_absent_on_http_outside_development_and_ignores_forwarded_proto(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            client = TestClient(app, base_url="http://testserver")
            resp = client.get("/health", headers={"X-Forwarded-Proto": "https"})
        self.assertEqual(resp.status_code, 200)
        self._assert_baseline_headers(resp.headers)
        self.assertNotIn("Strict-Transport-Security", resp.headers)

    def test_hsts_present_only_on_confirmed_https_outside_development(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            client = TestClient(app, base_url="https://testserver")
            resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self._assert_baseline_headers(resp.headers)
        self.assertEqual(
            resp.headers.get("Strict-Transport-Security"),
            "max-age=31536000; includeSubDomains",
        )


if __name__ == "__main__":
    unittest.main()
