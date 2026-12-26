"""Isolated offline tests for GET /ready and /health compatibility."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import main as backend_main


class TestReadinessEndpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(backend_main.app)

    def test_liveness_health_remains_backward_compatible(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.json(),
            {"status": "healthy", "application": "AgentOS", "version": "0.1.0"},
        )

    def test_ready_returns_200_when_postgres_and_redis_available(self) -> None:
        with (
            patch.object(
                backend_main,
                "_check_postgres_readiness",
                return_value={"available": True, "status": "available", "error_type": None},
            ),
            patch.object(
                backend_main,
                "check_redis_availability",
                return_value={"available": True, "status": "available", "error_type": None},
            ),
        ):
            resp = self.client.get("/ready")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ready")
        self.assertEqual(body["checks"]["postgresql"]["status"], "available")
        self.assertEqual(body["checks"]["redis"]["status"], "available")
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(resp.headers.get("x-frame-options"), "DENY")

    def test_ready_returns_503_when_postgres_unavailable_without_secrets(self) -> None:
        with (
            patch.object(
                backend_main,
                "_check_postgres_readiness",
                return_value={
                    "available": False,
                    "status": "unavailable",
                    "error_type": "OperationalError",
                },
            ),
            patch.object(
                backend_main,
                "check_redis_availability",
                return_value={"available": True, "status": "available", "error_type": None},
            ),
        ):
            resp = self.client.get("/ready")

        self.assertEqual(resp.status_code, 503)
        body = resp.json()
        self.assertEqual(body["status"], "unavailable")
        self.assertEqual(body["checks"]["postgresql"]["error_type"], "OperationalError")
        self.assertNotIn("postgresql://", resp.text)
        self.assertNotIn("redis://", resp.text)

    def test_ready_returns_503_when_redis_unavailable(self) -> None:
        with (
            patch.object(
                backend_main,
                "_check_postgres_readiness",
                return_value={"available": True, "status": "available", "error_type": None},
            ),
            patch.object(
                backend_main,
                "check_redis_availability",
                return_value={
                    "available": False,
                    "status": "unavailable",
                    "error_type": "ConnectionError",
                },
            ),
        ):
            resp = self.client.get("/ready")

        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["status"], "unavailable")
        self.assertEqual(resp.json()["checks"]["redis"]["error_type"], "ConnectionError")


if __name__ == "__main__":
    unittest.main()
