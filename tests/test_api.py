"""API endpoint tests for the AgentOS FastAPI backend."""

import unittest

from fastapi.testclient import TestClient

from backend.main import app


class TestAgentOSAPI(unittest.TestCase):
    """Verify root and health endpoints for AgentOS."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create a shared TestClient instance for the FastAPI app."""
        cls.client = TestClient(app)

    def test_root_endpoint(self) -> None:
        """GET / returns 200 OK with a welcome message."""
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("message", data)
        self.assertIn("AgentOS", data["message"])
        self.assertEqual(data.get("docs"), "/docs")
        self.assertEqual(data.get("health"), "/health")

    def test_health_endpoint(self) -> None:
        """GET /health returns 200 OK with expected health payload."""
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "healthy",
                "application": "AgentOS",
                "version": "0.1.0",
            },
        )


if __name__ == "__main__":
    unittest.main()
