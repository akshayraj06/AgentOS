"""Regression tests for database configuration errors during FastAPI dependency injection."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.database.config import DatabaseConfigurationError
from backend.main import app


class TestDatabaseDependencyErrorHandling(unittest.TestCase):
    """Ensure DatabaseConfigurationError in Depends(get_db) returns 503, not 500."""

    def setUp(self) -> None:
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_create_conversation_returns_503_on_database_configuration_error(
        self,
    ) -> None:
        """Placeholder/missing DATABASE_URL in get_db returns safe 503 JSON, not 500."""
        message = (
            "DATABASE_URL still contains the placeholder 'YOUR_PASSWORD'. "
            "Update .env with your PostgreSQL password."
        )
        with patch(
            "backend.database.session.get_session_factory",
            side_effect=DatabaseConfigurationError(message),
        ):
            response = self.client.post(
                "/api/conversations",
                json={"title": "AgentOS Gemini Memory Test"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": message})


if __name__ == "__main__":
    unittest.main()
