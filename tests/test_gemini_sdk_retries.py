"""Offline regression tests for Gemini SDK retry disabling and HTTP 504 deadline mapping."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api.auth import get_current_user
from backend.main import app
from backend.services.llm_service import (
    DEFAULT_GEMINI_MODEL,
    get_chat_model,
    is_workflow_deadline_error_message,
)


class TestGeminiSDKRetryConfiguration(unittest.TestCase):
    """Verify real Google GenAI client retry_options without making network calls."""

    def test_gemini_max_retries_zero_configures_attempts_one_on_real_client(
        self,
    ) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeSdkRetryCheck00001",
                    "GEMINI_MODEL": DEFAULT_GEMINI_MODEL,
                    "LLM_REQUEST_TIMEOUT": "30",
                },
                clear=False,
            ),
        ):
            chat_model = get_chat_model(provider="gemini", max_retries=0)

        self.assertEqual(chat_model.timeout, 30.0)
        self.assertEqual(chat_model.max_retries, 0)
        http_opts = chat_model.client._api_client._http_options
        self.assertIsNotNone(http_opts.retry_options)
        self.assertEqual(http_opts.retry_options.attempts, 1)
        self.assertEqual(
            chat_model.client._api_client._retry.stop.max_attempt_number,
            1,
        )
        self.assertEqual(http_opts.api_version, "v1beta")
        self.assertIn(
            "langchain-google-genai",
            http_opts.headers.get("user-agent", ""),
        )

    def test_gemini_nonzero_retries_retains_intended_behavior(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeSdkRetryCheck00002",
                    "GEMINI_MODEL": DEFAULT_GEMINI_MODEL,
                    "LLM_REQUEST_TIMEOUT": "30",
                },
                clear=False,
            ),
        ):
            chat_model = get_chat_model(provider="gemini", max_retries=2)

        self.assertEqual(chat_model.timeout, 30.0)
        self.assertEqual(chat_model.max_retries, 2)
        # Should NOT force attempts=1 when caller explicitly asked for retries > 0.
        self.assertIsNone(chat_model.client._api_client._http_options.retry_options)

    def test_openrouter_configuration_remains_unchanged(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "openrouter",
                    "OPENROUTER_API_KEY": "sk-or-v1-fakeopenroutercheck0001",
                    "OPENROUTER_MODEL": "openrouter/free",
                    "LLM_REQUEST_TIMEOUT": "30",
                },
                clear=False,
            ),
            patch("backend.services.llm_service.ChatOpenRouter") as mock_or_cls,
        ):
            get_chat_model(provider="openrouter", max_retries=0)

        mock_or_cls.assert_called_once_with(
            model="openrouter/free",
            api_key="sk-or-v1-fakeopenroutercheck0001",
            temperature=0.0,
            timeout=30000,
            max_retries=0,
        )


class TestSupervisorHTTP504Mapping(unittest.TestCase):
    """Verify deadline -> 504, provider error -> 502, config error -> 503."""

    def setUp(self) -> None:
        self.client = TestClient(app)
        self.user = MagicMock(
            id="00000000-0000-0000-0000-0000000000d2",
            role="user",
            is_active=True,
        )
        app.dependency_overrides[get_current_user] = lambda: self.user

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_deadline_message_helper_is_strict(self) -> None:
        self.assertTrue(
            is_workflow_deadline_error_message(
                "Supervisor workflow deadline exceeded while waiting for LLM provider. (attempts=2)"
            )
        )
        self.assertFalse(
            is_workflow_deadline_error_message(
                "Failed to get a response from Gemini (GoogleAPIError)."
            )
        )
        self.assertFalse(
            is_workflow_deadline_error_message("GOOGLE_API_KEY is not configured.")
        )

    def test_supervisor_returns_504_on_workflow_deadline_exceeded(self) -> None:
        deadline_state = {
            "user_query": "Test",
            "status": "failed",
            "error": (
                "Supervisor workflow deadline exceeded while waiting for LLM provider. "
                "(attempts=2)"
            ),
        }
        with patch(
            "backend.api.supervisor.run_supervisor_workflow",
            return_value=deadline_state,
        ):
            resp = self.client.post(
                "/api/agents/supervisor",
                json={"query": "Test deadline 504"},
            )
        self.assertEqual(resp.status_code, 504)
        self.assertIn("Supervisor workflow deadline exceeded", resp.json()["detail"])

    def test_supervisor_returns_502_on_upstream_provider_error(self) -> None:
        provider_error_state = {
            "user_query": "Test",
            "status": "failed",
            "error": "Failed to get a response from Gemini (GoogleAPIError).",
        }
        with patch(
            "backend.api.supervisor.run_supervisor_workflow",
            return_value=provider_error_state,
        ):
            resp = self.client.post(
                "/api/agents/supervisor",
                json={"query": "Test provider 502"},
            )
        self.assertEqual(resp.status_code, 502)

    def test_supervisor_returns_503_on_configuration_error(self) -> None:
        config_error_state = {
            "user_query": "Test",
            "status": "failed",
            "error": "GOOGLE_API_KEY is not configured.",
        }
        with patch(
            "backend.api.supervisor.run_supervisor_workflow",
            return_value=config_error_state,
        ):
            resp = self.client.post(
                "/api/agents/supervisor",
                json={"query": "Test config 503"},
            )
        self.assertEqual(resp.status_code, 503)


if __name__ == "__main__":
    unittest.main()
