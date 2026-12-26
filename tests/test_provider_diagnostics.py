"""Offline tests for GET /health/providers read-only provider diagnostics."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.llm_service import (
    LLMServiceError,
    generate_response,
    record_provider_failure,
    reset_provider_diagnostics,
)


class _FakeProviderError(Exception):
    def __init__(self, code: int, status: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.response_json = {
            "error": {"code": code, "status": status, "message": message}
        }
        self.response = SimpleNamespace(status_code=code, headers={})


class TestProviderDiagnosticsEndpoint(unittest.TestCase):
    """Verify safe configuration reporting, unknown availability, and redaction."""

    def setUp(self) -> None:
        reset_provider_diagnostics()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        reset_provider_diagnostics()

    def test_existing_health_endpoint_contract_unchanged(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.json(),
            {
                "status": "healthy",
                "application": "AgentOS",
                "version": "0.1.0",
            },
        )

    def test_unconfigured_providers_report_not_configured_and_unknown(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "",
                    "GEMINI_MODEL": "",
                    "OPENROUTER_ENABLED": "false",
                    "OPENROUTER_API_KEY": "",
                    "OPENROUTER_MODEL": "",
                },
                clear=False,
            ),
            patch("backend.services.llm_service.ChatGoogleGenerativeAI") as gem_cls,
            patch("backend.services.llm_service.ChatOpenRouter") as or_cls,
        ):
            resp = self.client.get("/health/providers")

        self.assertEqual(resp.status_code, 200)
        gem_cls.assert_not_called()
        or_cls.assert_not_called()
        self.assertEqual(
            resp.json(),
            {
                "primary_provider": "gemini",
                "gemini": {
                    "status": "not_configured",
                    "api_key_configured": False,
                    "model": "gemini-3.5-flash",
                    "availability": "unknown",
                    "last_failure_category": None,
                },
                "openrouter": {
                    "status": "not_configured",
                    "fallback_enabled": False,
                    "api_key_configured": False,
                    "model": None,
                    "availability": "unknown",
                    "last_failure_category": None,
                },
            },
        )

    def test_configured_providers_report_unknown_availability_and_no_secrets(
        self,
    ) -> None:
        gem_key = "AIzaSySecretGeminiDiagKey00001"
        or_key = "sk-or-v1-secretopenrouterdiag0001"
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": gem_key,
                    "GEMINI_MODEL": "gemini-3.5-flash",
                    "OPENROUTER_ENABLED": "true",
                    "OPENROUTER_API_KEY": or_key,
                    "OPENROUTER_MODEL": "openrouter/free",
                },
                clear=False,
            ),
        ):
            resp = self.client.get("/health/providers")

        self.assertEqual(resp.status_code, 200)
        raw_body = resp.text
        self.assertNotIn(gem_key, raw_body)
        self.assertNotIn(or_key, raw_body)
        data = resp.json()
        self.assertEqual(data["gemini"]["status"], "configured")
        self.assertEqual(data["gemini"]["availability"], "unknown")
        self.assertEqual(data["openrouter"]["status"], "configured")
        self.assertTrue(data["openrouter"]["fallback_enabled"])
        self.assertEqual(data["openrouter"]["availability"], "unknown")

    def test_quota_failure_records_category_without_exposing_raw_message(self) -> None:
        fake_gem_key = "AIzaSyLeakTestGemini999999"
        fake_or_key = "sk-or-v1-leaktestopenrouter999999"

        gem_client = MagicMock()
        gem_client.invoke.side_effect = _FakeProviderError(
            429, "RESOURCE_EXHAUSTED", f"quota exhausted {fake_gem_key}"
        )
        or_client = MagicMock()
        or_client.invoke.side_effect = _FakeProviderError(
            429,
            "TOO_MANY_REQUESTS",
            f"Rate limit exceeded: free-models-per-day {fake_or_key}",
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": fake_gem_key,
                    "GEMINI_MODEL": "gemini-3.5-flash",
                    "GEMINI_FALLBACK_MODEL": "",
                    "OPENROUTER_ENABLED": "true",
                    "OPENROUTER_API_KEY": fake_or_key,
                    "OPENROUTER_MODEL": "openrouter/free",
                    "LLM_MAX_RETRIES": "2",
                    "LLM_RETRY_BASE_DELAY": "0",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gem_client,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_client,
            ),
        ):
            with self.assertRaises(LLMServiceError):
                generate_response("Hello")
            resp = self.client.get("/health/providers")

        self.assertEqual(resp.status_code, 200)
        self.assertNotIn(fake_gem_key, resp.text)
        self.assertNotIn(fake_or_key, resp.text)
        self.assertNotIn("free-models-per-day", resp.text)
        data = resp.json()
        self.assertEqual(data["gemini"]["last_failure_category"], "quota_exhausted")
        self.assertEqual(data["openrouter"]["last_failure_category"], "quota_exhausted")

    def test_other_failure_categories(self) -> None:
        self.assertEqual(
            record_provider_failure(
                "gemini", _FakeProviderError(401, "UNAUTHENTICATED", "bad key")
            ),
            "auth_error",
        )
        self.assertEqual(
            record_provider_failure(
                "openrouter", _FakeProviderError(503, "UNAVAILABLE", "overloaded")
            ),
            "server_error",
        )


if __name__ == "__main__":
    unittest.main()
