"""Mocked unit tests for Gemini retry, backoff, fallback, and permanent-error handling."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from backend.agents.research_agent import run_research_agent
from backend.services.llm_service import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_MAX_TOTAL_RETRY_TIME,
    DEFAULT_LLM_REQUEST_TIMEOUT,
    DEFAULT_LLM_RETRY_BASE_DELAY,
    LLMConfigurationError,
    LLMServiceError,
    generate_response,
    get_fallback_model,
    get_max_total_retry_time,
    get_request_timeout,
    get_retry_base_delay,
    invoke_with_resilience,
    is_retryable_provider_error,
    list_available_gemini_models,
)


class _FakeGoogleError(Exception):
    """Stand-in matching google.genai.errors.APIError / ServerError / ClientError."""

    def __init__(
        self,
        code: int,
        status: str,
        message: str,
        headers: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.response_json = {
            "error": {
                "code": code,
                "status": status,
                "message": message,
            }
        }
        self.response = SimpleNamespace(status_code=code, headers=headers or {})


class TestGeminiResilienceConfig(unittest.TestCase):
    """Verify default and validated resilience configuration settings."""

    def test_recommended_defaults(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "LLM_REQUEST_TIMEOUT": "",
                    "LLM_MAX_TOTAL_RETRY_TIME": "",
                    "LLM_RETRY_BASE_DELAY": "",
                    "GEMINI_FALLBACK_MODEL": "",
                },
                clear=False,
            ),
        ):
            self.assertEqual(get_request_timeout(), DEFAULT_LLM_REQUEST_TIMEOUT)
            self.assertEqual(get_request_timeout(), 30.0)
            self.assertEqual(get_max_total_retry_time(), DEFAULT_LLM_MAX_TOTAL_RETRY_TIME)
            self.assertEqual(get_max_total_retry_time(), 90.0)
            self.assertEqual(get_retry_base_delay(), DEFAULT_LLM_RETRY_BASE_DELAY)
            self.assertEqual(get_retry_base_delay(), 1.0)
            self.assertIsNone(get_fallback_model("gemini"))

    def test_fallback_disabled_when_identical_to_primary(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GEMINI_MODEL": "gemini-3.5-flash",
                    "GEMINI_FALLBACK_MODEL": "gemini-3.5-flash",
                },
                clear=False,
            ),
        ):
            self.assertIsNone(get_fallback_model("gemini"))

    def test_invalid_retry_time_and_delay_raise_config_error(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, {"LLM_MAX_TOTAL_RETRY_TIME": "0"}, clear=False),
        ):
            with self.assertRaises(LLMConfigurationError):
                get_max_total_retry_time()

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, {"LLM_RETRY_BASE_DELAY": "-1"}, clear=False),
        ):
            with self.assertRaises(LLMConfigurationError):
                get_retry_base_delay()

    def test_retryable_vs_permanent_classification(self) -> None:
        self.assertTrue(
            is_retryable_provider_error(_FakeGoogleError(503, "UNAVAILABLE", "high demand"))
        )
        self.assertTrue(
            is_retryable_provider_error(_FakeGoogleError(500, "INTERNAL", "server error"))
        )
        self.assertTrue(
            is_retryable_provider_error(_FakeGoogleError(429, "RESOURCE_EXHAUSTED", "quota"))
        )
        self.assertTrue(is_retryable_provider_error(TimeoutError("deadline")))

        self.assertFalse(
            is_retryable_provider_error(_FakeGoogleError(400, "INVALID_ARGUMENT", "bad req"))
        )
        self.assertFalse(
            is_retryable_provider_error(_FakeGoogleError(401, "UNAUTHENTICATED", "bad key"))
        )
        self.assertFalse(
            is_retryable_provider_error(_FakeGoogleError(403, "PERMISSION_DENIED", "denied"))
        )
        self.assertFalse(
            is_retryable_provider_error(_FakeGoogleError(404, "NOT_FOUND", "missing model"))
        )


class TestGeminiResilienceBehavior(unittest.TestCase):
    """Verify exponential backoff, fallback, permanent errors, and SDK max_retries=0."""

    def test_503_retries_with_backoff_and_succeeds(self) -> None:
        client = MagicMock()
        client.invoke.side_effect = [
            _FakeGoogleError(503, "UNAVAILABLE", "high demand"),
            _FakeGoogleError(503, "UNAVAILABLE", "still overloaded"),
            AIMessage(content="Recovered on attempt 3."),
        ]

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeResilienceKey00001",
                    "GEMINI_FALLBACK_MODEL": "",
                    "LLM_MAX_RETRIES": "2",
                    "LLM_MAX_TOTAL_RETRY_TIME": "90",
                    "LLM_RETRY_BASE_DELAY": "1",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=client,
            ) as mock_cls,
            patch("backend.services.llm_service.time.sleep") as mock_sleep,
        ):
            result = generate_response("Hello Gemini")

        self.assertEqual(result, "Recovered on attempt 3.")
        self.assertEqual(client.invoke.call_count, 3)
        # SDK retries must be disabled to prevent double retries; client is rebuilt
        # per attempt so timeout is recalculated from remaining workflow budget.
        self.assertEqual(mock_cls.call_count, 3)
        for call in mock_cls.call_args_list:
            self.assertEqual(
                call.kwargs,
                {
                    "model": DEFAULT_GEMINI_MODEL,
                    "google_api_key": "AIzaSyFakeResilienceKey00001",
                    "temperature": 0.0,
                    "timeout": 30.0,
                    "max_retries": 0,
                },
            )
        self.assertEqual(mock_sleep.call_args_list[0].args[0], 1.0)
        self.assertEqual(mock_sleep.call_args_list[1].args[0], 2.0)

    def test_fallback_model_succeeds_after_primary_503_exhaustion(self) -> None:
        primary_client = MagicMock()
        primary_client.invoke.side_effect = _FakeGoogleError(
            503, "UNAVAILABLE", "high demand"
        )
        fallback_client = MagicMock()
        fallback_client.invoke.return_value = AIMessage(content="Fallback succeeded.")

        def make_client(**kwargs):
            if kwargs["model"] == "gemini-fallback-test":
                return fallback_client
            return primary_client

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeResilienceKey00002",
                    "GEMINI_MODEL": "gemini-3.5-flash",
                    "GEMINI_FALLBACK_MODEL": "gemini-fallback-test",
                    "LLM_MAX_RETRIES": "1",
                    "LLM_MAX_TOTAL_RETRY_TIME": "90",
                    "LLM_RETRY_BASE_DELAY": "0.5",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                side_effect=make_client,
            ),
            patch("backend.services.llm_service.time.sleep"),
        ):
            result = generate_response("Summarize AI")

        self.assertEqual(result, "Fallback succeeded.")
        self.assertEqual(primary_client.invoke.call_count, 2)
        self.assertEqual(fallback_client.invoke.call_count, 1)

    def test_primary_and_fallback_failure_returns_safe_error(self) -> None:
        fake_key = "AIzaSyDoNotLeakThisKey123456"
        failing_client = MagicMock()
        failing_client.invoke.side_effect = _FakeGoogleError(
            503,
            "UNAVAILABLE",
            f"Overloaded {fake_key}",
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": fake_key,
                    "OPENROUTER_API_KEY": "",
                    "GEMINI_MODEL": "gemini-3.5-flash",
                    "GEMINI_FALLBACK_MODEL": "gemini-fallback-test",
                    "LLM_MAX_RETRIES": "1",
                    "LLM_MAX_TOTAL_RETRY_TIME": "90",
                    "LLM_RETRY_BASE_DELAY": "0",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=failing_client,
            ),
            patch("backend.services.llm_service.time.sleep"),
        ):
            with self.assertRaises(LLMServiceError) as ctx:
                generate_response("Hello")

        message = str(ctx.exception)
        self.assertIn("http_status=503", message)
        self.assertIn("api_status=UNAVAILABLE", message)
        self.assertIn("attempts=4", message)
        self.assertNotIn(fake_key, message)

    def test_permanent_error_fails_fast_without_retry_or_fallback(self) -> None:
        for code, status in (
            (400, "INVALID_ARGUMENT"),
            (401, "UNAUTHENTICATED"),
            (403, "PERMISSION_DENIED"),
            (404, "NOT_FOUND"),
        ):
            with self.subTest(code=code):
                client = MagicMock()
                client.invoke.side_effect = _FakeGoogleError(code, status, "permanent")
                with (
                    patch("backend.services.llm_service.load_dotenv"),
                    patch.dict(
                        os.environ,
                        {
                            "LLM_PROVIDER": "gemini",
                            "GOOGLE_API_KEY": "AIzaSyFakeResilienceKey00003",
                            "GEMINI_FALLBACK_MODEL": "gemini-fallback-test",
                            "LLM_MAX_RETRIES": "2",
                        },
                        clear=False,
                    ),
                    patch(
                        "backend.services.llm_service.ChatGoogleGenerativeAI",
                        return_value=client,
                    ),
                    patch("backend.services.llm_service.time.sleep") as mock_sleep,
                ):
                    with self.assertRaises(LLMServiceError):
                        invoke_with_resilience([HumanMessage(content="test")])

                self.assertEqual(client.invoke.call_count, 1)
                mock_sleep.assert_not_called()

    def test_research_agent_uses_shared_resilience_helper(self) -> None:
        client = MagicMock()
        client.bind_tools.return_value = client
        client.invoke.side_effect = [
            _FakeGoogleError(503, "UNAVAILABLE", "high demand"),
            AIMessage(content="Research recovered on retry."),
        ]

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeResilienceKey00004",
                    "GEMINI_FALLBACK_MODEL": "",
                    "LLM_MAX_RETRIES": "2",
                    "LLM_MAX_TOTAL_RETRY_TIME": "90",
                    "LLM_RETRY_BASE_DELAY": "0",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=client,
            ),
        ):
            state = run_research_agent(query="Explain LangGraph retries")

        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["research_result"], "Research recovered on retry.")
        self.assertEqual(client.invoke.call_count, 2)

    def test_list_available_gemini_models_does_not_expose_key(self) -> None:
        fake_key = "AIzaSyFakeListModelsSecretKey0001"
        fake_client = MagicMock()
        fake_client.models.list.return_value = [
            SimpleNamespace(name="models/gemini-3.5-flash"),
            SimpleNamespace(name="models/gemini-2.5-flash"),
        ]
        fake_genai = MagicMock(Client=MagicMock(return_value=fake_client))

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, {"GOOGLE_API_KEY": fake_key}, clear=False),
            patch("google.genai.Client", return_value=fake_client),
        ):
            models = list_available_gemini_models()

        self.assertEqual(
            models,
            ["models/gemini-2.5-flash", "models/gemini-3.5-flash"],
        )
        self.assertTrue(all(fake_key not in m for m in models))


if __name__ == "__main__":
    unittest.main()
