"""Mocked unit tests for optional OpenRouter secondary provider and fallback."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from backend.agents.research_agent import run_research_agent
from backend.memory.context import contains_sensitive_data
from backend.services.llm_service import (
    LLMServiceError,
    format_provider_error,
    generate_response,
    get_chat_model,
    is_openrouter_fallback_enabled,
)


class _FakeProviderError(Exception):
    """Stand-in matching Google/OpenRouter API error shape."""

    def __init__(self, code: int, status: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.response_json = {
            "error": {
                "code": code,
                "status": status,
                "message": message,
            }
        }
        self.response = SimpleNamespace(status_code=code, headers={})


class TestOpenRouterFallback(unittest.TestCase):
    """Verify all 8 mocked OpenRouter fallback, error, tool, and security scenarios."""

    def _base_env(self, **overrides: str) -> dict[str, str]:
        env = {
            "LLM_PROVIDER": "gemini",
            "GOOGLE_API_KEY": "AIzaSyFakeGeminiPrimaryKey00001",
            "GEMINI_MODEL": "gemini-3.5-flash",
            "GEMINI_FALLBACK_MODEL": "",
            "OPENROUTER_ENABLED": "true",
            "OPENROUTER_API_KEY": "sk-or-v1-fakeopenrouterkey000001",
            "OPENROUTER_MODEL": "verified/test-model",
            "LLM_MAX_RETRIES": "2",
            "LLM_MAX_TOTAL_RETRY_TIME": "90",
            "LLM_RETRY_BASE_DELAY": "0",
        }
        env.update(overrides)
        return env

    def test_1_gemini_success_never_calls_openrouter(self) -> None:
        gemini_client = MagicMock()
        gemini_client.invoke.return_value = AIMessage(content="Gemini OK.")
        openrouter_cls = MagicMock()

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, self._base_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_client,
            ),
            patch("backend.services.llm_service.ChatOpenRouter", openrouter_cls),
        ):
            result = generate_response("Hello")

        self.assertEqual(result, "Gemini OK.")
        self.assertEqual(gemini_client.invoke.call_count, 1)
        openrouter_cls.assert_not_called()

    def test_2_gemini_quota_exhausted_immediately_falls_back_to_openrouter(self) -> None:
        gemini_client = MagicMock()
        gemini_client.invoke.side_effect = _FakeProviderError(
            429,
            "RESOURCE_EXHAUSTED",
            "You exceeded your current quota.",
        )
        openrouter_client = MagicMock()
        openrouter_client.invoke.return_value = AIMessage(
            content="OpenRouter fallback OK."
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, self._base_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_client,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=openrouter_client,
            ) as mock_or_cls,
            patch("backend.services.llm_service.time.sleep") as mock_sleep,
        ):
            result = generate_response("Summarize AI")

        self.assertEqual(result, "OpenRouter fallback OK.")
        # Exhausted quota skips repeated Gemini retries immediately.
        self.assertEqual(gemini_client.invoke.call_count, 1)
        self.assertEqual(openrouter_client.invoke.call_count, 1)
        mock_sleep.assert_not_called()
        mock_or_cls.assert_called_once_with(
            model="verified/test-model",
            api_key="sk-or-v1-fakeopenrouterkey000001",
            temperature=0.0,
            timeout=30000,
            max_retries=0,
        )

    def test_3_gemini_transient_503_504_retries_then_falls_back(self) -> None:
        for code, status in (
            (503, "UNAVAILABLE"),
            (504, "DEADLINE_EXCEEDED"),
        ):
            with self.subTest(code=code):
                gemini_client = MagicMock()
                gemini_client.invoke.side_effect = _FakeProviderError(
                    code, status, "transient error"
                )
                openrouter_client = MagicMock()
                openrouter_client.invoke.return_value = AIMessage(
                    content="Recovered via OpenRouter."
                )

                with (
                    patch("backend.services.llm_service.load_dotenv"),
                    patch.dict(
                        os.environ,
                        self._base_env(LLM_MAX_RETRIES="1"),
                        clear=False,
                    ),
                    patch(
                        "backend.services.llm_service.ChatGoogleGenerativeAI",
                        return_value=gemini_client,
                    ),
                    patch(
                        "backend.services.llm_service.ChatOpenRouter",
                        return_value=openrouter_client,
                    ),
                    patch("backend.services.llm_service.time.sleep"),
                ):
                    result = generate_response("Hello")

                self.assertEqual(result, "Recovered via OpenRouter.")
                self.assertEqual(gemini_client.invoke.call_count, 2)
                self.assertEqual(openrouter_client.invoke.call_count, 1)

    def test_4_both_providers_failing_raises_safe_redacted_error(self) -> None:
        fake_or_key = "sk-or-v1-supersecretkey999999999"
        gemini_client = MagicMock()
        gemini_client.invoke.side_effect = _FakeProviderError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )
        openrouter_client = MagicMock()
        openrouter_client.invoke.side_effect = _FakeProviderError(
            503, "UNAVAILABLE", f"Down with key {fake_or_key}"
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                self._base_env(OPENROUTER_API_KEY=fake_or_key, LLM_MAX_RETRIES="0"),
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_client,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=openrouter_client,
            ),
        ):
            with self.assertRaises(LLMServiceError) as ctx:
                generate_response("Hello")

        message = str(ctx.exception)
        self.assertIn("OpenRouter", message)
        self.assertIn("http_status=503", message)
        self.assertIn("attempts=2", message)
        self.assertNotIn(fake_or_key, message)

    def test_5_permanent_gemini_errors_fail_fast_without_openrouter(self) -> None:
        for code, status in (
            (400, "INVALID_ARGUMENT"),
            (401, "UNAUTHENTICATED"),
            (403, "PERMISSION_DENIED"),
            (404, "NOT_FOUND"),
        ):
            with self.subTest(code=code):
                gemini_client = MagicMock()
                gemini_client.invoke.side_effect = _FakeProviderError(
                    code, status, "permanent failure"
                )
                openrouter_cls = MagicMock()

                with (
                    patch("backend.services.llm_service.load_dotenv"),
                    patch.dict(os.environ, self._base_env(), clear=False),
                    patch(
                        "backend.services.llm_service.ChatGoogleGenerativeAI",
                        return_value=gemini_client,
                    ),
                    patch("backend.services.llm_service.ChatOpenRouter", openrouter_cls),
                ):
                    with self.assertRaises(LLMServiceError):
                        generate_response("Hello")

                self.assertEqual(gemini_client.invoke.call_count, 1)
                openrouter_cls.assert_not_called()

    def test_6_openrouter_disabled_or_incomplete_never_falls_back(self) -> None:
        for overrides in (
            {"OPENROUTER_ENABLED": "false"},
            {"OPENROUTER_API_KEY": ""},
            {"OPENROUTER_MODEL": ""},
        ):
            with self.subTest(overrides=overrides):
                gemini_client = MagicMock()
                gemini_client.invoke.side_effect = _FakeProviderError(
                    429, "RESOURCE_EXHAUSTED", "quota exhausted"
                )
                openrouter_cls = MagicMock()

                with (
                    patch("backend.services.llm_service.load_dotenv"),
                    patch.dict(
                        os.environ,
                        self._base_env(LLM_MAX_RETRIES="0", **overrides),
                        clear=False,
                    ),
                    patch(
                        "backend.services.llm_service.ChatGoogleGenerativeAI",
                        return_value=gemini_client,
                    ),
                    patch("backend.services.llm_service.ChatOpenRouter", openrouter_cls),
                ):
                    self.assertFalse(is_openrouter_fallback_enabled())
                    with self.assertRaises(LLMServiceError):
                        generate_response("Hello")

                openrouter_cls.assert_not_called()

    def test_7_research_agent_tool_calling_preserved_across_fallback(self) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked search tool."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Fallback Source",
                        "url": "https://example.com/fallback",
                        "snippet": "Verified via tool call.",
                    }
                ],
                "error": None,
            }

        gemini_client = MagicMock()
        gemini_client.bind_tools.return_value = gemini_client
        gemini_client.invoke.side_effect = _FakeProviderError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )

        openrouter_client = MagicMock()
        openrouter_client.bind_tools.return_value = openrouter_client
        openrouter_client.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "openrouter fallback"},
                        "id": "call_or_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Summary with source https://example.com/fallback"),
        ]

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, self._base_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_client,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=openrouter_client,
            ),
        ):
            state = run_research_agent(
                query="Test fallback with tools",
                tools=[fake_search_web],
            )

        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["sources"][0]["url"], "https://example.com/fallback")
        self.assertTrue(any(isinstance(m, ToolMessage) for m in state["messages"]))

    def test_8_openrouter_api_keys_redacted_in_errors_and_memory(self) -> None:
        fake_key = "sk-or-v1-abc123def456ghi789"
        self.assertTrue(contains_sensitive_data(f"OPENROUTER_API_KEY={fake_key}"))
        self.assertTrue(contains_sensitive_data(f"token {fake_key}"))

        err = _FakeProviderError(500, "INTERNAL", f"Failed using {fake_key}")
        formatted = format_provider_error(err, provider="openrouter")
        self.assertNotIn(fake_key, formatted)
        self.assertIn("[REDACTED]", formatted)

    def test_9_openrouter_timeout_converted_seconds_to_milliseconds(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                self._base_env(LLM_REQUEST_TIMEOUT="30", LLM_MAX_RETRIES="2"),
                clear=False,
            ),
            patch("backend.services.llm_service.ChatOpenRouter") as mock_or_cls,
        ):
            get_chat_model(provider="openrouter")

        mock_or_cls.assert_called_once_with(
            model="verified/test-model",
            api_key="sk-or-v1-fakeopenrouterkey000001",
            temperature=0.0,
            timeout=30000,
            max_retries=0,
        )


if __name__ == "__main__":
    unittest.main()
