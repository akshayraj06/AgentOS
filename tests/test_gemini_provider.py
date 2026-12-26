"""Automated mocked tests for Google Gemini provider integration (no real API calls)."""

import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from backend.agents.research_agent import run_research_agent
from backend.api.auth import get_current_user
from backend.main import app
from backend.memory.context import contains_sensitive_data
from backend.services.llm_service import (
    DEFAULT_GEMINI_MODEL,
    ENV_FILE_PATH,
    LLMConfigurationError,
    LLMServiceError,
    _load_env,
    generate_response,
    get_chat_model,
    get_configured_model,
    get_configured_provider,
    is_api_key_configured,
)


class _GeminiStyleMockModel:
    """Fake chat model mimicking Gemini tool_calls and list-block AIMessage content."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.bound_tools = []
        self.invocations: list[list] = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        self.invocations.append(list(messages))
        if not self._responses:
            raise RuntimeError("No more mock responses configured.")
        return self._responses.pop(0)


class TestGeminiConfiguration(unittest.TestCase):
    """Verify provider selection, model defaults, and safe config errors."""

    def test_default_provider_remains_openai(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, {"LLM_PROVIDER": ""}, clear=False),
        ):
            self.assertEqual(get_configured_provider(), "openai")
            self.assertEqual(get_configured_model(), "gpt-4o-mini")

    def test_gemini_provider_selection_and_default_model(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "gemini", "GEMINI_MODEL": ""},
                clear=False,
            ),
        ):
            self.assertEqual(get_configured_provider(), "gemini")
            self.assertEqual(get_configured_model(), DEFAULT_GEMINI_MODEL)

    def test_unsupported_provider_raises_configuration_error(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, {"LLM_PROVIDER": "unknown_llm"}, clear=False),
        ):
            self.assertFalse(is_api_key_configured())
            with self.assertRaises(LLMConfigurationError) as ctx:
                get_chat_model()
            self.assertIn("Unsupported LLM_PROVIDER", str(ctx.exception))

    def test_missing_google_api_key_raises_configuration_error(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "gemini", "GOOGLE_API_KEY": ""},
                clear=False,
            ),
        ):
            self.assertFalse(is_api_key_configured())
            with self.assertRaises(LLMConfigurationError) as ctx:
                generate_response("Hello Gemini")
            self.assertIn("GOOGLE_API_KEY is not configured", str(ctx.exception))

    def test_placeholder_google_api_key_is_rejected(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "your_google_api_key_here",
                },
                clear=False,
            ),
        ):
            self.assertFalse(is_api_key_configured())
            with self.assertRaises(LLMConfigurationError):
                generate_response("Hello Gemini")


class TestGeminiModelAndResponses(unittest.TestCase):
    """Verify ChatGoogleGenerativeAI initialization, parsing, and error handling."""

    def test_initializes_chat_google_generative_ai_with_default_model(self) -> None:
        mock_instance = MagicMock()
        mock_instance.invoke.return_value = AIMessage(
            content=[
                {"type": "text", "text": "Gemini "},
                {"type": "text", "text": "is connected."},
            ]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeTestKeyForUnitTests00001",
                    "GEMINI_MODEL": "",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=mock_instance,
            ) as mock_gemini_cls,
        ):
            self.assertTrue(is_api_key_configured())
            result = generate_response("Say hello")

        self.assertEqual(result, "Gemini is connected.")
        mock_gemini_cls.assert_called_once_with(
            model=DEFAULT_GEMINI_MODEL,
            google_api_key="AIzaSyFakeTestKeyForUnitTests00001",
            temperature=0.0,
            timeout=30.0,
            max_retries=0,
        )
        mock_instance.invoke.assert_called_once()

    def test_gemini_api_error_raises_service_error_without_leaking_key(self) -> None:
        fake_key = "AIzaSySecretKeyShouldNeverLeak99999"
        mock_instance = MagicMock()
        mock_instance.invoke.side_effect = RuntimeError("Quota exceeded")

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "gemini", "GOOGLE_API_KEY": fake_key},
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=mock_instance,
            ),
        ):
            with self.assertRaises(LLMServiceError) as ctx:
                generate_response("Hello")

        message = str(ctx.exception)
        self.assertIn("Failed to get a response from Gemini", message)
        self.assertNotIn(fake_key, message)

    def test_gemini_tool_calling_compatibility_in_research_agent(self) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked web search tool."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Gemini Tool Calling Docs",
                        "url": "https://example.com/gemini-tools",
                        "snippet": "LangGraph supports tool calls.",
                    }
                ],
                "error": None,
            }

        model = _GeminiStyleMockModel(
            [
                AIMessage(
                    content=[],
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "Gemini LangGraph tools"},
                            "id": "call_gemini_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Verified via search: https://example.com/gemini-tools",
                        }
                    ]
                ),
            ]
        )

        state = run_research_agent(
            query="Does Gemini support LangGraph tool calling?",
            model=model,
            tools=[fake_search_web],
        )

        self.assertEqual(state["status"], "completed")
        self.assertEqual(
            state["research_result"],
            "Verified via search: https://example.com/gemini-tools",
        )
        self.assertTrue(
            any(isinstance(msg, ToolMessage) for msg in model.invocations[1])
        )
        self.assertEqual(state["sources"][0]["url"], "https://example.com/gemini-tools")

    def test_research_agent_error_is_provider_aware_for_gemini(self) -> None:
        mock_model = MagicMock()
        mock_model.bind_tools.return_value = mock_model
        mock_model.invoke.side_effect = RuntimeError("Upstream failure")

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=False),
        ):
            state = run_research_agent(query="Explain LangGraph", model=mock_model)

        self.assertEqual(state["status"], "failed")
        self.assertIn("Failed to get a response from Gemini", state["error"])


class TestGeminiEndpointsAndSecurity(unittest.TestCase):
    """Verify API 503 mapping and sensitive-data filtering for Gemini keys."""

    def setUp(self) -> None:
        self.client = TestClient(app)
        self.user = MagicMock(
            id="00000000-0000-0000-0000-0000000000d1",
            role="user",
            is_active=True,
        )
        app.dependency_overrides[get_current_user] = lambda: self.user

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_research_endpoint_missing_google_api_key_returns_503(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "gemini", "GOOGLE_API_KEY": ""},
                clear=False,
            ),
        ):
            response = self.client.post(
                "/api/agents/research",
                json={"query": "Explain Gemini integration"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("GOOGLE_API_KEY is not configured", response.json()["detail"])

    def test_supervisor_endpoint_missing_google_api_key_returns_503(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "gemini", "GOOGLE_API_KEY": ""},
                clear=False,
            ),
        ):
            response = self.client.post(
                "/api/agents/supervisor",
                json={"query": "Research Gemini integration"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("GOOGLE_API_KEY is not configured", response.json()["detail"])

    def test_sensitive_data_filter_catches_google_and_gemini_keys(self) -> None:
        self.assertTrue(contains_sensitive_data("GOOGLE_API_KEY=fake-value-123"))
        self.assertTrue(contains_sensitive_data("GEMINI_API_KEY=fake-value-456"))
        self.assertTrue(
            contains_sensitive_data("token AIzaSyFakeGoogleApiKey1234567890")
        )
        self.assertFalse(contains_sensitive_data("Gemini 3.5 Flash is a fast model."))

    def test_load_env_targets_project_root_env_file(self) -> None:
        """_load_env always loads <project_root>/.env regardless of CWD."""
        with patch("backend.services.llm_service.load_dotenv") as mock_load_dotenv:
            _load_env()

        mock_load_dotenv.assert_called_once_with(
            dotenv_path=ENV_FILE_PATH,
            override=False,
        )
        self.assertEqual(ENV_FILE_PATH.name, ".env")
        self.assertTrue((ENV_FILE_PATH.parent / "backend" / "services" / "llm_service.py").exists())

    def test_gemini_works_without_openai_api_key_via_research_endpoint(self) -> None:
        """POST /api/agents/research uses ChatGoogleGenerativeAI with no OPENAI_API_KEY."""
        mock_gemini = MagicMock()
        mock_gemini.bind_tools.return_value = mock_gemini
        mock_gemini.invoke.return_value = AIMessage(
            content=[{"type": "text", "text": "Gemini research response."}]
        )

        env_without_openai = {
            "LLM_PROVIDER": "gemini",
            "GOOGLE_API_KEY": "AIzaSyFakeRegressionTestKey000001",
            "GEMINI_MODEL": "gemini-3.5-flash",
        }
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, env_without_openai, clear=True),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=mock_gemini,
            ) as mock_gemini_cls,
        ):
            self.assertTrue(is_api_key_configured())
            response = self.client.post(
                "/api/agents/research",
                json={"query": "Explain AgentOS Gemini support"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"], "Gemini research response.")
        mock_gemini_cls.assert_called_once_with(
            model="gemini-3.5-flash",
            google_api_key="AIzaSyFakeRegressionTestKey000001",
            temperature=0.0,
            timeout=30.0,
            max_retries=0,
        )

    def test_gemini_missing_google_key_never_mentions_openai_key(self) -> None:
        """With LLM_PROVIDER=gemini and neither key set, 503 mentions GOOGLE_API_KEY."""
        env_without_keys = {"LLM_PROVIDER": "gemini"}
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, env_without_keys, clear=True),
        ):
            response = self.client.post(
                "/api/agents/research",
                json={"query": "Explain AgentOS Gemini support"},
            )

        self.assertEqual(response.status_code, 503)
        detail = response.json()["detail"]
        self.assertIn("GOOGLE_API_KEY is not configured", detail)
        self.assertNotIn("OPENAI_API_KEY", detail)


if __name__ == "__main__":
    unittest.main()
