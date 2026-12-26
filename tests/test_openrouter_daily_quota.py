"""Offline regression tests for OpenRouter daily-quota fail-fast and HTTP 502 partials."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from backend.agents.supervisor_agent import run_supervisor_workflow
from backend.api.auth import get_current_user
from backend.main import app
from backend.services.llm_service import (
    LLMServiceError,
    generate_response,
    get_workflow_context,
    is_quota_exhausted_error,
)


class _Fake429Error(Exception):
    def __init__(self, message: str, api_status: str = "TOO_MANY_REQUESTS") -> None:
        super().__init__(message)
        self.code = 429
        self.response_json = {
            "error": {"code": 429, "status": api_status, "message": message}
        }
        self.response = SimpleNamespace(status_code=429, headers={})


class TestOpenRouterDailyQuotaHandling(unittest.TestCase):
    """Verify daily quota exhaustion fails fast while transient 429 still retries."""

    def setUp(self) -> None:
        self.client = TestClient(app)
        self.user = MagicMock(
            id="00000000-0000-0000-0000-0000000000d3",
            role="user",
            is_active=True,
        )
        app.dependency_overrides[get_current_user] = lambda: self.user

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def _or_env(self, **overrides: str) -> dict[str, str]:
        env = {
            "LLM_PROVIDER": "openrouter",
            "OPENROUTER_API_KEY": "sk-or-v1-fakedailyquotakey0001",
            "OPENROUTER_MODEL": "openrouter/free",
            "LLM_MAX_RETRIES": "2",
            "LLM_REQUEST_TIMEOUT": "30",
            "LLM_MAX_TOTAL_RETRY_TIME": "90",
            "LLM_RETRY_BASE_DELAY": "0",
        }
        env.update(overrides)
        return env

    def test_1_free_models_per_day_makes_single_openrouter_attempt(self) -> None:
        err = _Fake429Error("Rate limit exceeded: free-models-per-day")
        self.assertTrue(is_quota_exhausted_error(err))
        self.assertTrue(is_quota_exhausted_error(_Fake429Error("Limit reached per-day")))
        self.assertTrue(is_quota_exhausted_error(_Fake429Error("Quota reached per day")))

        or_client = MagicMock()
        or_client.invoke.side_effect = err

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, self._or_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_client,
            ),
            patch("backend.services.llm_service.time.sleep") as mock_sleep,
            self.assertLogs("backend.services.llm_service", level="WARNING") as logs,
        ):
            with self.assertRaises(LLMServiceError) as ctx:
                generate_response("Hello")

        self.assertEqual(or_client.invoke.call_count, 1)
        mock_sleep.assert_not_called()
        self.assertIn("attempts=1", str(ctx.exception))
        self.assertIn("http_status=429", str(ctx.exception))
        self.assertTrue(any("llm_quota_exhausted" in line for line in logs.output))

    def test_2_temporary_per_minute_429_still_retries(self) -> None:
        err = _Fake429Error("Rate limit exceeded: free-models-per-minute")
        self.assertFalse(is_quota_exhausted_error(err))

        or_client = MagicMock()
        or_client.invoke.side_effect = [err, AIMessage(content="Recovered.")]

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, self._or_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_client,
            ),
            patch("backend.services.llm_service.time.sleep"),
        ):
            result = generate_response("Hello")

        self.assertEqual(result, "Recovered.")
        self.assertEqual(or_client.invoke.call_count, 2)

    def test_3_bare_temporary_429_retains_retry_behavior(self) -> None:
        err = _Fake429Error("Too many requests")
        self.assertFalse(is_quota_exhausted_error(err))

        or_client = MagicMock()
        or_client.invoke.side_effect = [err, err, AIMessage(content="OK on 3rd.")]

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, self._or_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_client,
            ),
            patch("backend.services.llm_service.time.sleep"),
        ):
            result = generate_response("Hello")

        self.assertEqual(result, "OK on 3rd.")
        self.assertEqual(or_client.invoke.call_count, 3)

    def test_4_and_7_gemini_429_plus_openrouter_daily_quota_stops_at_2_attempts_and_cleans_up(
        self,
    ) -> None:
        gemini_client = MagicMock()
        gemini_client.bind_tools.return_value = gemini_client
        gemini_client.invoke.side_effect = _Fake429Error(
            "You exceeded your current quota.",
            api_status="RESOURCE_EXHAUSTED",
        )
        or_client = MagicMock()
        or_client.bind_tools.return_value = or_client
        or_client.invoke.side_effect = _Fake429Error(
            "Rate limit exceeded: free-models-per-day"
        )

        env = {
            "LLM_PROVIDER": "gemini",
            "GOOGLE_API_KEY": "AIzaSyFakeGeminiQuotaKey0001",
            "GEMINI_MODEL": "gemini-3.5-flash",
            "GEMINI_FALLBACK_MODEL": "",
            "OPENROUTER_ENABLED": "true",
            "OPENROUTER_API_KEY": "sk-or-v1-fakeopenrouterquota0001",
            "OPENROUTER_MODEL": "openrouter/free",
            "LLM_MAX_RETRIES": "2",
            "LLM_REQUEST_TIMEOUT": "30",
            "LLM_MAX_TOTAL_RETRY_TIME": "90",
            "LLM_RETRY_BASE_DELAY": "0",
        }
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, env, clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_client,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_client,
            ),
        ):
            final_state = run_supervisor_workflow(
                query="Research AI orchestration frameworks and write a report"
            )

        self.assertEqual(final_state["status"], "failed")
        self.assertEqual(gemini_client.invoke.call_count, 1)
        self.assertEqual(or_client.invoke.call_count, 1)
        self.assertIn("attempts=2", final_state["error"])
        # Workflow context and sticky fallback must be reset cleanly after failure.
        self.assertIsNone(get_workflow_context())

    def test_5_structured_http_502_preserves_partial_results(self) -> None:
        state = {
            "user_query": "Research AI",
            "status": "failed",
            "error": (
                "Failed to get a response from OpenRouter (TooManyRequestsResponseError). "
                "Diagnostics: http_status=429 | Rate limit exceeded: free-models-per-day (attempts=2)"
            ),
            "last_completed_step": "research",
            "elapsed_s": 12.4,
            "research_result": "Partial research summary.",
            "analysis_result": {},
            "writer_result": {},
            "final_output": "",
            "sources": [
                {
                    "title": "Direct Source",
                    "url": "https://example.com/direct",
                    "snippet": "Preserved.",
                }
            ],
            "review_result": {"approved": True},
        }
        with patch(
            "backend.api.supervisor.run_supervisor_workflow",
            return_value=state,
        ):
            resp = self.client.post(
                "/api/agents/supervisor",
                json={"query": "Research AI"},
            )

        self.assertEqual(resp.status_code, 502)
        data = resp.json()
        self.assertEqual(data["status"], "failed")
        self.assertEqual(data["detail"], state["error"])
        self.assertEqual(data["error"], state["error"])
        self.assertEqual(data["last_completed_step"], "research")
        self.assertEqual(data["elapsed_s"], 12.4)
        self.assertEqual(data["research_result"], "Partial research summary.")
        self.assertEqual(data["analysis_result"], {})
        self.assertEqual(data["writer_result"], {})
        self.assertEqual(data["sources"][0]["url"], "https://example.com/direct")
        self.assertFalse(data["reviewer_approved"])

    def test_6_http_504_behavior_remains_unchanged(self) -> None:
        state = {
            "user_query": "Research AI",
            "status": "failed",
            "error": (
                "Supervisor workflow deadline exceeded before starting the next step "
                "(last_completed_step=analysis, elapsed_s=240.05s). "
                "Partial results have been preserved."
            ),
            "last_completed_step": "analysis",
            "elapsed_s": 240.05,
            "research_result": "R",
            "analysis_result": {"summary": "A"},
            "writer_result": {},
            "final_output": "R",
            "sources": [],
        }
        with patch(
            "backend.api.supervisor.run_supervisor_workflow",
            return_value=state,
        ):
            resp = self.client.post(
                "/api/agents/supervisor",
                json={"query": "Research AI"},
            )

        self.assertEqual(resp.status_code, 504)
        data = resp.json()
        self.assertEqual(data["status"], "failed")
        self.assertEqual(data["last_completed_step"], "analysis")
        self.assertFalse(data["reviewer_approved"])


if __name__ == "__main__":
    unittest.main()
