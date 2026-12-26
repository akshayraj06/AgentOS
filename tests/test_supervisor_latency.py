"""Offline tests for Supervisor sticky fallback and workflow deadline budget."""

import json
import os
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from backend.agents.supervisor_agent import run_supervisor_workflow
from backend.services.llm_service import (
    DEFAULT_SUPERVISOR_WORKFLOW_TIMEOUT,
    LLMConfigurationError,
    LLMServiceError,
    WorkflowDeadlineExceededError,
    get_supervisor_workflow_timeout,
    get_workflow_context,
    invoke_with_resilience,
    reset_workflow_context,
    start_workflow_context,
)


class _FakeAPIError(Exception):
    def __init__(self, code: int, status: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.response_json = {
            "error": {"code": code, "status": status, "message": message}
        }
        self.response = SimpleNamespace(status_code=code, headers={})


class _SequentialModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, _messages):
        self.calls += 1
        return self._responses.pop(0)


def _env(**overrides: str) -> dict[str, str]:
    base = {
        "LLM_PROVIDER": "gemini",
        "GOOGLE_API_KEY": "AIzaSyFakeGeminiStickyKey00001",
        "GEMINI_MODEL": "gemini-3.5-flash",
        "GEMINI_FALLBACK_MODEL": "",
        "OPENROUTER_ENABLED": "true",
        "OPENROUTER_API_KEY": "sk-or-v1-fakeopenroutersticky00001",
        "OPENROUTER_MODEL": "openrouter/free",
        "LLM_MAX_RETRIES": "2",
        "LLM_REQUEST_TIMEOUT": "30",
        "LLM_MAX_TOTAL_RETRY_TIME": "90",
        "LLM_RETRY_BASE_DELAY": "0",
    }
    base.update(overrides)
    return base


class TestStickyFallbackAndDeadline(unittest.TestCase):
    """Verify workflow-scoped sticky fallback, isolation, cleanup, and deadline."""

    def test_1_and_2_quota_exhaustion_activates_sticky_fallback_and_skips_gemini(
        self,
    ) -> None:
        gemini_client = MagicMock()
        gemini_client.bind_tools.return_value = gemini_client
        gemini_client.invoke.side_effect = _FakeAPIError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )
        or_client = _SequentialModel(
            [
                AIMessage(content="Research findings from OpenRouter."),
                AIMessage(content=json.dumps({"summary": "Analysis summary."})),
                AIMessage(content="# Draft Report\n\nContent."),
                AIMessage(
                    content=json.dumps(
                        {
                            "approved": True,
                            "feedback": "Good.",
                            "issues": [],
                            "revised_draft": None,
                        }
                    )
                ),
            ]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, _env(), clear=False),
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
                query="Research AI resilience and prepare a structured report"
            )

        self.assertEqual(final_state["status"], "completed")
        # Gemini was tried ONCE on the first call, then skipped for all remaining 3 steps.
        self.assertEqual(gemini_client.invoke.call_count, 1)
        self.assertEqual(or_client.calls, 4)

    def test_3_separate_workflows_do_not_share_sticky_state(self) -> None:
        barrier = threading.Barrier(2)
        seen_sticky: dict[str, bool] = {}

        def wf_a() -> None:
            ctx, token = start_workflow_context(deadline_seconds=60)
            try:
                ctx.sticky_fallback_provider = "openrouter"
                ctx.sticky_fallback_model = "openrouter/free"
                barrier.wait(timeout=2)
                active = get_workflow_context()
                seen_sticky["a"] = bool(active and active.sticky_fallback_provider)
            finally:
                reset_workflow_context(token)

        def wf_b() -> None:
            _ctx, token = start_workflow_context(deadline_seconds=60)
            try:
                barrier.wait(timeout=2)
                active = get_workflow_context()
                seen_sticky["b"] = bool(active and active.sticky_fallback_provider)
            finally:
                reset_workflow_context(token)

        t1 = threading.Thread(target=wf_a)
        t2 = threading.Thread(target=wf_b)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertTrue(seen_sticky["a"])
        self.assertFalse(seen_sticky["b"])

    def test_4_sticky_state_cleaned_after_success_and_failure(self) -> None:
        self.assertIsNone(get_workflow_context())
        ok_model = _SequentialModel(
            [AIMessage(content="ok")]
        )
        state = run_supervisor_workflow(query="What is LangGraph?", model=ok_model)
        self.assertEqual(state["status"], "completed")
        self.assertIsNone(get_workflow_context())

        bad_model = MagicMock()
        bad_model.bind_tools.return_value = bad_model
        bad_model.invoke.side_effect = RuntimeError("boom")
        failed = run_supervisor_workflow(query="What is LangGraph?", model=bad_model)
        self.assertEqual(failed["status"], "failed")
        self.assertIsNone(get_workflow_context())

    def test_5_auth_error_does_not_activate_sticky_fallback(self) -> None:
        gemini_client = MagicMock()
        gemini_client.invoke.side_effect = _FakeAPIError(
            401, "UNAUTHENTICATED", "bad key"
        )
        ctx, token = start_workflow_context(deadline_seconds=60)
        try:
            with (
                patch("backend.services.llm_service.load_dotenv"),
                patch.dict(os.environ, _env(), clear=False),
                patch(
                    "backend.services.llm_service.ChatGoogleGenerativeAI",
                    return_value=gemini_client,
                ),
                patch("backend.services.llm_service.ChatOpenRouter") as or_cls,
            ):
                with self.assertRaises(LLMServiceError):
                    invoke_with_resilience([HumanMessage(content="test")])

            self.assertIsNone(ctx.sticky_fallback_provider)
            or_cls.assert_not_called()
        finally:
            reset_workflow_context(token)

    def test_6_openrouter_disabled_does_not_activate_sticky_fallback(self) -> None:
        gemini_client = MagicMock()
        gemini_client.invoke.side_effect = _FakeAPIError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )
        ctx, token = start_workflow_context(deadline_seconds=60)
        try:
            with (
                patch("backend.services.llm_service.load_dotenv"),
                patch.dict(
                    os.environ,
                    _env(OPENROUTER_ENABLED="false", LLM_MAX_RETRIES="0"),
                    clear=False,
                ),
                patch(
                    "backend.services.llm_service.ChatGoogleGenerativeAI",
                    return_value=gemini_client,
                ),
                patch("backend.services.llm_service.ChatOpenRouter") as or_cls,
            ):
                with self.assertRaises(LLMServiceError):
                    invoke_with_resilience([HumanMessage(content="test")])

            self.assertIsNone(ctx.sticky_fallback_provider)
            or_cls.assert_not_called()
        finally:
            reset_workflow_context(token)

    def test_7_and_9_and_10_deadline_stops_steps_preserves_partials_and_never_approves(
        self,
    ) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked search returning a valid source."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Partial Source",
                        "url": "https://example.com/partial-source",
                        "snippet": "Should survive deadline timeout.",
                    }
                ],
                "error": None,
            }

        analysis_called = False

        class _SlowResearchModel:
            def __init__(self) -> None:
                self.calls = 0

            def bind_tools(self, tools):
                return self

            def invoke(self, _messages):
                self.calls += 1
                if self.calls == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_web",
                                "args": {"query": "slow test"},
                                "id": "call_d1",
                                "type": "tool_call",
                            }
                        ],
                    )
                time.sleep(0.15)
                return AIMessage(content="Partial research completed.")

        class _AnalysisGuard:
            def invoke(self, _messages):
                nonlocal analysis_called
                analysis_called = True
                return AIMessage(content=json.dumps({"summary": "should not run"}))

        final_state = run_supervisor_workflow(
            query="Research AI resilience and prepare a report",
            research_model=_SlowResearchModel(),
            analysis_model=_AnalysisGuard(),
            writer_model=MagicMock(),
            reviewer_model=MagicMock(),
            tools=[fake_search_web],
            workflow_timeout=0.05,
        )

        self.assertEqual(final_state["status"], "failed")
        self.assertIn("deadline exceeded", final_state["error"].lower())
        self.assertFalse(analysis_called)
        self.assertEqual(final_state["research_result"], "Partial research completed.")
        self.assertEqual(final_state["final_output"], "Partial research completed.")
        self.assertEqual(
            final_state["sources"][0]["url"],
            "https://example.com/partial-source",
        )
        self.assertFalse(final_state["memory_saved"])
        self.assertFalse((final_state.get("review_result") or {}).get("approved", False))

    def test_8_remaining_deadline_limits_provider_timeout(self) -> None:
        observed_timeouts: list[float] = []
        gemini_client = MagicMock()
        gemini_client.invoke.return_value = AIMessage(content="Fast OK.")

        def capture_gemini(**kwargs):
            observed_timeouts.append(kwargs["timeout"])
            return gemini_client

        _ctx, token = start_workflow_context(deadline_seconds=5.0)
        try:
            with (
                patch("backend.services.llm_service.load_dotenv"),
                patch.dict(os.environ, _env(LLM_REQUEST_TIMEOUT="30"), clear=False),
                patch(
                    "backend.services.llm_service.ChatGoogleGenerativeAI",
                    side_effect=capture_gemini,
                ),
            ):
                invoke_with_resilience([HumanMessage(content="test")])
        finally:
            reset_workflow_context(token)

        self.assertEqual(len(observed_timeouts), 1)
        self.assertLessEqual(observed_timeouts[0], 5.0)
        self.assertGreater(observed_timeouts[0], 0.0)

    def test_expired_deadline_raises_workflow_deadline_error(self) -> None:
        _ctx, token = start_workflow_context(deadline_seconds=0.01)
        try:
            time.sleep(0.03)
            with self.assertRaises(WorkflowDeadlineExceededError):
                invoke_with_resilience([HumanMessage(content="test")])
        finally:
            reset_workflow_context(token)

    def test_supervisor_workflow_timeout_config_default_and_validation(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, {"SUPERVISOR_WORKFLOW_TIMEOUT": ""}, clear=False),
        ):
            self.assertEqual(
                get_supervisor_workflow_timeout(),
                DEFAULT_SUPERVISOR_WORKFLOW_TIMEOUT,
            )
            self.assertEqual(get_supervisor_workflow_timeout(), 240.0)

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, {"SUPERVISOR_WORKFLOW_TIMEOUT": "-5"}, clear=False),
        ):
            with self.assertRaises(LLMConfigurationError):
                get_supervisor_workflow_timeout()


if __name__ == "__main__":
    unittest.main()
