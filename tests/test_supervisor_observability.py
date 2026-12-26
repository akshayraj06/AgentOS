"""Regression tests for Supervisor observability, HTTP 504 partials, and DDGS timeout."""

import json
import os
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from backend.agents.supervisor_agent import run_supervisor_workflow
from backend.api.auth import get_current_user
from backend.main import app
from backend.tools.web_search import (
    DEFAULT_SEARCH_TIMEOUT,
    DuckDuckGoSearchProvider,
    get_search_timeout,
    perform_web_search,
)


class _SequentialModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, _messages):
        return self._responses.pop(0)


class TestSupervisorObservabilityAndPartials(unittest.TestCase):
    """Verify last_completed_step tracking, remaining_s logs, and HTTP 504 payload."""

    def setUp(self) -> None:
        self.client = TestClient(app)
        self.user = MagicMock(
            id="00000000-0000-0000-0000-0000000000d4",
            role="user",
            is_active=True,
        )
        app.dependency_overrides[get_current_user] = lambda: self.user

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_last_completed_step_and_remaining_s_logged_for_all_steps(self) -> None:
        model = _SequentialModel(
            [
                AIMessage(content="Research findings."),
                AIMessage(content=json.dumps({"summary": "Analysis summary."})),
                AIMessage(content="# Report\n\nDraft."),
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

        with self.assertLogs("backend.agents.supervisor_agent", level="INFO") as logs:
            final_state = run_supervisor_workflow(
                query="Research AI trends and prepare a report",
                model=model,
            )

        self.assertEqual(final_state["status"], "completed")
        self.assertEqual(final_state["last_completed_step"], "reviewer")
        self.assertIsInstance(final_state["elapsed_s"], float)
        joined = "\n".join(logs.output)
        for step in ("analysis", "writer", "reviewer"):
            self.assertRegex(
                joined,
                rf"supervisor step={step} status=completed .*remaining_s=",
            )

    def test_deadline_logs_last_completed_step_and_elapsed_time(self) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked search tool."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Partial Doc",
                        "url": "https://example.com/partial-doc",
                        "snippet": "Kept on timeout.",
                    }
                ],
                "error": None,
            }

        class _SlowResearch:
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
                                "args": {"query": "obs"},
                                "id": "c1",
                                "type": "tool_call",
                            }
                        ],
                    )
                time.sleep(0.35)
                return AIMessage(content="Research partial summary.")

        with self.assertLogs("backend.agents.supervisor_agent", level="WARNING") as logs:
            final_state = run_supervisor_workflow(
                query="Research AI and write a report",
                research_model=_SlowResearch(),
                analysis_model=MagicMock(),
                writer_model=MagicMock(),
                reviewer_model=MagicMock(),
                tools=[fake_search_web],
                workflow_timeout=0.25,
            )

        self.assertEqual(final_state["status"], "failed")
        self.assertEqual(final_state["last_completed_step"], "research")
        self.assertGreaterEqual(final_state["elapsed_s"], 0.04)
        joined = "\n".join(logs.output)
        self.assertIn("workflow_deadline_reached", joined)
        self.assertIn("last_completed_step=research", joined)
        self.assertIn("elapsed_s=", joined)

    def test_http_504_returns_structured_partial_results_and_never_approved(
        self,
    ) -> None:
        deadline_state = {
            "user_query": "Research AI",
            "status": "failed",
            "error": (
                "Supervisor workflow deadline exceeded before starting the next step "
                "(last_completed_step=research, elapsed_s=240.12s). "
                "Partial results have been preserved."
            ),
            "last_completed_step": "research",
            "elapsed_s": 240.12,
            "research_result": "Partial research text.",
            "analysis_result": {},
            "writer_result": {},
            "final_output": "Partial research text.",
            "sources": [
                {
                    "title": "Valid Source",
                    "url": "https://example.com/valid",
                    "snippet": "Kept.",
                }
            ],
            "review_result": {"approved": True},
        }
        with patch(
            "backend.api.supervisor.run_supervisor_workflow",
            return_value=deadline_state,
        ):
            resp = self.client.post(
                "/api/agents/supervisor",
                json={"query": "Research AI"},
            )

        self.assertEqual(resp.status_code, 504)
        data = resp.json()
        self.assertEqual(data["status"], "failed")
        self.assertEqual(data["last_completed_step"], "research")
        self.assertEqual(data["elapsed_s"], 240.12)
        self.assertEqual(data["research_result"], "Partial research text.")
        self.assertEqual(data["analysis_result"], {})
        self.assertEqual(data["writer_result"], {})
        self.assertEqual(data["final_output"], "Partial research text.")
        self.assertEqual(data["sources"][0]["url"], "https://example.com/valid")
        self.assertFalse(data["reviewer_approved"])
        self.assertIn("Supervisor workflow deadline exceeded", data["error"])
        self.assertIn("Supervisor workflow deadline exceeded", data["detail"])

    def test_concurrent_workflows_keep_last_completed_step_isolated(self) -> None:
        barrier = threading.Barrier(2)
        results: dict[str, dict] = {}

        def wf_fast() -> None:
            model = _SequentialModel([AIMessage(content="Quick answer.")])
            barrier.wait(timeout=2)
            results["fast"] = run_supervisor_workflow(
                query="What is LangGraph?",
                model=model,
            )

        def wf_fail() -> None:
            bad = MagicMock()
            bad.bind_tools.return_value = bad
            bad.invoke.side_effect = RuntimeError("fail")
            barrier.wait(timeout=2)
            results["fail"] = run_supervisor_workflow(
                query="What is LangGraph?",
                model=bad,
            )

        t1 = threading.Thread(target=wf_fast)
        t2 = threading.Thread(target=wf_fail)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(results["fast"]["last_completed_step"], "research")
        self.assertIsNone(results["fail"]["last_completed_step"])


class TestDDGSSearchTimeout(unittest.TestCase):
    """Verify configurable 15s DDGS timeout and safe timeout error handling."""

    def test_default_and_custom_search_timeout(self) -> None:
        with patch.dict(os.environ, {"WEB_SEARCH_TIMEOUT": ""}, clear=False):
            self.assertEqual(get_search_timeout(), DEFAULT_SEARCH_TIMEOUT)
            self.assertEqual(get_search_timeout(), 15)

        with patch.dict(os.environ, {"WEB_SEARCH_TIMEOUT": "10"}, clear=False):
            self.assertEqual(get_search_timeout(), 10)

        with patch.dict(os.environ, {"WEB_SEARCH_TIMEOUT": "bad"}, clear=False):
            self.assertEqual(get_search_timeout(), 15)

    def test_duckduckgo_provider_passes_timeout_to_ddgs(self) -> None:
        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.__enter__.return_value = mock_ddgs_instance
        mock_ddgs_instance.text.return_value = [
            {
                "title": "Valid",
                "href": "https://example.com/ok",
                "body": "Snippet.",
            },
            {
                "title": "Redirect",
                "href": "/go/v1/invalid",
                "body": "Excluded.",
            },
        ]

        with patch(
            "backend.tools.web_search.DDGS",
            return_value=mock_ddgs_instance,
        ) as mock_ddgs_cls:
            results = DuckDuckGoSearchProvider(timeout=15).search("agentos")

        mock_ddgs_cls.assert_called_once_with(timeout=15)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["url"], "https://example.com/ok")

    def test_search_timeout_returns_safe_structured_error(self) -> None:
        class _TimeoutProvider:
            def search(self, query: str, max_results: int = 5):
                raise TimeoutError("timed out")

        res = perform_web_search("agentos", provider=_TimeoutProvider())
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["results"], [])
        self.assertIn("Web search timed out", res["error"])


if __name__ == "__main__":
    unittest.main()
