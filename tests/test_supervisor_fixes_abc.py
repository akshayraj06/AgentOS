"""Focused offline regression tests for Fixes A (deadline), B (relevance), and C (redirects)."""

import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from backend.agents.research_agent import run_research_agent
from backend.agents.writer_agent import run_writer_agent
from backend.services.llm_service import (
    DEFAULT_SUPERVISOR_WORKFLOW_TIMEOUT,
    LLMServiceError,
    invoke_with_resilience,
    reset_workflow_context,
    start_workflow_context,
)
from backend.tools.web_search import (
    perform_web_search,
    validate_public_http_url,
)


class _Fake503Error(Exception):
    def __init__(self) -> None:
        super().__init__("overloaded")
        self.code = 503
        self.response_json = {
            "error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}
        }
        self.response = SimpleNamespace(status_code=503, headers={})


class TestFixADeadlineRecalculation(unittest.TestCase):
    """Verify per-attempt effective_timeout recalculation and default 240s deadline."""

    def test_default_supervisor_timeout_is_240(self) -> None:
        self.assertEqual(DEFAULT_SUPERVISOR_WORKFLOW_TIMEOUT, 240.0)

    def test_effective_timeout_recalculated_on_every_retry_attempt(self) -> None:
        observed_timeouts: list[float] = []

        def fake_get_chat_model(**kwargs):
            observed_timeouts.append(kwargs["timeout"])
            client = MagicMock()
            if len(observed_timeouts) == 1:
                def slow_fail(_msgs):
                    time.sleep(0.15)
                    raise _Fake503Error()

                client.invoke.side_effect = slow_fail
            else:
                client.invoke.return_value = AIMessage(content="Recovered.")
            return client

        _ctx, token = start_workflow_context(deadline_seconds=1.0)
        try:
            with (
                patch("backend.services.llm_service.load_dotenv"),
                patch.dict(
                    os.environ,
                    {
                        "LLM_PROVIDER": "gemini",
                        "GOOGLE_API_KEY": "AIzaSyFakeDeadlineKey00001",
                        "LLM_REQUEST_TIMEOUT": "30",
                        "LLM_MAX_RETRIES": "2",
                        "LLM_MAX_TOTAL_RETRY_TIME": "90",
                        "LLM_RETRY_BASE_DELAY": "0",
                        "OPENROUTER_ENABLED": "false",
                    },
                    clear=False,
                ),
                patch(
                    "backend.services.llm_service.get_chat_model",
                    side_effect=fake_get_chat_model,
                ),
            ):
                msg = invoke_with_resilience([HumanMessage(content="test")])
        finally:
            reset_workflow_context(token)

        self.assertEqual(msg.content, "Recovered.")
        self.assertEqual(len(observed_timeouts), 2)
        # Second attempt MUST have a strictly smaller remaining timeout than the first.
        self.assertLess(observed_timeouts[1], observed_timeouts[0])
        self.assertGreater(observed_timeouts[1], 0.0)

    def test_no_retry_started_once_deadline_expires_mid_attempt(self) -> None:
        calls = 0

        def fake_get_chat_model(**kwargs):
            nonlocal calls
            client = MagicMock()

            def slow_fail(_msgs):
                nonlocal calls
                calls += 1
                time.sleep(0.08)
                raise _Fake503Error()

            client.invoke.side_effect = slow_fail
            return client

        _ctx, token = start_workflow_context(deadline_seconds=0.05)
        try:
            with (
                patch("backend.services.llm_service.load_dotenv"),
                patch.dict(
                    os.environ,
                    {
                        "LLM_PROVIDER": "gemini",
                        "GOOGLE_API_KEY": "AIzaSyFakeDeadlineKey00002",
                        "LLM_MAX_RETRIES": "2",
                        "LLM_RETRY_BASE_DELAY": "0",
                        "OPENROUTER_ENABLED": "false",
                    },
                    clear=False,
                ),
                patch(
                    "backend.services.llm_service.get_chat_model",
                    side_effect=fake_get_chat_model,
                ),
            ):
                with self.assertRaises(LLMServiceError):
                    invoke_with_resilience([HumanMessage(content="test")])
        finally:
            reset_workflow_context(token)

        self.assertEqual(calls, 1)


class TestFixBResearchRelevanceAndMemoryScoping(unittest.TestCase):
    """Verify current task stays primary and memory context is isolated from findings."""

    def test_writer_separates_background_context_from_research_findings(self) -> None:
        captured: list[list] = []

        class _CaptureModel:
            def invoke(self, messages):
                captured.append(list(messages))
                return AIMessage(content="# AI Agent Orchestration Frameworks Report")

        result = run_writer_agent(
            user_task="Compare AI agent orchestration frameworks",
            research_findings="LangGraph, CrewAI, and AutoGen overview.",
            memory_context="Relevant Long-Term Memories:\n- AI agents in healthcare triage.",
            model=_CaptureModel(),
        )

        self.assertEqual(result["status"], "completed")
        system_text = captured[0][0].content
        human_text = captured[0][1].content
        self.assertIn("primary instruction", system_text.lower())
        self.assertIn(
            "Background Context (use only if directly relevant to the current user task):",
            human_text,
        )
        # Healthcare memory must NOT be mixed inside the Research Findings section.
        findings_section = human_text.split("Analysis Results:")[0]
        self.assertIn("LangGraph, CrewAI, and AutoGen", findings_section)
        self.assertNotIn("healthcare triage", findings_section)

    def test_research_prompt_prioritizes_current_task_over_unrelated_memory(self) -> None:
        captured: list[list] = []

        class _CaptureModel:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                captured.append(list(messages))
                return AIMessage(content="Orchestration frameworks summary.")

        state = run_research_agent(
            query="Compare AI agent orchestration frameworks",
            memory_context="- AI agents in healthcare triage.",
            model=_CaptureModel(),
        )

        self.assertEqual(state["status"], "completed")
        sys_prompt = captured[0][0].content
        self.assertIn("primary instruction", sys_prompt.lower())
        self.assertIn(
            "Background Context (use only if directly relevant to the current user task):",
            sys_prompt,
        )

    def test_writer_handles_no_memory_cleanly(self) -> None:
        captured: list[list] = []

        class _CaptureModel:
            def invoke(self, messages):
                captured.append(list(messages))
                return AIMessage(content="# Clean Report")

        run_writer_agent(
            user_task="Compare AI agent orchestration frameworks",
            research_findings="LangGraph overview.",
            memory_context=None,
            model=_CaptureModel(),
        )
        self.assertNotIn("Background Context", captured[0][1].content)


class TestFixCSearchRedirectRejection(unittest.TestCase):
    """Verify known search-engine ad/tracking redirects are rejected with reason=redirect_url."""

    def test_known_redirect_urls_rejected(self) -> None:
        redirect_urls = [
            "https://www.bing.com/aclick?ld=abc123",
            "https://bing.com/ck/a?!&&p=xyz",
            "https://www.bing.com/fd/ls/GLinkPing.aspx?IG=1",
            "https://www.google.com/url?sa=t&url=https://example.com",
            "https://www.google.co.in/aclk?sa=l",
            "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com",
            "https://r.search.yahoo.com/_ylt=abc/RV=2/RE=1",
        ]
        for bad in redirect_urls:
            with self.subTest(url=bad):
                url, reason = validate_public_http_url(bad)
                self.assertIsNone(url)
                self.assertEqual(reason, "redirect_url")

    def test_legitimate_direct_urls_on_same_domains_allowed(self) -> None:
        valid_urls = [
            "https://www.bing.com/news",
            "https://cloud.google.com/blog/products/ai-machine-learning",
            "https://duckduckgo.com/about",
            "https://finance.yahoo.com/news/ai-agents",
            "https://example.com/articles/orchestration-frameworks",
        ]
        for good in valid_urls:
            with self.subTest(url=good):
                url, reason = validate_public_http_url(good)
                self.assertEqual(url, good)
                self.assertIsNone(reason)

    def test_perform_web_search_excludes_redirects_and_logs_info(self) -> None:
        class _MixedProvider:
            def search(self, query: str, max_results: int = 5):
                return [
                    {
                        "title": "Bing Ad",
                        "url": "https://www.bing.com/aclick?ld=secret",
                        "snippet": "Drop me.",
                    },
                    {
                        "title": "Direct Source",
                        "url": "https://example.com/langgraph",
                        "snippet": "Keep me.",
                    },
                ]

        with self.assertLogs("backend.tools.web_search", level="INFO") as logs:
            res = perform_web_search("langgraph", provider=_MixedProvider())

        self.assertEqual(res["status"], "success")
        self.assertEqual(len(res["results"]), 1)
        self.assertEqual(res["results"][0]["url"], "https://example.com/langgraph")
        self.assertTrue(any("reason=redirect_url" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
