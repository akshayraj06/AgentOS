"""Offline tests for bounded tool execution and forced final synthesis in Research Agent."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from backend.agents.research_agent import (
    DEFAULT_MAX_TOOL_CALLS,
    run_research_agent,
)


class _TrackingToolLoopModel:
    """Mock model recording bind_tools() calls and incoming message history per turn."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.bind_calls: list[list] = []
        self.invocations: list[tuple[bool, list]] = []
        self._currently_bound = False

    def bind_tools(self, tools):
        self.bind_calls.append(list(tools))
        self._currently_bound = True
        return self

    def invoke(self, messages):
        bound_flag = self._currently_bound
        # Reset after each call so unbound synthesis invocations are detected accurately.
        self._currently_bound = False
        self.invocations.append((bound_flag, list(messages)))
        if not self._responses:
            raise RuntimeError("No more mock responses configured.")
        return self._responses.pop(0)


class _FakeQuotaError(Exception):
    """Stand-in for HTTP 429 RESOURCE_EXHAUSTED from Gemini."""

    def __init__(self) -> None:
        super().__init__("quota exhausted")
        self.code = 429
        self.response_json = {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "quota exhausted",
            }
        }
        self.response = SimpleNamespace(status_code=429, headers={})


def _make_search_tool(exec_log: list[str]):
    @tool("search_web")
    def fake_search_web(query: str, max_results: int = 5) -> dict:
        """Mocked search_web tool."""
        idx = len(exec_log) + 1
        exec_log.append(query)
        return {
            "status": "success",
            "query": query,
            "results": [
                {
                    "title": f"Source {idx}",
                    "url": f"https://example.com/source-{idx}",
                    "snippet": f"Retrieved snippet {idx} for {query}.",
                }
            ],
            "error": None,
        }

    return fake_search_web


def _tool_call_msg(call_id: str, query: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_web",
                "args": {"query": query},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


class TestResearchAgentBoundedToolPolicy(unittest.TestCase):
    """Verify safe logging, 3-tool limit, forced tool-free synthesis, and fallback."""

    def test_1_normal_research_completes_without_reaching_limit(self) -> None:
        executed: list[str] = []
        model = _TrackingToolLoopModel(
            [
                _tool_call_msg("c1", "AI agents"),
                AIMessage(content="Summary referencing https://example.com/source-1"),
            ]
        )

        state = run_research_agent(
            query="Explain AI agents",
            model=model,
            tools=[_make_search_tool(executed)],
        )

        self.assertEqual(state["status"], "completed")
        self.assertEqual(executed, ["AI agents"])
        self.assertEqual(len(model.invocations), 2)
        self.assertEqual(state["sources"][0]["url"], "https://example.com/source-1")

    def test_2_to_5_three_tool_executions_trigger_synthesis_with_sources_and_no_fourth(
        self,
    ) -> None:
        executed: list[str] = []
        model = _TrackingToolLoopModel(
            [
                _tool_call_msg("c1", "query 1"),
                _tool_call_msg("c2", "query 2"),
                _tool_call_msg("c3", "query 3"),
                # 4th call is forced synthesis: receives all 3 ToolMessages, NO bound tools.
                AIMessage(
                    content=(
                        "Final synthesized summary citing "
                        "https://example.com/source-1, "
                        "https://example.com/source-2, "
                        "https://example.com/source-3."
                    )
                ),
            ]
        )

        self.assertEqual(DEFAULT_MAX_TOOL_CALLS, 3)
        state = run_research_agent(
            query="Deep research topic",
            model=model,
            tools=[_make_search_tool(executed)],
        )

        self.assertEqual(state["status"], "completed")
        self.assertIsNone(state["error"])
        # Exactly 3 tool executions — never a 4th.
        self.assertEqual(executed, ["query 1", "query 2", "query 3"])
        self.assertEqual(len(model.invocations), 4)
        # First 3 invocations bound tools; 4th (synthesis) did NOT bind tools.
        self.assertTrue(model.invocations[0][0])
        self.assertTrue(model.invocations[1][0])
        self.assertTrue(model.invocations[2][0])
        self.assertFalse(model.invocations[3][0])
        # Synthesis received all 3 ToolMessages.
        synth_messages = model.invocations[3][1]
        tool_msgs = [m for m in synth_messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 3)
        # All 3 source URLs preserved.
        urls = [s["url"] for s in state["sources"]]
        self.assertEqual(
            urls,
            [
                "https://example.com/source-1",
                "https://example.com/source-2",
                "https://example.com/source-3",
            ],
        )

    def test_6_final_synthesis_cannot_trigger_fourth_tool_call(self) -> None:
        executed: list[str] = []
        # Even if a misbehaving model emits a tool_call with empty text during synthesis,
        # no 4th tool execution occurs and sources remain preserved.
        model = _TrackingToolLoopModel(
            [
                _tool_call_msg("c1", "q1"),
                _tool_call_msg("c2", "q2"),
                _tool_call_msg("c3", "q3"),
                _tool_call_msg("c4_blocked", "q4_must_not_run"),
            ]
        )

        state = run_research_agent(
            query="Looping model test",
            model=model,
            tools=[_make_search_tool(executed)],
        )

        self.assertEqual(executed, ["q1", "q2", "q3"])
        self.assertEqual(len(model.invocations), 4)
        self.assertFalse(model.invocations[3][0])
        self.assertEqual(state["status"], "failed")
        self.assertIn("Final synthesis returned no usable summary", state["error"])
        self.assertEqual(len(state["sources"]), 3)

    def test_7_final_synthesis_failure_returns_safe_error_and_preserves_sources(
        self,
    ) -> None:
        executed: list[str] = []

        class _FailOnSynthesisModel:
            def __init__(self) -> None:
                self.calls = 0

            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                self.calls += 1
                if self.calls <= 3:
                    return _tool_call_msg(f"c{self.calls}", f"q{self.calls}")
                raise RuntimeError("synthesis upstream failure")

        state = run_research_agent(
            query="Synthesis failure test",
            model=_FailOnSynthesisModel(),
            tools=[_make_search_tool(executed)],
        )

        self.assertEqual(executed, ["q1", "q2", "q3"])
        self.assertEqual(state["status"], "failed")
        self.assertIn("Final synthesis failed", state["error"])
        self.assertEqual(len(state["sources"]), 3)

    def test_8_gemini_to_openrouter_fallback_still_works_with_synthesis(self) -> None:
        executed: list[str] = []
        gemini_client = MagicMock()
        gemini_client.bind_tools.return_value = gemini_client
        gemini_client.invoke.side_effect = _FakeQuotaError()

        openrouter_model = _TrackingToolLoopModel(
            [
                _tool_call_msg("or1", "q1"),
                _tool_call_msg("or2", "q2"),
                _tool_call_msg("or3", "q3"),
                AIMessage(content="OpenRouter synthesized summary with sources."),
            ]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeGeminiKeyForToolLimit01",
                    "GEMINI_MODEL": "gemini-3.5-flash",
                    "GEMINI_FALLBACK_MODEL": "",
                    "OPENROUTER_ENABLED": "true",
                    "OPENROUTER_API_KEY": "sk-or-v1-fakeopenrouterkeytoollimit01",
                    "OPENROUTER_MODEL": "openrouter/free",
                    "LLM_MAX_RETRIES": "2",
                    "LLM_MAX_TOTAL_RETRY_TIME": "90",
                    "LLM_RETRY_BASE_DELAY": "0",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_client,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=openrouter_model,
            ),
        ):
            state = run_research_agent(
                query="Fallback synthesis test",
                tools=[_make_search_tool(executed)],
            )

        self.assertEqual(state["status"], "completed")
        self.assertEqual(executed, ["q1", "q2", "q3"])
        self.assertEqual(len(openrouter_model.invocations), 4)
        self.assertFalse(openrouter_model.invocations[3][0])
        self.assertEqual(len(state["sources"]), 3)


if __name__ == "__main__":
    unittest.main()
