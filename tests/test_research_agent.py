"""Automated tests for the LangGraph tool-calling Research Agent and API."""

import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from backend.agents.research_agent import run_research_agent
from backend.api.agents import get_llm_model
from backend.api.auth import get_current_user
from backend.main import app


class _SequentialMockModel:
    """Fake chat model supporting `bind_tools` and sequential responses."""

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


class _LoopingMockModel:
    """Fake chat model that always requests a tool call to test recursion limits."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_web",
                    "args": {"query": "endless loop"},
                    "id": "call_loop",
                    "type": "tool_call",
                }
            ],
        )


class TestResearchAgentWorkflow(unittest.TestCase):
    """Test the LangGraph Research Agent with injectable models and tools."""

    def test_model_responds_without_requesting_tool(self) -> None:
        """Agent completes directly when the model does not emit tool_calls."""
        model = _SequentialMockModel(
            [AIMessage(content="Direct answer from background knowledge.")]
        )

        state = run_research_agent(query="What is a state graph?", model=model)

        self.assertEqual(state["status"], "completed")
        self.assertEqual(
            state["research_result"],
            "Direct answer from background knowledge.",
        )
        self.assertIsNone(state["error"])
        self.assertEqual(state["sources"], [])
        self.assertEqual(len(model.bound_tools), 1)
        self.assertEqual(model.bound_tools[0].name, "search_web")
        self.assertEqual(len(model.invocations), 1)
        self.assertIsInstance(model.invocations[0][0], SystemMessage)
        self.assertIsInstance(model.invocations[0][1], HumanMessage)

    def test_model_requests_tool_and_uses_tool_results(self) -> None:
        """Agent executes requested tool, returns ToolMessage, and summarizes."""
        executed_queries: list[str] = []

        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked web search tool."""
            executed_queries.append(query)
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Latest AI News",
                        "url": "https://example.com/ai-news",
                        "snippet": "New open-weight models released.",
                    }
                ],
                "error": None,
            }

        model = _SequentialMockModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "latest AI developments"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="Based on search results, new open-weight models were released (https://example.com/ai-news)."
                ),
            ]
        )

        state = run_research_agent(
            query="Explain the latest AI developments",
            model=model,
            tools=[fake_search_web],
        )

        self.assertEqual(state["status"], "completed")
        self.assertIsNone(state["error"])
        self.assertEqual(executed_queries, ["latest AI developments"])
        self.assertEqual(len(model.invocations), 2)
        self.assertTrue(
            any(isinstance(msg, ToolMessage) for msg in model.invocations[1])
        )
        self.assertEqual(
            state["sources"],
            [
                {
                    "title": "Latest AI News",
                    "url": "https://example.com/ai-news",
                    "snippet": "New open-weight models released.",
                }
            ],
        )
        self.assertIn("https://example.com/ai-news", state["research_result"])

    def test_tool_execution_limit_prevents_infinite_loop(self) -> None:
        """Exceeding recursion_limit returns status='failed' safely."""

        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked web search tool."""
            return {"status": "empty", "query": query, "results": [], "error": None}

        state = run_research_agent(
            query="Loop forever",
            model=_LoopingMockModel(),
            tools=[fake_search_web],
            recursion_limit=4,
        )

        self.assertEqual(state["status"], "failed")
        self.assertIn("maximum tool execution limit", state["error"])

    def test_empty_query_sets_failed_status(self) -> None:
        """Empty or whitespace queries fail cleanly without calling the model."""
        model = _SequentialMockModel([])

        state = run_research_agent(query="   ", model=model)

        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["research_result"], "")
        self.assertEqual(state["error"], "Research query cannot be empty.")
        self.assertEqual(model.invocations, [])

    def test_model_failure_sets_failed_status(self) -> None:
        """Model exceptions are caught and reflected in status and error."""
        mock_model = MagicMock()
        mock_model.bind_tools.return_value = mock_model
        mock_model.invoke.side_effect = RuntimeError("Simulated API failure")

        with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=False):
            state = run_research_agent(query="Explain LangGraph", model=mock_model)

        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["research_result"], "")
        self.assertIn("Failed to get a response from OpenAI", state["error"])


class TestResearchAgentEndpoint(unittest.TestCase):
    """Test POST /api/agents/research via FastAPI TestClient."""

    def setUp(self) -> None:
        self.client = TestClient(app)
        self.user = MagicMock(
            id="00000000-0000-0000-0000-0000000000d6",
            role="user",
            is_active=True,
        )
        app.dependency_overrides[get_current_user] = lambda: self.user

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_research_endpoint_success_without_sources(self) -> None:
        """POST /api/agents/research returns 200 and backward-compatible JSON."""
        model = _SequentialMockModel(
            [AIMessage(content="Summary of recent AI developments.")]
        )
        app.dependency_overrides[get_llm_model] = lambda: model

        response = self.client.post(
            "/api/agents/research",
            json={"query": "Explain the latest developments in artificial intelligence"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "query": "Explain the latest developments in artificial intelligence",
                "result": "Summary of recent AI developments.",
                "status": "completed",
                "sources": [],
            },
        )

    def test_research_endpoint_rejects_empty_query(self) -> None:
        """POST /api/agents/research returns 422 for blank queries."""
        response = self.client.post(
            "/api/agents/research",
            json={"query": "   "},
        )

        self.assertEqual(response.status_code, 422)

    def test_research_endpoint_missing_api_key_returns_503(self) -> None:
        """Missing OPENAI_API_KEY returns a safe 503 error without leaking secrets."""
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": ""},
                clear=False,
            ),
        ):
            response = self.client.post(
                "/api/agents/research",
                json={"query": "Explain LangGraph"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("OPENAI_API_KEY is not configured", response.json()["detail"])

    def test_research_endpoint_model_error_returns_502(self) -> None:
        """Model execution failure returns 502 with a safe error detail."""
        mock_model = MagicMock()
        mock_model.bind_tools.return_value = mock_model
        mock_model.invoke.side_effect = RuntimeError("Upstream timeout")
        app.dependency_overrides[get_llm_model] = lambda: mock_model

        with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=False):
            response = self.client.post(
                "/api/agents/research",
                json={"query": "Explain LangGraph"},
            )

        self.assertEqual(response.status_code, 502)
        self.assertIn("Failed to get a response from OpenAI", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
