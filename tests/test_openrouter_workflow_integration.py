"""Offline integration verification of OpenRouter fallback across all AgentOS workflows."""

import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from backend.agents.analysis_agent import run_analysis_agent
from backend.agents.research_agent import run_research_agent
from backend.agents.reviewer_agent import run_reviewer_agent
from backend.agents.supervisor_agent import run_supervisor_workflow
from backend.agents.writer_agent import run_writer_agent
from backend.memory.context import retrieve_memory_context


class _FakeAPIError(Exception):
    """Stand-in matching Google/OpenRouter API error shape."""

    def __init__(self, code: int, status: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.response_json = {
            "error": {"code": code, "status": status, "message": message}
        }
        self.response = SimpleNamespace(status_code=code, headers={})


class _SequentialToolModel:
    """Mock model returning queued AIMessages and supporting bind_tools()."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.bound_tools = []
        self.call_count = 0

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, _messages):
        self.call_count += 1
        if not self._responses:
            raise RuntimeError("No more mock responses configured.")
        return self._responses.pop(0)


class _InMemoryMemoryService:
    """In-memory stand-in for MemoryService (never touches ChromaDB on disk)."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def search_memories(self, query: str, top_k: int = 3, conversation_id: str | None = None):
        return [
            r
            for r in self.records
            if r["metadata"].get("conversation_id") == conversation_id
        ][:top_k]

    def add_memory(
        self,
        content: str,
        conversation_id: str | None = None,
        source_type: str = "manual",
    ):
        record = {
            "id": f"mem-{len(self.records) + 1}",
            "content": content,
            "score": 0.92,
            "metadata": {
                "conversation_id": conversation_id or "",
                "source_type": source_type,
            },
            "created": True,
        }
        self.records.append(record)
        return record


def _fallback_env(**overrides: str) -> dict[str, str]:
    env = {
        "LLM_PROVIDER": "gemini",
        "GOOGLE_API_KEY": "AIzaSyFakeGeminiKeyForIntegration01",
        "GEMINI_MODEL": "gemini-3.5-flash",
        "GEMINI_FALLBACK_MODEL": "",
        "OPENROUTER_ENABLED": "true",
        "OPENROUTER_API_KEY": "sk-or-v1-fakeopenrouterkeyintegration01",
        "OPENROUTER_MODEL": "openrouter/free",
        "LLM_MAX_RETRIES": "2",
        "LLM_MAX_TOTAL_RETRY_TIME": "90",
        "LLM_RETRY_BASE_DELAY": "0",
    }
    env.update(overrides)
    return env


class TestOpenRouterWorkflowIntegration(unittest.TestCase):
    """Verify Research, Analysis, Writer, Reviewer, and Supervisor with fallback."""

    def test_1_research_agent_fallback_tool_calling_and_sources(self) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked search tool."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "AgentOS Resilience",
                        "url": "https://example.com/agentos-resilience",
                        "snippet": "Fallback preserves sources.",
                    }
                ],
                "error": None,
            }

        gemini_model = MagicMock()
        gemini_model.bind_tools.return_value = gemini_model
        gemini_model.invoke.side_effect = _FakeAPIError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )
        or_model = _SequentialToolModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "AgentOS fallback"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="Research summary with https://example.com/agentos-resilience"
                ),
            ]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, _fallback_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_model,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_model,
            ),
        ):
            state = run_research_agent(
                query="Research AgentOS fallback",
                tools=[fake_search_web],
            )

        self.assertEqual(state["status"], "completed")
        self.assertEqual(gemini_model.invoke.call_count, 2)
        self.assertEqual(or_model.call_count, 2)
        self.assertTrue(any(isinstance(m, ToolMessage) for m in state["messages"]))
        self.assertEqual(
            state["sources"][0]["url"],
            "https://example.com/agentos-resilience",
        )

    def test_2_analysis_agent_structured_result_via_openrouter_fallback(self) -> None:
        gemini_model = MagicMock()
        gemini_model.invoke.side_effect = _FakeAPIError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )
        payload = {
            "summary": "Resilient multi-provider routing improves availability.",
            "key_findings": ["Instant 429 fallback"],
            "patterns": ["Single resilience wrapper"],
            "limitations": ["Free router variance"],
            "conclusions": ["Suitable for dev fallback"],
        }
        or_model = _SequentialToolModel(
            [AIMessage(content=f"```json\n{json.dumps(payload)}\n```")]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, _fallback_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_model,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_model,
            ),
        ):
            result = run_analysis_agent(
                user_task="Analyze fallback architecture",
                research_findings="Gemini 429 switched cleanly to OpenRouter.",
            )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["summary"], payload["summary"])
        self.assertEqual(result["key_findings"], ["Instant 429 fallback"])
        self.assertEqual(result["conclusions"], ["Suitable for dev fallback"])
        self.assertIsNone(result["error"])

    def test_3_writer_agent_structured_result_via_openrouter_fallback(self) -> None:
        gemini_model = MagicMock()
        gemini_model.invoke.side_effect = _FakeAPIError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )
        or_model = _SequentialToolModel(
            [
                AIMessage(
                    content="# Resilience Report\n\nSources:\n- https://example.com/s1"
                )
            ]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, _fallback_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_model,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_model,
            ),
        ):
            result = run_writer_agent(
                user_task="Write resilience report",
                research_findings="Verified fallback behavior.",
                sources=[{"title": "S1", "url": "https://example.com/s1"}],
            )

        self.assertEqual(result["status"], "completed")
        self.assertIn("https://example.com/s1", result["draft"])
        self.assertIsNone(result["error"])

    def test_4_reviewer_agent_structured_result_via_openrouter_fallback(self) -> None:
        gemini_model = MagicMock()
        gemini_model.invoke.side_effect = _FakeAPIError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )
        review_payload = {
            "approved": True,
            "feedback": "Clear, complete, and grounded in supplied sources.",
            "issues": [],
            "revised_draft": None,
        }
        or_model = _SequentialToolModel(
            [AIMessage(content=json.dumps(review_payload))]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, _fallback_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_model,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_model,
            ),
        ):
            result = run_reviewer_agent(
                user_task="Review resilience report",
                draft="# Resilience Report\n\nComplete draft.",
                research_findings="Verified fallback behavior.",
                sources=[{"title": "S1", "url": "https://example.com/s1"}],
            )

        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["approved"])
        self.assertEqual(result["issues"], [])
        self.assertIsNone(result["error"])

    def test_5_supervisor_full_pipeline_revision_and_memory_via_fallback(self) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked web search tool."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Fallback Spec",
                        "url": "https://example.com/fallback-spec",
                        "snippet": "Multi-provider workflow support.",
                    }
                ],
                "error": None,
            }

        conv_id = "22222222-2222-2222-2222-222222222222"
        memory_service = _InMemoryMemoryService()
        memory_service.add_memory(
            content="Previous conversation note about AgentOS resilience.",
            conversation_id=conv_id,
            source_type="supervisor_approved",
        )

        gemini_model = MagicMock()
        gemini_model.bind_tools.return_value = gemini_model
        gemini_model.invoke.side_effect = _FakeAPIError(
            429, "RESOURCE_EXHAUSTED", "quota exhausted"
        )

        or_model = _SequentialToolModel(
            [
                # Research turn 1: tool call
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "AI agent resilience"},
                            "id": "call_sup_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                # Research turn 2: summary
                AIMessage(
                    content="Findings from https://example.com/fallback-spec"
                ),
                # Analysis
                AIMessage(
                    content=json.dumps(
                        {
                            "summary": "Resilient routing works.",
                            "key_findings": ["Fallback kept sources"],
                            "patterns": [],
                            "limitations": [],
                            "conclusions": ["Ready for live test"],
                        }
                    )
                ),
                # Writer v1
                AIMessage(content="Draft v1 needing more detail."),
                # Reviewer rejects v1 -> triggers bounded revision
                AIMessage(
                    content=json.dumps(
                        {
                            "approved": False,
                            "feedback": "Include the source URL.",
                            "issues": ["Missing source citation"],
                            "revised_draft": None,
                        }
                    )
                ),
                # Writer v2 (addresses feedback)
                AIMessage(
                    content="# Final Resilience Report\n\nSource: https://example.com/fallback-spec"
                ),
                # Reviewer approves v2
                AIMessage(
                    content=json.dumps(
                        {
                            "approved": True,
                            "feedback": "Approved with citation.",
                            "issues": [],
                            "revised_draft": None,
                        }
                    )
                ),
            ]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, _fallback_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_model,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_model,
            ),
        ):
            final_state = run_supervisor_workflow(
                query="Research AI agent resilience and prepare a structured report",
                tools=[fake_search_web],
                memory_service=memory_service,
                conversation_id=conv_id,
                max_revisions=1,
            )

        self.assertEqual(final_state["status"], "completed")
        self.assertEqual(final_state["revision_count"], 1)
        self.assertEqual(final_state["conversation_id"], conv_id)
        self.assertEqual(len(final_state["retrieved_memories"]), 1)
        self.assertTrue(final_state["memory_saved"])
        self.assertEqual(
            final_state["sources"][0]["url"],
            "https://example.com/fallback-spec",
        )
        self.assertIn("https://example.com/fallback-spec", final_state["final_output"])
        self.assertTrue(final_state["review_result"]["approved"])
        # Sticky workflow fallback tries Gemini once on quota exhaustion, then
        # routes all remaining 6 invocations directly to OpenRouter.
        self.assertEqual(gemini_model.invoke.call_count, 1)
        self.assertEqual(or_model.call_count, 7)
        # Memory service now has original memory + newly saved approved report.
        self.assertEqual(len(memory_service.records), 2)

    def test_6_gemini_success_does_not_activate_openrouter_fallback(self) -> None:
        gemini_model = _SequentialToolModel(
            [
                AIMessage(content="Direct research from Gemini."),
                AIMessage(content=json.dumps({"summary": "Gemini analysis."})),
                AIMessage(content="Gemini draft report."),
                AIMessage(
                    content=json.dumps(
                        {
                            "approved": True,
                            "feedback": "Looks good.",
                            "issues": [],
                            "revised_draft": None,
                        }
                    )
                ),
            ]
        )
        openrouter_cls = MagicMock()

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, _fallback_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_model,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                openrouter_cls,
            ),
        ):
            final_state = run_supervisor_workflow(
                query="Research AI resilience and prepare a structured report"
            )

        self.assertEqual(final_state["status"], "completed")
        self.assertEqual(gemini_model.call_count, 4)
        openrouter_cls.assert_not_called()

    def test_7_permanent_auth_error_never_triggers_openrouter_fallback(self) -> None:
        gemini_model = MagicMock()
        gemini_model.bind_tools.return_value = gemini_model
        gemini_model.invoke.side_effect = _FakeAPIError(
            401, "UNAUTHENTICATED", "Invalid Gemini API key"
        )
        openrouter_cls = MagicMock()
        memory_service = _InMemoryMemoryService()

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(os.environ, _fallback_env(), clear=False),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_model,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                openrouter_cls,
            ),
        ):
            final_state = run_supervisor_workflow(
                query="Research AI resilience and prepare a report",
                memory_service=memory_service,
                conversation_id="33333333-3333-3333-3333-333333333333",
            )

        self.assertEqual(final_state["status"], "failed")
        self.assertEqual(gemini_model.invoke.call_count, 1)
        openrouter_cls.assert_not_called()
        self.assertFalse(final_state["memory_saved"])
        self.assertEqual(len(memory_service.records), 0)
        self.assertIn("http_status=401", final_state["error"])


if __name__ == "__main__":
    unittest.main()
