"""Automated offline tests for Phase 5 multi-agent orchestration."""

import json
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from backend.agents.analysis_agent import run_analysis_agent
from backend.agents.reviewer_agent import run_reviewer_agent
from backend.agents.supervisor_agent import (
    run_supervisor_workflow,
    select_specialist_plan,
)
from backend.agents.writer_agent import run_writer_agent
from backend.api.auth import get_current_user
from backend.api.supervisor import get_supervisor_model
from backend.main import app


class _FakeChatModel:
    """Simple injectable chat model returning preconfigured AIMessages."""

    def __init__(self, responses: list[str | AIMessage]) -> None:
        self._responses = [
            item if isinstance(item, AIMessage) else AIMessage(content=item)
            for item in responses
        ]
        self.calls: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self._responses:
            raise RuntimeError("No more fake responses configured.")
        return self._responses.pop(0)


class TestSpecialistAgents(unittest.TestCase):
    """Test Analysis, Writer, and Reviewer agents independently."""

    def test_analysis_agent_success(self) -> None:
        payload = {
            "summary": "AI agents improve healthcare triage.",
            "key_findings": ["Faster intake"],
            "patterns": ["Human-in-the-loop oversight"],
            "limitations": ["Data privacy constraints"],
            "conclusions": ["Promising with governance"],
        }
        model = _FakeChatModel([json.dumps(payload)])

        result = run_analysis_agent(
            user_task="Analyze AI in healthcare",
            research_findings="Hospitals use AI for triage.",
            model=model,
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["summary"], "AI agents improve healthcare triage.")
        self.assertEqual(result["key_findings"], ["Faster intake"])
        self.assertIsNone(result["error"])

    def test_analysis_agent_failure_on_empty_findings_and_model_error(self) -> None:
        empty_res = run_analysis_agent(user_task="Task", research_findings="   ")
        self.assertEqual(empty_res["status"], "failed")
        self.assertIn("Research findings are required", empty_res["error"])

        failing_model = MagicMock()
        failing_model.invoke.side_effect = RuntimeError("Upstream error")
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=False):
            err_res = run_analysis_agent(
                user_task="Task",
                research_findings="Some findings",
                model=failing_model,
            )
        self.assertEqual(err_res["status"], "failed")
        self.assertIn("Failed to get a response from OpenAI", err_res["error"])

    def test_writer_agent_success_and_failure(self) -> None:
        model = _FakeChatModel(["# Healthcare AI Report\n\nSources:\n- https://example.com"])
        result = run_writer_agent(
            user_task="Write report",
            research_findings="AI assists clinicians.",
            analysis_results={"summary": "Positive impact."},
            sources=[{"title": "Example", "url": "https://example.com"}],
            model=model,
        )

        self.assertEqual(result["status"], "completed")
        self.assertIn("https://example.com", result["draft"])
        self.assertIsNone(result["error"])

        fail_res = run_writer_agent(user_task="   ", model=model)
        self.assertEqual(fail_res["status"], "failed")
        self.assertIn("Writer task cannot be empty", fail_res["error"])

    def test_reviewer_agent_approval_and_rejection(self) -> None:
        approve_model = _FakeChatModel(
            [
                json.dumps(
                    {
                        "approved": True,
                        "feedback": "Clear and well-supported.",
                        "issues": [],
                        "revised_draft": None,
                    }
                )
            ]
        )
        approved = run_reviewer_agent(
            user_task="Write report",
            draft="Structured report.",
            research_findings="Evidence here.",
            model=approve_model,
        )
        self.assertEqual(approved["status"], "completed")
        self.assertTrue(approved["approved"])
        self.assertEqual(approved["issues"], [])

        reject_model = _FakeChatModel(
            [
                json.dumps(
                    {
                        "approved": False,
                        "feedback": "Missing limitations section.",
                        "issues": ["Add limitations"],
                        "revised_draft": "Revised structured report.",
                    }
                )
            ]
        )
        rejected = run_reviewer_agent(
            user_task="Write report",
            draft="Incomplete report.",
            model=reject_model,
        )
        self.assertEqual(rejected["status"], "completed")
        self.assertFalse(rejected["approved"])
        self.assertEqual(rejected["issues"], ["Add limitations"])
        self.assertEqual(rejected["revised_draft"], "Revised structured report.")


class TestSupervisorOrchestration(unittest.TestCase):
    """Test Supervisor routing, full pipeline, failure handling, and limits."""

    def test_supervisor_routing_plans(self) -> None:
        self.assertEqual(
            select_specialist_plan(
                "Research the impact of AI agents in healthcare and prepare a structured report"
            ),
            ["research", "analysis", "writer", "reviewer"],
        )
        self.assertEqual(
            select_specialist_plan("Write a short welcome email"),
            ["writer", "reviewer"],
        )
        self.assertEqual(
            select_specialist_plan("What is LangGraph?"),
            ["research"],
        )

    def test_full_research_analysis_writer_reviewer_workflow(self) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mock search tool."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "AI in Healthcare",
                        "url": "https://example.com/healthcare-ai",
                        "snippet": "AI improves diagnostic workflows.",
                    }
                ],
                "error": None,
            }

        research_model = _FakeChatModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "AI agents healthcare"},
                            "id": "call_hc",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Research summary: AI improves diagnostic workflows."),
            ]
        )
        analysis_model = _FakeChatModel(
            [
                json.dumps(
                    {
                        "summary": "Strong diagnostic benefits with governance needs.",
                        "key_findings": ["Diagnostic speed"],
                        "patterns": ["Workflow automation"],
                        "limitations": ["Validation required"],
                        "conclusions": ["Adopt with human oversight"],
                    }
                )
            ]
        )
        writer_model = _FakeChatModel(
            ["# Impact of AI Agents in Healthcare\n\nSource: https://example.com/healthcare-ai"]
        )
        reviewer_model = _FakeChatModel(
            [
                json.dumps(
                    {
                        "approved": True,
                        "feedback": "Accurate and well structured.",
                        "issues": [],
                        "revised_draft": None,
                    }
                )
            ]
        )

        final_state = run_supervisor_workflow(
            query="Research the impact of AI agents in healthcare and prepare a structured report",
            tools=[fake_search_web],
            research_model=research_model,
            analysis_model=analysis_model,
            writer_model=writer_model,
            reviewer_model=reviewer_model,
        )

        self.assertEqual(final_state["status"], "completed")
        self.assertIsNone(final_state["error"])
        self.assertEqual(
            final_state["plan"], ["research", "analysis", "writer", "reviewer"]
        )
        self.assertIn("Impact of AI Agents in Healthcare", final_state["final_output"])
        self.assertTrue(final_state["review_result"]["approved"])
        self.assertEqual(
            final_state["sources"][0]["url"], "https://example.com/healthcare-ai"
        )

    def test_reviewer_rejection_triggers_bounded_revision(self) -> None:
        research_model = _FakeChatModel(["Research findings."])
        analysis_model = _FakeChatModel([json.dumps({"summary": "Analysis."})])
        writer_model = _FakeChatModel(["Draft v1", "Draft v2"])
        reviewer_model = _FakeChatModel(
            [
                json.dumps(
                    {
                        "approved": False,
                        "feedback": "Needs clearer conclusion.",
                        "issues": ["Weak conclusion"],
                        "revised_draft": None,
                    }
                ),
                json.dumps(
                    {
                        "approved": True,
                        "feedback": "Looks great now.",
                        "issues": [],
                        "revised_draft": None,
                    }
                ),
            ]
        )

        final_state = run_supervisor_workflow(
            query="Research AI trends and write a report",
            research_model=research_model,
            analysis_model=analysis_model,
            writer_model=writer_model,
            reviewer_model=reviewer_model,
            max_revisions=1,
        )

        self.assertEqual(final_state["status"], "completed")
        self.assertEqual(final_state["revision_count"], 1)
        self.assertEqual(final_state["final_output"], "Draft v2")

    def test_specialist_failure_stops_workflow_safely(self) -> None:
        research_model = _FakeChatModel(["Research findings."])
        failing_analysis = MagicMock()
        failing_analysis.invoke.side_effect = RuntimeError("Analysis crash")

        with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=False):
            final_state = run_supervisor_workflow(
                query="Research AI trends and analyze them",
                research_model=research_model,
                analysis_model=failing_analysis,
            )

        self.assertEqual(final_state["status"], "failed")
        self.assertIn("Failed to get a response from OpenAI", final_state["error"])

    def test_workflow_iteration_limit_prevents_infinite_loop(self) -> None:
        research_model = _FakeChatModel(["Research findings."])
        analysis_model = _FakeChatModel([json.dumps({"summary": "Analysis."})])

        final_state = run_supervisor_workflow(
            query="Research AI trends and write a report",
            research_model=research_model,
            analysis_model=analysis_model,
            max_iterations=2,
        )

        self.assertEqual(final_state["status"], "failed")
        self.assertIn("maximum iteration limit", final_state["error"])


class TestSupervisorEndpoint(unittest.TestCase):
    """Test POST /api/agents/supervisor via FastAPI TestClient."""

    def setUp(self) -> None:
        self.client = TestClient(app)
        self.user = MagicMock(
            id="00000000-0000-0000-0000-0000000000d5",
            role="user",
            is_active=True,
        )
        app.dependency_overrides[get_current_user] = lambda: self.user

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_supervisor_endpoint_success(self) -> None:
        model = _FakeChatModel(
            [
                "Research summary on AI in healthcare.",
                json.dumps(
                    {
                        "summary": "Key healthcare insights.",
                        "key_findings": ["Improved triage"],
                        "patterns": [],
                        "limitations": [],
                        "conclusions": ["Helpful with oversight"],
                    }
                ),
                "# Healthcare AI Report\n\nSummary of findings.",
                json.dumps(
                    {
                        "approved": True,
                        "feedback": "Well structured.",
                        "issues": [],
                        "revised_draft": None,
                    }
                ),
            ]
        )
        app.dependency_overrides[get_supervisor_model] = lambda: model

        response = self.client.post(
            "/api/agents/supervisor",
            json={
                "query": "Research the impact of AI agents in healthcare and prepare a structured report"
            },
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "completed")
        self.assertIn("Healthcare AI Report", data["final_output"])
        self.assertEqual(
            data["plan"], ["research", "analysis", "writer", "reviewer"]
        )
        self.assertTrue(data["review"]["approved"])

    def test_supervisor_endpoint_rejects_empty_query(self) -> None:
        response = self.client.post("/api/agents/supervisor", json={"query": "   "})
        self.assertEqual(response.status_code, 422)

    def test_supervisor_endpoint_missing_api_key_returns_503(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": ""},
                clear=False,
            ),
        ):
            response = self.client.post(
                "/api/agents/supervisor",
                json={"query": "Research AI in healthcare"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("OPENAI_API_KEY is not configured", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
