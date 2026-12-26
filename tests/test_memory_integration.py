"""Offline integration tests for Phase 6C semantic memory + multi-agent workflows."""

import json
import unittest
from unittest.mock import MagicMock
import uuid

import chromadb
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from backend.agents.supervisor_agent import run_supervisor_workflow
from backend.api.supervisor import get_optional_memory_service, get_supervisor_model
from backend.main import app
from backend.memory.context import (
    contains_sensitive_data,
    retrieve_memory_context,
    save_workflow_memory,
    should_save_memory,
)
from backend.memory.embeddings import DeterministicFakeEmbeddingProvider
from backend.memory.memory_service import MemoryService


def _make_memory_service() -> MemoryService:
    client = chromadb.EphemeralClient()
    return MemoryService(
        client=client,
        collection_name=f"test_integ_{uuid.uuid4().hex}",
        embedding_provider=DeterministicFakeEmbeddingProvider(dimension=32),
    )


class _RecordingMockModel:
    """Fake chat model returning preconfigured responses and recording prompts."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = [AIMessage(content=r) for r in responses]
        self.invocations: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.invocations.append(list(messages))
        return self._responses.pop(0)


class TestMemoryContextHelpers(unittest.TestCase):
    """Test safety, similarity normalization, and isolation helpers."""

    def test_sensitive_data_detection(self) -> None:
        self.assertTrue(contains_sensitive_data("key is sk-proj1234567890abcdef"))
        self.assertTrue(contains_sensitive_data("OPENAI_API_KEY=abc123456"))
        self.assertTrue(
            contains_sensitive_data("postgresql+psycopg://u:p@localhost:5432/db")
        )
        self.assertTrue(contains_sensitive_data("Bearer abcdef1234567890"))
        self.assertTrue(contains_sensitive_data("password=supersecret"))
        self.assertFalse(
            contains_sensitive_data("AI agents improve healthcare triage workflows.")
        )

    def test_should_save_memory_rules(self) -> None:
        long_text = "AI agents significantly improve triage speed in clinics."
        self.assertTrue(should_save_memory(long_text, status="completed", approved=True))
        self.assertFalse(should_save_memory(long_text, status="failed", approved=True))
        self.assertFalse(should_save_memory(long_text, status="completed", approved=False))
        self.assertFalse(should_save_memory("Too short.", status="completed", approved=True))
        self.assertFalse(
            should_save_memory(
                "Do not save password=mysecretvalue in memory.",
                status="completed",
                approved=True,
            )
        )

    def test_similarity_threshold_and_distance_normalization(self) -> None:
        mock_service = MagicMock()
        mock_service.search_memories.return_value = [
            {
                "id": "m1",
                "content": "High similarity memory via raw distance.",
                "distance": 0.1,  # normalized similarity = 0.9
                "metadata": {"conversation_id": "conv-1"},
            },
            {
                "id": "m2",
                "content": "Low similarity memory filtered out.",
                "distance": 0.85,  # normalized similarity = 0.15
                "metadata": {"conversation_id": "conv-1"},
            },
        ]

        kept, ctx, warning = retrieve_memory_context(
            mock_service,
            query="healthcare triage",
            conversation_id="conv-1",
            min_score=0.5,
        )

        self.assertIsNone(warning)
        self.assertEqual([m["id"] for m in kept], ["m1"])
        self.assertIn("High similarity memory", ctx)
        self.assertNotIn("Low similarity memory", ctx)

    def test_conversation_isolation_explicit_filter(self) -> None:
        service = _make_memory_service()
        service.add_memory(
            content="Secret preference for conversation B only.",
            conversation_id="conv-b",
            source_type="supervisor_approved",
        )

        # Without conversation_id, no memories are retrieved.
        none_kept, none_ctx, _ = retrieve_memory_context(
            service, query="Secret preference", conversation_id=None
        )
        self.assertEqual(none_kept, [])
        self.assertEqual(none_ctx, "")

        # With conv-a, conv-b's memory is never leaked.
        a_kept, a_ctx, _ = retrieve_memory_context(
            service, query="Secret preference", conversation_id="conv-a"
        )
        self.assertEqual(a_kept, [])
        self.assertEqual(a_ctx, "")


class TestSupervisorMemoryIntegration(unittest.TestCase):
    """Test end-to-end Supervisor workflow integration with ChromaDB memory."""

    def test_retrieves_memory_injects_context_and_saves_approved_output(self) -> None:
        service = _make_memory_service()
        service.add_memory(
            content="Research the impact of AI agents in healthcare triage",
            conversation_id="conv-1",
            source_type="supervisor_approved",
        )

        research_model = _RecordingMockModel(["Research summary on healthcare AI."])
        analysis_model = _RecordingMockModel(
            [json.dumps({"summary": "Improves speed."})]
        )
        writer_model = _RecordingMockModel(
            ["# Healthcare Report\n\nApproved summary of AI agents in healthcare triage."]
        )
        reviewer_model = _RecordingMockModel(
            [
                json.dumps(
                    {
                        "approved": True,
                        "feedback": "Approved.",
                        "issues": [],
                        "revised_draft": None,
                    }
                )
            ]
        )

        state = run_supervisor_workflow(
            query="Research the impact of AI agents in healthcare triage",
            research_model=research_model,
            analysis_model=analysis_model,
            writer_model=writer_model,
            reviewer_model=reviewer_model,
            memory_service=service,
            conversation_id="conv-1",
            memory_min_score=0.2,
        )

        self.assertEqual(state["status"], "completed")
        self.assertEqual(len(state["retrieved_memories"]), 1)
        self.assertIn(
            "Relevant Long-Term Memories",
            research_model.invocations[0][0].content,
        )
        self.assertTrue(state["memory_saved"])
        self.assertIsNone(state["memory_warning"])

        # Re-running the same approved output prevents duplicate storage.
        duplicate_saved, dup_warn = save_workflow_memory(
            service=service,
            content=state["final_output"],
            conversation_id="conv-1",
            source_type="supervisor_approved",
            status="completed",
            approved=True,
        )
        self.assertFalse(duplicate_saved)
        self.assertIsNone(dup_warn)

    def test_rejected_output_is_not_saved(self) -> None:
        service = _make_memory_service()
        research_model = _RecordingMockModel(["Findings."])
        analysis_model = _RecordingMockModel([json.dumps({"summary": "Summary."})])
        writer_model = _RecordingMockModel(
            [
                "Unapproved draft version one with sufficient length.",
                "Unapproved draft version two with sufficient length.",
            ]
        )
        reviewer_model = _RecordingMockModel(
            [
                json.dumps(
                    {
                        "approved": False,
                        "feedback": "Needs more evidence.",
                        "issues": ["Insufficient evidence"],
                        "revised_draft": None,
                    }
                ),
                json.dumps(
                    {
                        "approved": False,
                        "feedback": "Still incomplete.",
                        "issues": ["Missing citations"],
                        "revised_draft": None,
                    }
                ),
            ]
        )

        state = run_supervisor_workflow(
            query="Research AI trends and prepare a report",
            research_model=research_model,
            analysis_model=analysis_model,
            writer_model=writer_model,
            reviewer_model=reviewer_model,
            memory_service=service,
            conversation_id="conv-reject",
            max_revisions=1,
        )

        self.assertEqual(state["status"], "completed_with_revision_notes")
        self.assertFalse(state["memory_saved"])

    def test_memory_retrieval_and_storage_failures_do_not_crash_workflow(self) -> None:
        failing_service = MagicMock()
        failing_service.search_memories.side_effect = RuntimeError("internal db crash")
        failing_service.add_memory.side_effect = RuntimeError("disk full at C:/secret")

        model = _RecordingMockModel(
            [
                "Research findings.",
                json.dumps({"summary": "Analysis summary."}),
                "# Final Report\n\nComplete approved report on AI workflows.",
                json.dumps(
                    {
                        "approved": True,
                        "feedback": "Looks good.",
                        "issues": [],
                        "revised_draft": None,
                    }
                ),
            ]
        )

        state = run_supervisor_workflow(
            query="Research AI workflows and prepare a report",
            model=model,
            memory_service=failing_service,
            conversation_id="conv-err",
        )

        self.assertEqual(state["status"], "completed")
        self.assertFalse(state["memory_saved"])
        self.assertIsNotNone(state["memory_warning"])
        self.assertNotIn("internal db crash", state["memory_warning"])
        self.assertNotIn("C:/secret", state["memory_warning"])


class TestSupervisorMemoryAPI(unittest.TestCase):
    """Test POST /api/agents/supervisor with and without conversation_id."""

    def setUp(self) -> None:
        from unittest.mock import patch
        from backend.api.auth import get_current_user

        self.user = MagicMock(
            id="00000000-0000-0000-0000-0000000000b1",
            role="user",
            is_active=True,
        )
        self.memory_service = _make_memory_service()
        app.dependency_overrides[get_optional_memory_service] = (
            lambda: self.memory_service
        )
        app.dependency_overrides[get_current_user] = lambda: self.user
        self._conv_patch = patch(
            "backend.api.supervisor.get_conversation_for_owner",
            return_value=MagicMock(id="00000000-0000-0000-0000-0000000000c1"),
        )
        self._conv_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self._conv_patch.stop()
        app.dependency_overrides.clear()

    def test_supervisor_api_with_and_without_conversation_id(self) -> None:
        def make_model():
            return _RecordingMockModel(
                [
                    "Research findings on healthcare AI.",
                    json.dumps({"summary": "Positive impact."}),
                    "# Healthcare Report\n\nApproved final report on AI in healthcare.",
                    json.dumps(
                        {
                            "approved": True,
                            "feedback": "Approved.",
                            "issues": [],
                            "revised_draft": None,
                        }
                    ),
                ]
            )

        # Without conversation_id (backward-compatible)
        app.dependency_overrides[get_supervisor_model] = make_model
        res_no_conv = self.client.post(
            "/api/agents/supervisor",
            json={"query": "Research AI in healthcare and prepare a report"},
        )
        self.assertEqual(res_no_conv.status_code, 200)
        self.assertFalse(res_no_conv.json()["memory_saved"])
        self.assertEqual(res_no_conv.json()["retrieved_memories"], [])

        # With conversation_id (saves approved memory)
        app.dependency_overrides[get_supervisor_model] = make_model
        res_with_conv = self.client.post(
            "/api/agents/supervisor",
            json={
                "query": "Research AI in healthcare and prepare a report",
                "conversation_id": "conv-api-1",
            },
        )
        self.assertEqual(res_with_conv.status_code, 200)
        self.assertTrue(res_with_conv.json()["memory_saved"])


if __name__ == "__main__":
    unittest.main()
