"""Offline tests for Phase 8.2 LangGraph HITL interrupt() and Command(resume=...)."""

import json
from types import SimpleNamespace
import unittest
import uuid

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from backend.agents.supervisor_agent import (
    DEFAULT_APPROVAL_ACTION_TYPE,
    DEFAULT_APPROVAL_STEP,
    resume_supervisor_workflow,
    run_supervisor_workflow,
)


class _SequentialModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, _messages):
        return self._responses.pop(0)


class _FakeApprovalService:
    """In-memory idempotent stand-in for Phase 8.1 approval_service."""

    def __init__(self) -> None:
        self.records: dict[str, SimpleNamespace] = {}
        self.by_task_step: dict[tuple[str, str], str] = {}
        self.create_calls = 0

    def create_approval_request(
        self,
        *,
        task_id: str,
        action_type: str,
        action_summary: str,
        requested_by_agent: str,
        action_payload: dict | None = None,
        conversation_id: str | None = None,
        approval_step: str = "default",
    ):
        self.create_calls += 1
        key = (task_id, approval_step)
        if key in self.by_task_step:
            return self.records[self.by_task_step[key]]
        approval_id = str(uuid.uuid4())
        rec = SimpleNamespace(
            id=approval_id,
            task_id=task_id,
            conversation_id=conversation_id,
            action_type=action_type,
            action_summary=action_summary,
            action_payload=action_payload or {},
            requested_by_agent=requested_by_agent,
            approval_step=approval_step,
            status="pending",
        )
        self.records[approval_id] = rec
        self.by_task_step[key] = approval_id
        return rec

    def get_approval_request(self, approval_id: str):
        return self.records.get(approval_id)

    def set_decision(self, approval_id: str, decision: str) -> None:
        self.records[approval_id].status = decision


class _InMemoryMemoryService:
    def __init__(self) -> None:
        self.saved: list[str] = []

    def search_memories(self, query: str, top_k: int = 3, conversation_id: str | None = None):
        return []

    def add_memory(self, content: str, conversation_id: str | None = None, source_type: str = "manual"):
        self.saved.append(content)
        return {"id": f"mem-{len(self.saved)}", "content": content, "created": True}


def _full_pipeline_model(draft: str = "# Approved Report\n\nDetailed verified summary content.") -> _SequentialModel:
    return _SequentialModel(
        [
            AIMessage(content="Research findings about AgentOS."),
            AIMessage(content=json.dumps({"summary": "Analysis summary."})),
            AIMessage(content=draft),
            AIMessage(
                content=json.dumps(
                    {
                        "approved": True,
                        "feedback": "Looks solid.",
                        "issues": [],
                        "revised_draft": None,
                    }
                )
            ),
        ]
    )


class TestHITLLangGraphInterruptResume(unittest.TestCase):
    """Verify opt-in approval pause, resume validation, idempotency, and memory safety."""

    def test_approval_disabled_leaves_existing_workflow_unchanged(self) -> None:
        mem = _InMemoryMemoryService()
        final_state = run_supervisor_workflow(
            query="Research AI orchestration and prepare a report",
            model=_full_pipeline_model(),
            memory_service=mem,
            conversation_id="11111111-1111-1111-1111-111111111111",
            require_approval=False,
        )
        self.assertEqual(final_state["status"], "completed")
        self.assertIsNone(final_state["approval_id"])
        self.assertTrue(final_state["memory_saved"])
        self.assertEqual(len(mem.saved), 1)

    def test_approval_enabled_pauses_creates_pending_record_and_skips_memory_save(
        self,
    ) -> None:
        checkpointer = InMemorySaver()
        approvals = _FakeApprovalService()
        mem = _InMemoryMemoryService()
        task_id = str(uuid.uuid4())

        paused = run_supervisor_workflow(
            query="Research AI orchestration and prepare a report",
            model=_full_pipeline_model(),
            checkpointer=checkpointer,
            approval_service=approvals,
            memory_service=mem,
            conversation_id="22222222-2222-2222-2222-222222222222",
            task_id=task_id,
            require_approval=True,
        )

        self.assertEqual(paused["status"], "awaiting_approval")
        self.assertEqual(paused["approval_status"], "pending")
        self.assertFalse(paused["memory_saved"])
        self.assertEqual(len(mem.saved), 0)
        self.assertEqual(len(approvals.records), 1)
        rec = approvals.get_approval_request(paused["approval_id"])
        self.assertEqual(rec.status, "pending")
        self.assertEqual(rec.action_type, DEFAULT_APPROVAL_ACTION_TYPE)
        self.assertEqual(rec.approval_step, DEFAULT_APPROVAL_STEP)

    def test_resume_approved_completes_saves_memory_and_prevents_duplicate_records(
        self,
    ) -> None:
        checkpointer = InMemorySaver()
        approvals = _FakeApprovalService()
        mem = _InMemoryMemoryService()
        task_id = str(uuid.uuid4())

        paused = run_supervisor_workflow(
            query="Research AI orchestration and prepare a report",
            model=_full_pipeline_model(),
            checkpointer=checkpointer,
            approval_service=approvals,
            memory_service=mem,
            conversation_id="33333333-3333-3333-3333-333333333333",
            task_id=task_id,
            require_approval=True,
        )
        approval_id = paused["approval_id"]
        approvals.set_decision(approval_id, "approved")

        resumed = resume_supervisor_workflow(
            task_id=task_id,
            resume_payload={"approval_id": approval_id, "decision": "approved"},
            checkpointer=checkpointer,
            approval_service=approvals,
            memory_service=mem,
        )

        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["approval_status"], "approved")
        self.assertTrue(resumed["memory_saved"])
        self.assertEqual(len(mem.saved), 1)
        # Replay called create_approval_request again, but only 1 record was stored.
        self.assertGreaterEqual(approvals.create_calls, 2)
        self.assertEqual(len(approvals.records), 1)

    def test_resume_rejected_terminates_safely_without_saving_memory(self) -> None:
        checkpointer = InMemorySaver()
        approvals = _FakeApprovalService()
        mem = _InMemoryMemoryService()
        task_id = str(uuid.uuid4())

        paused = run_supervisor_workflow(
            query="Research AI orchestration and prepare a report",
            model=_full_pipeline_model(),
            checkpointer=checkpointer,
            approval_service=approvals,
            memory_service=mem,
            conversation_id="44444444-4444-4444-4444-444444444444",
            task_id=task_id,
            require_approval=True,
        )
        approval_id = paused["approval_id"]
        approvals.set_decision(approval_id, "rejected")

        resumed = resume_supervisor_workflow(
            task_id=task_id,
            resume_payload={"approval_id": approval_id, "decision": "rejected"},
            checkpointer=checkpointer,
            approval_service=approvals,
            memory_service=mem,
        )

        self.assertEqual(resumed["status"], "rejected")
        self.assertEqual(resumed["approval_status"], "rejected")
        self.assertEqual(resumed["final_output"], "")
        self.assertFalse(resumed["memory_saved"])
        self.assertEqual(len(mem.saved), 0)

    def test_resume_with_mismatched_approval_id_or_invalid_decision_fails(self) -> None:
        for payload in (
            {"approval_id": str(uuid.uuid4()), "decision": "approved"},
            {"approval_id": "PLACEHOLDER", "decision": "maybe"},
            {"approval_id": "PLACEHOLDER", "decision": "approved"},  # persisted still pending
        ):
            with self.subTest(payload=payload):
                checkpointer = InMemorySaver()
                approvals = _FakeApprovalService()
                mem = _InMemoryMemoryService()
                task_id = str(uuid.uuid4())

                paused = run_supervisor_workflow(
                    query="Research AI orchestration and prepare a report",
                    model=_full_pipeline_model(),
                    checkpointer=checkpointer,
                    approval_service=approvals,
                    memory_service=mem,
                    task_id=task_id,
                    require_approval=True,
                )
                test_payload = dict(payload)
                if test_payload["approval_id"] == "PLACEHOLDER":
                    test_payload["approval_id"] = paused["approval_id"]

                resumed = resume_supervisor_workflow(
                    task_id=task_id,
                    resume_payload=test_payload,
                    checkpointer=checkpointer,
                    approval_service=approvals,
                    memory_service=mem,
                )
                self.assertEqual(resumed["status"], "failed")
                self.assertFalse(resumed["memory_saved"])
                self.assertEqual(len(mem.saved), 0)

    def test_resume_requires_same_thread_id(self) -> None:
        checkpointer = InMemorySaver()
        approvals = _FakeApprovalService()
        task_id = str(uuid.uuid4())

        paused = run_supervisor_workflow(
            query="Research AI orchestration and prepare a report",
            model=_full_pipeline_model(),
            checkpointer=checkpointer,
            approval_service=approvals,
            task_id=task_id,
            require_approval=True,
        )
        wrong_task_id = str(uuid.uuid4())
        resumed = resume_supervisor_workflow(
            task_id=wrong_task_id,
            resume_payload={"approval_id": paused["approval_id"], "decision": "approved"},
            checkpointer=checkpointer,
            approval_service=approvals,
        )
        self.assertEqual(resumed["status"], "failed")
        self.assertIn("No checkpoint found", resumed["error"])


if __name__ == "__main__":
    unittest.main()
