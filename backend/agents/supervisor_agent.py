"""Supervisor Agent orchestrating specialist agents via LangGraph StateGraph."""

import logging
import time
from typing import Any
import uuid

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from backend.agents.analysis_agent import run_analysis_agent
from backend.agents.research_agent import run_research_agent
from backend.agents.reviewer_agent import run_reviewer_agent
from backend.agents.writer_agent import run_writer_agent
from backend.memory.context import (
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    retrieve_memory_context,
    save_workflow_memory,
)
from backend.models.agent_models import MultiAgentWorkflowState
from backend.services.approval_service import (
    sanitize_payload,
    sanitize_text,
)
from backend.services.llm_service import (
    get_remaining_workflow_budget,
    get_supervisor_workflow_timeout,
    reset_workflow_context,
    start_workflow_context,
)

FULL_PIPELINE = ["research", "analysis", "writer", "reviewer"]
DEFAULT_MAX_REVISIONS = 1
DEFAULT_MAX_ITERATIONS = 10
DEFAULT_GRAPH_RECURSION_LIMIT = 20
DEFAULT_APPROVAL_ACTION_TYPE = "finalize_output"
DEFAULT_APPROVAL_STEP = "final_output_review"

logger = logging.getLogger(__name__)


def select_specialist_plan(query: str) -> list[str]:
    """Select which specialist agents are needed for a user request.

    Full research-and-report requests run the complete pipeline:
    `["research", "analysis", "writer", "reviewer"]`.
    Simpler requests can skip unnecessary specialists.
    """
    lowered = (query or "").strip().lower()
    if not lowered:
        return list(FULL_PIPELINE)

    write_only_triggers = ("write ", "draft ", "rewrite ", "format ")
    research_triggers = (
        "research",
        "report",
        "analyze",
        "analyse",
        "impact",
        "latest",
        "trend",
        "compare",
        "study",
        "investigate",
    )
    quick_lookup_prefixes = ("what is ", "who is ", "define ", "when did ")

    if any(lowered.startswith(prefix) for prefix in quick_lookup_prefixes) and not any(
        word in lowered for word in ("report", "analyze", "analyse", "write", "draft")
    ):
        return ["research"]

    if any(lowered.startswith(prefix) for prefix in write_only_triggers) and not any(
        word in lowered for word in research_triggers
    ):
        return ["writer", "reviewer"]

    return list(FULL_PIPELINE)


def build_supervisor_graph(
    model: Any | None = None,
    tools: list[Any] | None = None,
    research_model: Any | None = None,
    analysis_model: Any | None = None,
    writer_model: Any | None = None,
    reviewer_model: Any | None = None,
    progress: dict[str, Any] | None = None,
    checkpointer: Any | None = None,
    approval_service: Any | None = None,
):
    """Build and compile the Supervisor multi-agent LangGraph workflow."""
    r_model = research_model if research_model is not None else model
    a_model = analysis_model if analysis_model is not None else model
    w_model = writer_model if writer_model is not None else model
    rev_model = reviewer_model if reviewer_model is not None else model
    wf_progress: dict[str, Any] = (
        progress
        if progress is not None
        else {"last_completed_step": None, "workflow_started": time.perf_counter()}
    )

    def supervisor_node(state: MultiAgentWorkflowState) -> dict[str, Any]:
        query = (state.get("user_query") or "").strip()
        if not query:
            return {
                "next_agent": END,
                "status": "failed",
                "error": "Workflow query cannot be empty.",
            }

        iterations = state.get("iterations", 0) + 1
        max_iterations = state.get("max_iterations", DEFAULT_MAX_ITERATIONS)
        if iterations > max_iterations:
            return {
                "iterations": iterations,
                "next_agent": END,
                "status": "failed",
                "error": "Workflow exceeded maximum iteration limit.",
            }

        if state.get("status") == "failed":
            return {"iterations": iterations, "next_agent": END}

        remaining_budget = get_remaining_workflow_budget()
        if remaining_budget is not None and remaining_budget <= 0:
            elapsed_s = round(
                time.perf_counter() - float(wf_progress.get("workflow_started", time.perf_counter())),
                2,
            )
            last_step = wf_progress.get("last_completed_step")
            logger.warning(
                "workflow_deadline_reached stage=supervisor_node last_completed_step=%s elapsed_s=%.2f remaining_s=0.00",
                last_step or "none",
                elapsed_s,
            )
            partial_output = (
                (state.get("writer_result") or {}).get("draft")
                or state.get("research_result", "")
            )
            return {
                "iterations": iterations,
                "next_agent": END,
                "final_output": partial_output,
                "status": "failed",
                "error": (
                    "Supervisor workflow deadline exceeded before starting the next step "
                    f"(last_completed_step={last_step or 'none'}, elapsed_s={elapsed_s:.2f}s). "
                    "Partial results have been preserved."
                ),
            }

        plan = list(state.get("plan") or select_specialist_plan(query))
        idx = state.get("current_step_index", 0)

        # Handle Reviewer rejection with at most `max_revisions` writer retries.
        review = state.get("review_result") or {}
        if (
            idx >= len(plan)
            and "reviewer" in plan
            and review.get("status") == "completed"
            and not review.get("approved", True)
        ):
            revision_count = state.get("revision_count", 0)
            max_revisions = state.get("max_revisions", DEFAULT_MAX_REVISIONS)
            if revision_count < max_revisions and "writer" in plan:
                writer_idx = plan.index("writer")
                return {
                    "plan": plan,
                    "iterations": iterations,
                    "revision_count": revision_count + 1,
                    "current_step_index": writer_idx,
                    "next_agent": "writer",
                    "status": "in_progress",
                }
            final_text = (
                review.get("revised_draft")
                or (state.get("writer_result") or {}).get("draft")
                or state.get("research_result", "")
            )
            return {
                "plan": plan,
                "iterations": iterations,
                "next_agent": END,
                "final_output": final_text,
                "status": "completed_with_revision_notes",
            }

        if idx < len(plan):
            return {
                "plan": plan,
                "iterations": iterations,
                "next_agent": plan[idx],
                "status": "in_progress",
            }

        # All scheduled specialists completed.
        final_text = (
            (review.get("revised_draft") if isinstance(review, dict) else None)
            or (state.get("writer_result") or {}).get("draft")
            or state.get("research_result", "")
        )
        if state.get("require_approval"):
            approval_status = state.get("approval_status")
            if approval_status == "approved":
                return {
                    "plan": plan,
                    "iterations": iterations,
                    "next_agent": END,
                    "final_output": final_text,
                    "status": "completed",
                    "error": None,
                }
            if approval_status == "rejected":
                return {
                    "plan": plan,
                    "iterations": iterations,
                    "next_agent": END,
                    "final_output": "",
                    "status": "rejected",
                    "error": state.get("error") or "Human approval was rejected.",
                }
            if approval_status is not None:
                return {
                    "plan": plan,
                    "iterations": iterations,
                    "next_agent": END,
                    "final_output": "",
                    "status": "failed",
                    "error": state.get("error") or "Approval decision validation failed.",
                }
            return {
                "plan": plan,
                "iterations": iterations,
                "next_agent": "approval",
                "status": "awaiting_approval",
            }
        return {
            "plan": plan,
            "iterations": iterations,
            "next_agent": END,
            "final_output": final_text,
            "status": "completed",
            "error": None,
        }

    def research_step(state: MultiAgentWorkflowState) -> dict[str, Any]:
        started = time.perf_counter()
        logger.info("supervisor step=research status=started")
        result = run_research_agent(
            query=state["user_query"],
            model=r_model,
            tools=tools,
            memory_context=state.get("memory_context") or None,
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        if result["status"] != "completed":
            logger.warning(
                "supervisor step=research status=%s duration_ms=%.1f remaining_s=%s",
                result.get("status", "failed"),
                duration_ms,
                _format_remaining(),
            )
            return {
                "status": "failed",
                "error": result.get("error") or "Research Agent failed.",
                "sources": result.get("sources", []),
                "current_step_index": state.get("current_step_index", 0) + 1,
            }
        wf_progress["last_completed_step"] = "research"
        logger.info(
            "supervisor step=research status=completed duration_ms=%.1f sources=%d remaining_s=%s",
            duration_ms,
            len(result.get("sources", [])),
            _format_remaining(),
        )
        return {
            "research_result": result.get("research_result", ""),
            "sources": result.get("sources", []),
            "current_step_index": state.get("current_step_index", 0) + 1,
        }

    def analysis_step(state: MultiAgentWorkflowState) -> dict[str, Any]:
        started = time.perf_counter()
        logger.info("supervisor step=analysis status=started")
        result = run_analysis_agent(
            user_task=state["user_query"],
            research_findings=state.get("research_result", ""),
            model=a_model,
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        if result["status"] != "completed":
            logger.warning(
                "supervisor step=analysis status=%s duration_ms=%.1f remaining_s=%s",
                result.get("status", "failed"),
                duration_ms,
                _format_remaining(),
            )
            return {
                "analysis_result": result,
                "status": "failed",
                "error": result.get("error") or "Analysis Agent failed.",
                "current_step_index": state.get("current_step_index", 0) + 1,
            }
        wf_progress["last_completed_step"] = "analysis"
        logger.info(
            "supervisor step=analysis status=completed duration_ms=%.1f remaining_s=%s",
            duration_ms,
            _format_remaining(),
        )
        return {
            "analysis_result": result,
            "current_step_index": state.get("current_step_index", 0) + 1,
        }

    def writer_step(state: MultiAgentWorkflowState) -> dict[str, Any]:
        started = time.perf_counter()
        logger.info("supervisor step=writer status=started")
        review = state.get("review_result") or {}
        feedback = review.get("feedback") if not review.get("approved", True) else None
        mem_ctx = (state.get("memory_context") or "").strip() or None
        result = run_writer_agent(
            user_task=state["user_query"],
            research_findings=state.get("research_result", ""),
            analysis_results=state.get("analysis_result") or None,
            sources=state.get("sources") or None,
            review_feedback=feedback,
            model=w_model,
            memory_context=mem_ctx,
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        if result["status"] != "completed":
            logger.warning(
                "supervisor step=writer status=%s duration_ms=%.1f remaining_s=%s",
                result.get("status", "failed"),
                duration_ms,
                _format_remaining(),
            )
            return {
                "writer_result": result,
                "status": "failed",
                "error": result.get("error") or "Writer Agent failed.",
                "current_step_index": state.get("current_step_index", 0) + 1,
            }
        wf_progress["last_completed_step"] = "writer"
        logger.info(
            "supervisor step=writer status=completed duration_ms=%.1f remaining_s=%s",
            duration_ms,
            _format_remaining(),
        )
        return {
            "writer_result": result,
            "current_step_index": state.get("current_step_index", 0) + 1,
        }

    def reviewer_step(state: MultiAgentWorkflowState) -> dict[str, Any]:
        started = time.perf_counter()
        logger.info("supervisor step=reviewer status=started")
        draft = (state.get("writer_result") or {}).get("draft", "")
        result = run_reviewer_agent(
            user_task=state["user_query"],
            draft=draft,
            research_findings=state.get("research_result", ""),
            sources=state.get("sources") or None,
            model=rev_model,
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        if result["status"] != "completed":
            logger.warning(
                "supervisor step=reviewer status=%s duration_ms=%.1f remaining_s=%s",
                result.get("status", "failed"),
                duration_ms,
                _format_remaining(),
            )
            return {
                "review_result": result,
                "status": "failed",
                "error": result.get("error") or "Reviewer Agent failed.",
                "current_step_index": state.get("current_step_index", 0) + 1,
            }
        wf_progress["last_completed_step"] = "reviewer"
        logger.info(
            "supervisor step=reviewer status=completed approved=%s duration_ms=%.1f remaining_s=%s",
            bool(result.get("approved", False)),
            duration_ms,
            _format_remaining(),
        )
        return {
            "review_result": result,
            "current_step_index": state.get("current_step_index", 0) + 1,
        }

    def approval_node(state: MultiAgentWorkflowState) -> dict[str, Any]:
        """Pause for human approval using native LangGraph interrupt() and validate on resume."""
        if approval_service is None:
            return {
                "approval_status": "invalid",
                "status": "failed",
                "error": "Approval service is required when require_approval=True.",
            }

        task_id = (state.get("task_id") or "").strip()
        if not task_id:
            return {
                "approval_status": "invalid",
                "status": "failed",
                "error": "A task_id is required for human approval tracking.",
            }

        review = state.get("review_result") or {}
        proposed_output = (
            (review.get("revised_draft") if isinstance(review, dict) else None)
            or (state.get("writer_result") or {}).get("draft")
            or state.get("research_result", "")
        )
        summary = (
            sanitize_text(
                f"Approve final output for task {task_id}"
            )
            or "Approve final output"
        )[:255]
        safe_payload = sanitize_payload(
            {
                "approval_step": DEFAULT_APPROVAL_STEP,
                "proposed_output": proposed_output,
                "sources": list(state.get("sources") or []),
            }
        )

        # Idempotent creation: safe when LangGraph replays this node on resume.
        record = approval_service.create_approval_request(
            task_id=task_id,
            conversation_id=state.get("conversation_id"),
            action_type=DEFAULT_APPROVAL_ACTION_TYPE,
            action_summary=summary,
            action_payload=safe_payload,
            requested_by_agent="supervisor",
            approval_step=DEFAULT_APPROVAL_STEP,
        )
        approval_id = str(record.id)
        logger.info(
            "supervisor step=approval status=awaiting_approval approval_id=%s",
            approval_id,
        )

        resume_payload = interrupt(
            {
                "approval_id": approval_id,
                "task_id": task_id,
                "approval_step": DEFAULT_APPROVAL_STEP,
                "action_type": DEFAULT_APPROVAL_ACTION_TYPE,
                "action_summary": summary,
                "action_payload": safe_payload,
            }
        )

        # Never trust raw resume payloads or `decided_by` as authorization.
        # Validate against the persisted approval record.
        if not isinstance(resume_payload, dict):
            return {
                "approval_id": approval_id,
                "approval_status": "invalid",
                "status": "failed",
                "error": "Invalid resume payload format; expected an object.",
            }

        resumed_id = str(resume_payload.get("approval_id") or "").strip()
        resumed_decision = str(resume_payload.get("decision") or "").strip().lower()
        if resumed_id != approval_id:
            return {
                "approval_id": approval_id,
                "approval_status": "invalid",
                "status": "failed",
                "error": "Resumed approval_id does not match the pending approval request.",
            }
        if resumed_decision not in {"approved", "rejected"}:
            return {
                "approval_id": approval_id,
                "approval_status": "invalid",
                "status": "failed",
                "error": "Invalid approval decision; must be 'approved' or 'rejected'.",
            }

        persisted = approval_service.get_approval_request(approval_id)
        if persisted is None or str(persisted.task_id) != task_id:
            return {
                "approval_id": approval_id,
                "approval_status": "invalid",
                "status": "failed",
                "error": "Persisted approval record does not match this workflow task.",
            }
        if persisted.status != resumed_decision:
            return {
                "approval_id": approval_id,
                "approval_status": "invalid",
                "status": "failed",
                "error": (
                    f"Resumed decision '{resumed_decision}' does not match persisted "
                    f"approval status '{persisted.status}'."
                ),
            }

        wf_progress["last_completed_step"] = "approval"
        if persisted.status == "approved":
            logger.info(
                "supervisor step=approval status=approved approval_id=%s",
                approval_id,
            )
            return {
                "approval_id": approval_id,
                "approval_status": "approved",
                "final_output": proposed_output,
                "status": "in_progress",
                "error": None,
            }

        logger.info(
            "supervisor step=approval status=rejected approval_id=%s",
            approval_id,
        )
        return {
            "approval_id": approval_id,
            "approval_status": "rejected",
            "final_output": "",
            "status": "rejected",
            "error": "Human approval was rejected.",
        }

    def route_from_supervisor(state: MultiAgentWorkflowState) -> str:
        return state.get("next_agent", END)

    graph = StateGraph(MultiAgentWorkflowState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("research", research_step)
    graph.add_node("analysis", analysis_step)
    graph.add_node("writer", writer_step)
    graph.add_node("reviewer", reviewer_step)
    graph.add_node("approval", approval_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "research": "research",
            "analysis": "analysis",
            "writer": "writer",
            "reviewer": "reviewer",
            "approval": "approval",
            END: END,
        },
    )
    for specialist in FULL_PIPELINE:
        graph.add_edge(specialist, "supervisor")
    graph.add_edge("approval", "supervisor")

    return graph.compile(checkpointer=checkpointer)


def _format_remaining() -> str:
    remaining = get_remaining_workflow_budget()
    return f"{remaining:.2f}" if remaining is not None else "none"


def _finalize_memory_and_metadata(
    final_state: dict[str, Any],
    *,
    memory_service: Any | None,
    progress: dict[str, Any],
    workflow_started: float,
) -> dict[str, Any]:
    """Save semantic memory only for completed, approved outputs and attach timing."""
    if "__interrupt__" in final_state:
        final_state["status"] = "awaiting_approval"
        final_state["approval_status"] = "pending"
        final_state["memory_saved"] = False
        interrupts = final_state.get("__interrupt__") or []
        if interrupts and hasattr(interrupts[0], "value") and isinstance(interrupts[0].value, dict):
            final_state["approval_id"] = interrupts[0].value.get("approval_id")
        elapsed_s = round(time.perf_counter() - workflow_started, 2)
        final_state["last_completed_step"] = progress.get("last_completed_step")
        final_state["elapsed_s"] = elapsed_s
        logger.info(
            "supervisor workflow status=awaiting_approval last_completed_step=%s duration_ms=%.1f",
            progress.get("last_completed_step") or "none",
            round(elapsed_s * 1000, 1),
        )
        return final_state

    review = final_state.get("review_result") or {}
    require_approval = bool(final_state.get("require_approval", False))
    human_approved = (
        final_state.get("approval_status") == "approved"
        if require_approval
        else True
    )
    is_reviewer_approved = (
        final_state.get("status") == "completed"
        and human_approved
        and isinstance(review, dict)
        and review.get("status") == "completed"
        and review.get("approved") is True
    )
    mem_save_started = time.perf_counter()
    logger.info("supervisor step=memory_save status=started")
    memory_saved, save_warning = save_workflow_memory(
        service=memory_service,
        content=final_state.get("final_output", ""),
        conversation_id=final_state.get("conversation_id"),
        source_type="supervisor_approved",
        status=final_state.get("status", "failed"),
        approved=is_reviewer_approved,
        owner_id=final_state.get("owner_id"),
    )
    logger.info(
        "supervisor step=memory_save status=completed saved=%s warning=%s duration_ms=%.1f remaining_s=%s",
        memory_saved,
        bool(save_warning),
        round((time.perf_counter() - mem_save_started) * 1000, 1),
        _format_remaining(),
    )
    elapsed_s = round(time.perf_counter() - workflow_started, 2)
    final_state["last_completed_step"] = progress.get("last_completed_step")
    final_state["elapsed_s"] = elapsed_s
    logger.info(
        "supervisor workflow status=%s last_completed_step=%s duration_ms=%.1f remaining_s=%s",
        final_state.get("status", "unknown"),
        progress.get("last_completed_step") or "none",
        round(elapsed_s * 1000, 1),
        _format_remaining(),
    )
    final_state["memory_saved"] = memory_saved
    if save_warning:
        final_state["memory_warning"] = (
            f"{final_state['memory_warning']} {save_warning}".strip()
            if final_state.get("memory_warning")
            else save_warning
        )
    return final_state


def run_supervisor_workflow(
    query: str,
    model: Any | None = None,
    tools: list[Any] | None = None,
    research_model: Any | None = None,
    analysis_model: Any | None = None,
    writer_model: Any | None = None,
    reviewer_model: Any | None = None,
    max_revisions: int = DEFAULT_MAX_REVISIONS,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    recursion_limit: int = DEFAULT_GRAPH_RECURSION_LIMIT,
    memory_service: Any | None = None,
    conversation_id: str | None = None,
    memory_top_k: int = DEFAULT_TOP_K,
    memory_min_score: float = DEFAULT_MIN_SIMILARITY,
    workflow_timeout: float | None = None,
    *,
    task_id: str | None = None,
    owner_id: str | None = None,
    require_approval: bool = False,
    checkpointer: Any | None = None,
    approval_service: Any | None = None,
) -> MultiAgentWorkflowState:
    """Execute the Supervisor multi-agent LangGraph workflow for a user request."""
    effective_timeout = (
        float(workflow_timeout)
        if workflow_timeout is not None
        else get_supervisor_workflow_timeout(load_dotenv_file=False)
    )
    resolved_task_id = (task_id or "").strip() or (
        str(uuid.uuid4()) if require_approval else None
    )
    workflow_started = time.perf_counter()
    progress: dict[str, Any] = {
        "last_completed_step": None,
        "workflow_started": workflow_started,
    }
    _wf_ctx, wf_token = start_workflow_context(deadline_seconds=effective_timeout)
    logger.info(
        "supervisor workflow status=started timeout_s=%.1f",
        effective_timeout,
    )
    try:
        mem_retrieve_started = time.perf_counter()
        logger.info("supervisor step=memory_retrieve status=started")
        retrieved_memories, memory_context, memory_warning = retrieve_memory_context(
            service=memory_service,
            query=query,
            conversation_id=conversation_id,
            top_k=memory_top_k,
            min_score=memory_min_score,
            owner_id=owner_id,
        )
        if not memory_warning and memory_service is not None and (conversation_id or "").strip():
            progress["last_completed_step"] = "memory_retrieve"
        top_score = max(
            (
                float(m["score"])
                for m in retrieved_memories
                if isinstance(m, dict) and m.get("score") is not None
            ),
            default=None,
        )
        logger.info(
            "supervisor step=memory_retrieve status=completed count=%d top_score=%s warning=%s duration_ms=%.1f remaining_s=%s",
            len(retrieved_memories),
            f"{top_score:.4f}" if top_score is not None else "none",
            bool(memory_warning),
            round((time.perf_counter() - mem_retrieve_started) * 1000, 1),
            _format_remaining(),
        )

        initial_state: MultiAgentWorkflowState = {
            "user_query": query,
            "conversation_id": (conversation_id or "").strip() or None,
            "owner_id": (owner_id or "").strip() or None,
            "memory_context": memory_context,
            "retrieved_memories": retrieved_memories,
            "memory_saved": False,
            "memory_warning": memory_warning,
            "plan": select_specialist_plan(query),
            "current_step_index": 0,
            "next_agent": "",
            "research_result": "",
            "sources": [],
            "analysis_result": {},
            "writer_result": {},
            "review_result": {},
            "final_output": "",
            "revision_count": 0,
            "max_revisions": max_revisions,
            "iterations": 0,
            "max_iterations": max_iterations,
            "status": "pending",
            "error": None,
            "task_id": resolved_task_id,
            "require_approval": bool(require_approval),
            "approval_id": None,
            "approval_status": None,
        }
        compiled_graph = build_supervisor_graph(
            model=model,
            tools=tools,
            research_model=research_model,
            analysis_model=analysis_model,
            writer_model=writer_model,
            reviewer_model=reviewer_model,
            progress=progress,
            checkpointer=checkpointer,
            approval_service=approval_service,
        )
        invoke_config: dict[str, Any] = {"recursion_limit": recursion_limit}
        if resolved_task_id:
            invoke_config["configurable"] = {"thread_id": resolved_task_id}

        try:
            final_state = compiled_graph.invoke(initial_state, config=invoke_config)
        except GraphRecursionError:
            logger.warning(
                "supervisor status=failed reason=recursion_limit duration_ms=%.1f remaining_s=%s",
                round((time.perf_counter() - workflow_started) * 1000, 1),
                _format_remaining(),
            )
            return {
                **initial_state,
                "status": "failed",
                "error": "Workflow exceeded maximum recursion limit.",
            }

        return _finalize_memory_and_metadata(
            final_state,
            memory_service=memory_service,
            progress=progress,
            workflow_started=workflow_started,
        )
    finally:
        reset_workflow_context(wf_token)


def resume_supervisor_workflow(
    *,
    task_id: str,
    resume_payload: dict[str, Any],
    checkpointer: Any,
    approval_service: Any,
    model: Any | None = None,
    tools: list[Any] | None = None,
    research_model: Any | None = None,
    analysis_model: Any | None = None,
    writer_model: Any | None = None,
    reviewer_model: Any | None = None,
    recursion_limit: int = DEFAULT_GRAPH_RECURSION_LIMIT,
    memory_service: Any | None = None,
    workflow_timeout: float | None = None,
) -> dict[str, Any]:
    """Resume a paused Supervisor workflow using the same `thread_id=task_id`."""
    cleaned_task_id = (task_id or "").strip()
    if not cleaned_task_id:
        return {
            "status": "failed",
            "error": "task_id is required to resume a paused workflow.",
            "memory_saved": False,
        }

    effective_timeout = (
        float(workflow_timeout)
        if workflow_timeout is not None
        else get_supervisor_workflow_timeout(load_dotenv_file=False)
    )
    workflow_started = time.perf_counter()
    progress: dict[str, Any] = {
        "last_completed_step": None,
        "workflow_started": workflow_started,
    }
    _wf_ctx, wf_token = start_workflow_context(deadline_seconds=effective_timeout)
    try:
        compiled_graph = build_supervisor_graph(
            model=model,
            tools=tools,
            research_model=research_model,
            analysis_model=analysis_model,
            writer_model=writer_model,
            reviewer_model=reviewer_model,
            progress=progress,
            checkpointer=checkpointer,
            approval_service=approval_service,
        )
        config: dict[str, Any] = {
            "recursion_limit": recursion_limit,
            "configurable": {"thread_id": cleaned_task_id},
        }
        snapshot = compiled_graph.get_state(config)
        if snapshot is None or not snapshot.values:
            return {
                "task_id": cleaned_task_id,
                "status": "failed",
                "error": f"No checkpoint found for task_id '{cleaned_task_id}'.",
                "memory_saved": False,
            }

        try:
            final_state = compiled_graph.invoke(
                Command(resume=resume_payload),
                config=config,
            )
        except GraphRecursionError:
            return {
                "task_id": cleaned_task_id,
                "status": "failed",
                "error": "Workflow exceeded maximum recursion limit.",
                "memory_saved": False,
            }

        return _finalize_memory_and_metadata(
            final_state,
            memory_service=memory_service,
            progress=progress,
            workflow_started=workflow_started,
        )
    finally:
        reset_workflow_context(wf_token)
