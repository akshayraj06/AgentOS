# Multi-Agent Orchestration in AgentOS

## 1. What Is a Supervisor Agent?

A **Supervisor Agent** acts like a project manager for AI workflows. Instead of one giant prompt trying to research, analyze, write, and review all at once, the Supervisor reads the user's request, decides which specialist agents are needed, delegates each step in order, checks for errors, and decides when the workflow is finished.

---

## 2. Why Separate Specialist Agents?

Separating responsibilities makes the system easier to understand, test, and improve:
* **Research Agent** (`backend/agents/research_agent.py`): Gathers facts and web sources (`search_web`).
* **Analysis Agent** (`backend/agents/analysis_agent.py`): Extracts key findings, patterns, limitations, and conclusions.
* **Writer Agent** (`backend/agents/writer_agent.py`): Turns research and analysis into a clear, structured report with source URLs.
* **Reviewer Agent** (`backend/agents/reviewer_agent.py`): Checks relevance, clarity, completeness, and unsupported claims before final delivery.

---

## 3. Architecture Diagram

```text
                ┌──────────────────────────────┐
                ▼                              │
START ──▶ [ supervisor ] ──▶ [ research ] ─────┤
                │        ──▶ [ analysis ] ─────┤
                │        ──▶ [  writer  ] ─────┤
                │        ──▶ [ reviewer ] ─────┘
                │
                ▼ (all steps done / error / limit)
               END
```

---

## 4. How Shared State Works

All agents read from and write to a single shared dictionary (`MultiAgentWorkflowState` in `backend/models/agent_models.py`):
* `user_query`: Original request.
* `plan`: Ordered list of specialists chosen by the Supervisor (e.g., `["research", "analysis", "writer", "reviewer"]`).
* `current_step_index` & `next_agent`: Tracks which specialist runs next.
* `research_result` & `sources`: Output and URLs from the Research Agent.
* `analysis_result`: Structured findings from the Analysis Agent.
* `writer_result`: Draft created by the Writer Agent.
* `review_result`: Approval, feedback, and issues from the Reviewer Agent.
* `final_output`, `status`, `error`: Final response and workflow status.
* `revision_count` / `max_revisions` & `iterations` / `max_iterations`: Guardrails that prevent infinite loops.

---

## 5. How LangGraph Routes Between Agents

1. `START` enters `supervisor_node`.
2. `supervisor_node` checks iteration limits and errors, then sets `next_agent` to the next specialist in `plan` (or `END` when finished).
3. `add_conditional_edges("supervisor", route_from_supervisor, ...)` sends execution to the chosen specialist node.
4. Every specialist node has an edge back to `"supervisor"`, so control always returns to the Supervisor with updated state.

---

## 6. How to Add Another Specialist Agent

1. Create `backend/agents/<name>_agent.py` with a `run_<name>_agent(...)` function.
2. Add its output field to `MultiAgentWorkflowState` in `backend/models/agent_models.py`.
3. Register its wrapper node in `build_supervisor_graph()` in `backend/agents/supervisor_agent.py`, add it to `add_conditional_edges(...)`, and add an edge from `<name>` back to `"supervisor"`.

---

## 7. How to Run and Test

* **Run all offline tests (no API key or live web requests needed):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  python -m unittest discover -s tests -v
  ```
* **Start the FastAPI server:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  uvicorn backend.main:app --reload
  ```
* **Call the Supervisor endpoint (`POST /api/agents/supervisor`):**
  ```json
  {
    "query": "Research the impact of AI agents in healthcare and prepare a structured report"
  }
  ```
