# AgentOS Research Agent

## 1. What Is an AI Agent?

An **AI agent** is a program that uses a Large Language Model (LLM) to reason about a goal, follow specific instructions, and produce structured outputs or take actions. Unlike a one-off chat prompt, an agent follows a defined workflow with explicit inputs, state, and error handling.

---

## 2. What Is LangGraph?

**LangGraph** is a Python framework built on top of LangChain for designing stateful, step-by-step AI workflows as graphs. Each step is a **node** (a Python function), and **edges** define how execution moves from one node to the next.

---

## 3. What Does `StateGraph` Do?

`StateGraph` is LangGraph's core builder class. It:
1. Defines a shared **state schema** (`ResearchAgentState`) that every node can read from and update.
2. Registers **nodes** (processing steps) and **edges** (transitions like `START -> research -> END`).
3. **Compiles** the graph into a runnable workflow (`compiled_graph.invoke(initial_state)`).

---

## 4. How the Research Agent Works

In `backend/agents/research_agent.py`, the Research Agent uses a single-node LangGraph workflow:

```text
START ──▶ [ research node ] ──▶ END
```

1. The caller provides a `user_query` (and optional custom `research_instructions`).
2. The `research` node validates that `user_query` is not empty.
3. It calls `backend/services/llm_service.generate_response(...)` with a research-oriented system prompt and the user's query.
4. It stores the response in `research_result` and updates `status` (`"completed"` or `"failed"`).

> **Note:** In this initial version (Phase 3), the Research Agent generates research-style summaries from the LLM's built-in knowledge. It does **not** perform live web searches—search tools will be added in Phase 4.

---

## 5. How State Changes During Execution

`ResearchAgentState` has five fields:

| Field | Initial Value | After Success | After Failure |
| :--- | :--- | :--- | :--- |
| `user_query` | `"..."` | Unchanged | Unchanged |
| `research_instructions` | System prompt | Unchanged | Unchanged |
| `research_result` | `""` | Model's text response | `""` |
| `status` | `"pending"` | `"completed"` | `"failed"` |
| `error` | `None` | `None` | Safe error message |

---

## 6. Testing Without API Credits (Mocked Execution)

`build_research_graph(model=...)` and `run_research_agent(query=..., model=...)` accept an optional `model` parameter. In automated tests (`tests/test_research_agent.py`), a `MagicMock` returning an `AIMessage` is injected so the full LangGraph workflow and FastAPI endpoint are tested without calling OpenAI or spending credits:

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -v
```

---

## 7. Executing with Real OpenAI

1. Copy `.env.example` to `.env` and set a valid `OPENAI_API_KEY` (with active OpenAI API credits).
2. Start the FastAPI server:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   uvicorn backend.main:app --reload
   ```
3. Send a `POST` request to `http://127.0.0.1:8000/api/agents/research` (or use the interactive Swagger UI at `http://127.0.0.1:8000/docs`) with:
   ```json
   {
     "query": "Explain the latest developments in artificial intelligence"
   }
   ```
