# Tool Calling in AgentOS

## 1. What Does Tool Calling Mean?

**Tool calling** allows an AI model to ask your Python backend to run a function (such as a web search, calculator, or database lookup) when the model needs external or up-to-date information. Instead of guessing, the model emits a structured **tool call** (tool name + arguments), your code executes the tool, and the result is sent back to the model so it can write an informed final answer.

---

## 2. What Does LangChain `@tool` Do?

In `backend/tools/web_search.py`, `@tool("search_web")` turns a normal Python function into a LangChain tool object with:
* A **name** (`search_web`)
* A **description** (from the docstring, which tells the LLM when and how to use it)
* A **parameter schema** (inferred from type hints: `query: str`, `max_results: int`)

When we call `model.bind_tools([search_web])`, LangChain sends that schema to the LLM so it knows `search_web` is available.

---

## 3. What Does `ToolNode` Do?

`ToolNode` (from `langgraph.prebuilt`) is a built-in LangGraph node that:
1. Reads the latest `AIMessage` from `state["messages"]`.
2. Finds any `tool_calls` requested by the model.
3. Executes the matching Python tool(s) with the requested arguments.
4. Appends each result back into `state["messages"]` as a `ToolMessage`.

---

## 4. What Does `tools_condition` Do?

`tools_condition` (from `langgraph.prebuilt`) is a conditional routing function used after the `agent` node:
* If the model's `AIMessage` contains `tool_calls`, it routes to the `"tools"` node.
* If there are no `tool_calls`, it routes to `END` so the workflow finishes.

---

## 5. How the Agent Decides to Use a Tool & Receives Results

```text
          ┌───────────────────────────────┐
          ▼                               │
START ──▶ [ agent ] ──(tool_calls?)──▶ [ tools (ToolNode) ]
              │
         (no tool_calls)
              ▼
             END
```

1. **Agent decides:** The `agent` node sends the system instructions and user query to the tool-bound model. If the query needs live/recent information, the model returns an `AIMessage` with `tool_calls=[{"name": "search_web", ...}]`.
2. **Tool executes:** `tools_condition` routes to `ToolNode`, which runs `search_web(...)` and appends a `ToolMessage` with the JSON results (`title`, `url`, `snippet`).
3. **Model continues reasoning:** The edge `tools -> agent` sends the updated `messages` (including the `ToolMessage`) back to the `agent` node. The model reads the search results and writes the final summary with citations.
4. **Loop protection:** `run_research_agent` enforces a `recursion_limit` (default `10`) and catches `GraphRecursionError` so a model cannot loop infinitely.

---

## 6. How to Add More Tools in the Future

1. Create a new module under `backend/tools/` (for example, `backend/tools/calculator.py`) using `@tool`.
2. Import the new tool into `backend/agents/research_agent.py` and add it to `DEFAULT_TOOLS`.
3. Because `bind_tools(active_tools)` and `ToolNode(active_tools)` both read from `DEFAULT_TOOLS`, the agent will automatically discover and execute the new tool.
