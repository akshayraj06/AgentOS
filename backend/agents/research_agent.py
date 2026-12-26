"""Research Agent implemented with LangGraph StateGraph and tool calling.

Supports live web search via `search_web` (DuckDuckGo / `ddgs`) as well as
injectable models and tools for deterministic offline testing.
"""

import json
import logging
import os
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from backend.services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
    _extract_text,
    get_provider_display_name,
    invoke_with_resilience,
)
from backend.tools.web_search import search_web, validate_public_http_url

DEFAULT_RECURSION_LIMIT = 10
DEFAULT_MAX_TOOL_CALLS = 3
DEFAULT_TOOLS = [search_web]

logger = logging.getLogger(__name__)

SYNTHESIS_INSTRUCTION = (
    "You have reached the maximum number of tool executions for this request. "
    "Do NOT request any more tools. Provide a clear, accurate, well-structured "
    "research summary using ONLY the information and sources already gathered above. "
    "Only cite valid absolute HTTP or HTTPS URLs returned in the search results; "
    "never invent citations, unsupported claims, or relative redirect paths."
)

DEFAULT_RESEARCH_INSTRUCTIONS = (
    "You are the AgentOS Research Agent. Your job is to provide clear, accurate, "
    "well-structured research summaries.\n"
    "Guidelines:\n"
    "1. The current user query is ALWAYS the primary instruction. Treat any "
    "background context or retrieved memories as optional supplementary context "
    "only—use them strictly when directly relevant to the current query, and "
    "never let old memories or unrelated topics override or redirect the task.\n"
    "2. Determine whether online research is necessary. Use the `search_web` tool "
    "when the query asks about current events, recent developments, live facts, "
    "or time-sensitive information.\n"
    "3. Summarize retrieved information clearly and concisely.\n"
    "4. Clearly distinguish facts retrieved from `search_web` from your general "
    "background knowledge.\n"
    "5. Include valid absolute HTTP/HTTPS source URLs when retrieved from search results.\n"
    "6. Never invent citations or claim a search succeeded if the tool returned "
    "empty results or an error."
)


class ResearchAgentState(TypedDict):
    """Typed state passed through the Research Agent LangGraph workflow.

    Attributes:
        user_query: The research question or topic provided by the user.
        research_instructions: System-level guidance shaping how the agent researches.
        research_result: The generated research summary returned by the model.
        status: Current workflow status ("pending", "completed", or "failed").
        error: Safe error message if execution fails, otherwise None.
        messages: Conversation and tool-call message history managed by LangGraph.
        sources: Structured source items extracted from executed search tool results.
    """

    user_query: str
    research_instructions: str
    research_result: str
    status: str
    error: str | None
    messages: Annotated[list[AnyMessage], add_messages]
    sources: list[dict[str, str]]


def _extract_sources_from_messages(messages: list[AnyMessage]) -> list[dict[str, str]]:
    """Collect deduplicated `{title, url, snippet}` sources from ToolMessages."""
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        payload: Any = message.content
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (ValueError, TypeError):
                continue
        if not isinstance(payload, dict):
            continue
        for item in payload.get("results", []):
            if not isinstance(item, dict):
                continue
            valid_url, reason = validate_public_http_url(item.get("url"))
            if valid_url is None:
                logger.info("research_source_excluded reason=%s", reason)
                continue
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("snippet") or "").strip()
            if valid_url not in seen_urls:
                seen_urls.add(valid_url)
                sources.append({"title": title, "url": valid_url, "snippet": snippet})

    return sources


def _resolve_max_tool_calls(max_tool_calls: int | None) -> int:
    """Resolve the configured maximum number of tool executions per research request."""
    if max_tool_calls is not None:
        return max(0, int(max_tool_calls))
    raw = os.getenv("RESEARCH_MAX_TOOL_CALLS", "").strip()
    if not raw:
        return DEFAULT_MAX_TOOL_CALLS
    try:
        parsed = int(raw)
        return max(0, parsed)
    except ValueError:
        return DEFAULT_MAX_TOOL_CALLS


def _safe_model_label(injected_model: Any | None) -> str:
    """Return a non-sensitive provider/model label for logging without loading .env."""
    if injected_model is not None:
        return f"injected({type(injected_model).__name__})"
    provider = os.getenv("LLM_PROVIDER", "").strip().lower() or "openai"
    if provider == "gemini":
        model_name = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash"
    elif provider == "openrouter":
        model_name = os.getenv("OPENROUTER_MODEL", "").strip() or "unspecified"
    else:
        model_name = os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
    return f"{get_provider_display_name(provider)}/{model_name}"


def build_research_graph(
    model: Any | None = None,
    tools: list[Any] | None = None,
    max_tool_calls: int | None = None,
):
    """Build and compile the tool-capable Research Agent LangGraph workflow.

    Args:
        model: Optional injectable chat model (for mocked testing). When None,
            the workflow uses the configured provider via `llm_service`.
        tools: Optional list of LangChain tools. Defaults to `[search_web]`.
        max_tool_calls: Maximum actual tool executions before forcing a final
            tool-free synthesis pass. Defaults to `DEFAULT_MAX_TOOL_CALLS` (3).
    """
    active_tools = list(tools) if tools is not None else list(DEFAULT_TOOLS)
    tool_limit = _resolve_max_tool_calls(max_tool_calls)

    def agent_node(state: ResearchAgentState) -> dict[str, Any]:
        query = (state.get("user_query") or "").strip()
        if not query:
            return {
                "research_result": "",
                "status": "failed",
                "error": "Research query cannot be empty.",
            }

        instructions = (
            state.get("research_instructions") or DEFAULT_RESEARCH_INSTRUCTIONS
        ).strip()
        history = list(state.get("messages") or [])
        tool_exec_count = sum(1 for msg in history if isinstance(msg, ToolMessage))
        turn = sum(1 for msg in history if isinstance(msg, AIMessage)) + 1
        force_synthesis = tool_exec_count >= tool_limit
        sources = _extract_sources_from_messages(history)
        model_label = _safe_model_label(model)

        if force_synthesis:
            call_messages = history + [HumanMessage(content=SYNTHESIS_INSTRUCTION)]
            call_tools: list[Any] = []
        else:
            call_messages = (
                history
                if history
                else [SystemMessage(content=instructions), HumanMessage(content=query)]
            )
            call_tools = active_tools

        try:
            ai_message = invoke_with_resilience(
                call_messages,
                tools=call_tools or None,
                chat_model=model,
            )
        except (LLMConfigurationError, LLMServiceError) as exc:
            logger.warning(
                "research_agent turn=%d model=%s tool_executions=%d synthesis=%s status=failed error=%s",
                turn,
                model_label,
                tool_exec_count,
                force_synthesis,
                type(exc).__name__,
            )
            error_detail = str(exc)
            if force_synthesis:
                error_detail = (
                    "Final synthesis failed after reaching the maximum tool execution "
                    f"limit ({tool_limit}). {error_detail}"
                )
            return {
                "research_result": "",
                "status": "failed",
                "error": error_detail,
                "sources": sources,
            }

        new_messages: list[AnyMessage] = (
            [ai_message]
            if history
            else [SystemMessage(content=instructions), HumanMessage(content=query), ai_message]
        )

        raw_tool_calls = (
            list(ai_message.tool_calls)
            if isinstance(ai_message, AIMessage) and ai_message.tool_calls
            else []
        )
        tool_names = [
            str(tc.get("name") or "unknown")
            for tc in raw_tool_calls
            if isinstance(tc, dict)
        ]

        if force_synthesis:
            final_text = _extract_text(ai_message.content).strip()
            logger.info(
                "research_agent turn=%d model=%s tool_executions=%d tool_call_count=%d tool_names=%s synthesis=True status=%s",
                turn,
                model_label,
                tool_exec_count,
                len(raw_tool_calls),
                ",".join(tool_names) or "none",
                "completed" if final_text else "failed",
            )
            if not final_text:
                return {
                    "messages": new_messages,
                    "research_result": "",
                    "status": "failed",
                    "error": (
                        "Final synthesis returned no usable summary after reaching "
                        f"the maximum tool execution limit ({tool_limit})."
                    ),
                    "sources": sources,
                }
            return {
                "messages": new_messages,
                "research_result": final_text,
                "status": "completed",
                "error": None,
                "sources": sources,
            }

        has_tool_calls = bool(raw_tool_calls)
        logger.info(
            "research_agent turn=%d model=%s tool_executions=%d tool_call_count=%d tool_names=%s synthesis=False status=%s",
            turn,
            model_label,
            tool_exec_count,
            len(raw_tool_calls),
            ",".join(tool_names) or "none",
            "in_progress" if has_tool_calls else "completed",
        )
        if has_tool_calls:
            return {
                "messages": new_messages,
                "status": "in_progress",
            }

        return {
            "messages": new_messages,
            "research_result": _extract_text(ai_message.content),
            "status": "completed",
            "error": None,
            "sources": sources,
        }

    def route_agent(state: ResearchAgentState) -> str:
        """Route to `tools` only when still under the tool execution limit."""
        if state.get("status") != "in_progress" or not state.get("messages"):
            return END
        tool_exec_count = sum(
            1 for msg in state.get("messages", []) if isinstance(msg, ToolMessage)
        )
        if tool_exec_count >= tool_limit:
            return END
        return tools_condition(state)

    graph = StateGraph(ResearchAgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(active_tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_agent,
        {"tools": "tools", END: END},
    )
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_research_agent(
    query: str,
    instructions: str | None = None,
    model: Any | None = None,
    tools: list[Any] | None = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    memory_context: str | None = None,
    max_tool_calls: int | None = None,
) -> ResearchAgentState:
    """Execute the compiled Research Agent workflow for a user query.

    Args:
        query: User's research question or topic.
        instructions: Optional custom system instructions for the agent node.
        model: Optional injectable chat model for mocked testing.
        tools: Optional injectable tool list (defaults to `[search_web]`).
        recursion_limit: Maximum graph steps to prevent infinite tool-calling loops.
        memory_context: Optional formatted conversation-scoped memory context.
        max_tool_calls: Maximum actual tool executions before forced synthesis.

    Returns:
        Final `ResearchAgentState` containing `research_result`, `status`,
        `error`, `messages`, and `sources`.
    """
    base_instructions = (instructions or DEFAULT_RESEARCH_INSTRUCTIONS).strip()
    if memory_context and memory_context.strip():
        base_instructions = (
            f"{base_instructions}\n\n"
            "Background Context (use only if directly relevant to the current user task):\n"
            f"{memory_context.strip()}"
        )

    initial_state: ResearchAgentState = {
        "user_query": query,
        "research_instructions": base_instructions,
        "research_result": "",
        "status": "pending",
        "error": None,
        "messages": [],
        "sources": [],
    }
    compiled_graph = build_research_graph(
        model=model,
        tools=tools,
        max_tool_calls=max_tool_calls,
    )
    try:
        return compiled_graph.invoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
    except GraphRecursionError:
        return {
            **initial_state,
            "status": "failed",
            "error": "Research Agent exceeded the maximum tool execution limit.",
        }
