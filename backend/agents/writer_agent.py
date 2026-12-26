"""Writer Agent for producing structured final drafts from research and analysis."""

import json
from typing import Any

from backend.models.agent_models import WriterResult
from backend.services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
    generate_response,
)

WRITER_SYSTEM_PROMPT = (
    "You are the AgentOS Writer Agent. Write a clear, well-structured final report "
    "focused strictly on the current User Task.\n"
    "Rules:\n"
    "1. The current User Task is ALWAYS the primary instruction. Any Background "
    "Context is optional—use it ONLY if directly relevant to the current User Task, "
    "and never let unrelated memories or prior topics override or redirect the report.\n"
    "2. Use clear headings and concise bullet points where helpful.\n"
    "3. Preserve supplied source URLs accurately in a Sources section when provided.\n"
    "4. Never invent URLs, citations, statistics, or unsupported facts.\n"
    "5. If reviewer feedback is provided, address every issue raised."
)


def _format_sources(sources: list[dict[str, str]] | None) -> str:
    if not sources:
        return "None provided."
    lines = []
    for item in sources:
        title = str(item.get("title") or "Source").strip()
        url = str(item.get("url") or "").strip()
        lines.append(f"- {title}: {url}" if url else f"- {title}")
    return "\n".join(lines)


def run_writer_agent(
    user_task: str,
    research_findings: str = "",
    analysis_results: dict[str, Any] | None = None,
    sources: list[dict[str, str]] | None = None,
    review_feedback: str | None = None,
    model: Any | None = None,
    memory_context: str | None = None,
) -> dict[str, Any]:
    """Generate a structured draft from task, research, and analysis inputs."""
    cleaned_task = (user_task or "").strip()
    if not cleaned_task:
        return WriterResult(
            status="failed",
            error="Writer task cannot be empty.",
        ).model_dump()

    analysis_text = (
        json.dumps(analysis_results, indent=2)
        if analysis_results
        else "No formal analysis provided."
    )
    prompt_parts = [
        f"User Task:\n{cleaned_task}",
        f"Research Findings:\n{research_findings.strip() or 'None provided.'}",
        f"Analysis Results:\n{analysis_text}",
        f"Available Sources:\n{_format_sources(sources)}",
    ]
    if memory_context and memory_context.strip():
        prompt_parts.append(
            "Background Context (use only if directly relevant to the current user task):\n"
            f"{memory_context.strip()}"
        )
    if review_feedback and review_feedback.strip():
        prompt_parts.append(f"Reviewer Feedback to Address:\n{review_feedback.strip()}")

    try:
        draft = generate_response(
            prompt="\n\n".join(prompt_parts),
            system_prompt=WRITER_SYSTEM_PROMPT,
            chat_model=model,
        )
    except (LLMConfigurationError, LLMServiceError, ValueError) as exc:
        return WriterResult(status="failed", error=str(exc)).model_dump()

    return WriterResult(
        draft=draft.strip(),
        status="completed",
        error=None,
    ).model_dump()
