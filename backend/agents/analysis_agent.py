"""Analysis Agent for synthesizing and evaluating research findings."""

import json
from typing import Any

from backend.models.agent_models import AnalysisResult
from backend.services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
    generate_response,
)

ANALYSIS_SYSTEM_PROMPT = (
    "You are the AgentOS Analysis Agent. Analyze the user's task and the provided "
    "research findings logically.\n"
    "Respond ONLY with valid JSON matching this schema:\n"
    "{\n"
    '  "summary": "concise analytical overview",\n'
    '  "key_findings": ["..."],\n'
    '  "patterns": ["..."],\n'
    '  "limitations": ["..."],\n'
    '  "conclusions": ["..."]\n'
    "}\n"
    "Do not invent facts or sources beyond what is supported by the input."
)


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around JSON output."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def _ensure_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def run_analysis_agent(
    user_task: str,
    research_findings: str,
    model: Any | None = None,
) -> dict[str, Any]:
    """Analyze research findings for a user task and return structured results."""
    cleaned_task = (user_task or "").strip()
    cleaned_findings = (research_findings or "").strip()

    if not cleaned_task:
        return AnalysisResult(
            status="failed",
            error="Analysis task cannot be empty.",
        ).model_dump()

    if not cleaned_findings:
        return AnalysisResult(
            status="failed",
            error="Research findings are required for analysis.",
        ).model_dump()

    prompt = (
        f"User Task:\n{cleaned_task}\n\n"
        f"Research Findings:\n{cleaned_findings}"
    )

    try:
        raw_output = generate_response(
            prompt=prompt,
            system_prompt=ANALYSIS_SYSTEM_PROMPT,
            chat_model=model,
        )
    except (LLMConfigurationError, LLMServiceError, ValueError) as exc:
        return AnalysisResult(status="failed", error=str(exc)).model_dump()

    cleaned_json = _strip_json_fences(raw_output)
    try:
        parsed = json.loads(cleaned_json)
    except (ValueError, TypeError):
        return AnalysisResult(
            summary=raw_output.strip(),
            status="completed",
            error=None,
        ).model_dump()

    if not isinstance(parsed, dict):
        return AnalysisResult(
            summary=raw_output.strip(),
            status="completed",
            error=None,
        ).model_dump()

    return AnalysisResult(
        summary=str(parsed.get("summary") or "").strip(),
        key_findings=_ensure_string_list(parsed.get("key_findings")),
        patterns=_ensure_string_list(parsed.get("patterns")),
        limitations=_ensure_string_list(parsed.get("limitations")),
        conclusions=_ensure_string_list(parsed.get("conclusions")),
        status="completed",
        error=None,
    ).model_dump()
