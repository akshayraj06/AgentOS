"""Reviewer Agent for evaluating drafts before final delivery."""

import json
from typing import Any

from backend.models.agent_models import ReviewerResult
from backend.services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
    generate_response,
)

REVIEWER_SYSTEM_PROMPT = (
    "You are the AgentOS Reviewer Agent. Evaluate the draft for relevance, clarity, "
    "completeness, internal consistency, and unsupported claims.\n"
    "Important:\n"
    "- Do NOT claim factual verification unless evidence is explicitly present in "
    "the provided research findings or sources.\n"
    "- Respond ONLY with valid JSON matching this schema:\n"
    "{\n"
    '  "approved": true,\n'
    '  "feedback": "short overall assessment",\n'
    '  "issues": ["list any issues, or empty list if approved"],\n'
    '  "revised_draft": null\n'
    "}"
)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def run_reviewer_agent(
    user_task: str,
    draft: str,
    research_findings: str = "",
    sources: list[dict[str, str]] | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    """Review a generated draft and return structured approval and feedback."""
    cleaned_task = (user_task or "").strip()
    cleaned_draft = (draft or "").strip()

    if not cleaned_task:
        return ReviewerResult(
            approved=False,
            status="failed",
            error="Reviewer task cannot be empty.",
        ).model_dump()

    if not cleaned_draft:
        return ReviewerResult(
            approved=False,
            feedback="No draft content was provided for review.",
            issues=["Draft is empty."],
            status="failed",
            error="Draft cannot be empty.",
        ).model_dump()

    source_urls = [
        str(item.get("url") or "").strip()
        for item in (sources or [])
        if isinstance(item, dict) and item.get("url")
    ]
    prompt = (
        f"User Task:\n{cleaned_task}\n\n"
        f"Draft to Review:\n{cleaned_draft}\n\n"
        f"Supporting Research:\n{research_findings.strip() or 'None provided.'}\n\n"
        f"Available Source URLs:\n{', '.join(source_urls) if source_urls else 'None'}"
    )

    try:
        raw_output = generate_response(
            prompt=prompt,
            system_prompt=REVIEWER_SYSTEM_PROMPT,
            chat_model=model,
        )
    except (LLMConfigurationError, LLMServiceError, ValueError) as exc:
        return ReviewerResult(
            approved=False,
            status="failed",
            error=str(exc),
        ).model_dump()

    cleaned_json = _strip_json_fences(raw_output)
    try:
        parsed = json.loads(cleaned_json)
    except (ValueError, TypeError):
        return ReviewerResult(
            approved=True,
            feedback=raw_output.strip(),
            issues=[],
            revised_draft=None,
            status="completed",
            error=None,
        ).model_dump()

    if not isinstance(parsed, dict):
        return ReviewerResult(
            approved=True,
            feedback=raw_output.strip(),
            issues=[],
            revised_draft=None,
            status="completed",
            error=None,
        ).model_dump()

    issues_raw = parsed.get("issues")
    issues = (
        [str(item).strip() for item in issues_raw if str(item).strip()]
        if isinstance(issues_raw, list)
        else []
    )
    revised = parsed.get("revised_draft")
    revised_draft = str(revised).strip() if isinstance(revised, str) and revised.strip() else None

    return ReviewerResult(
        approved=bool(parsed.get("approved", False)),
        feedback=str(parsed.get("feedback") or "").strip(),
        issues=issues,
        revised_draft=revised_draft,
        status="completed",
        error=None,
    ).model_dump()
