"""Reusable multi-provider LLM service supporting OpenAI, Gemini, and OpenRouter."""

from contextvars import ContextVar, Token
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:  # pragma: no cover - optional dependency fallback
    ChatGoogleGenerativeAI = None  # type: ignore[assignment,misc]

try:
    from langchain_openrouter import ChatOpenRouter
except ImportError:  # pragma: no cover - optional dependency fallback
    ChatOpenRouter = None  # type: ignore[assignment,misc]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = PROJECT_ROOT / ".env"

DEFAULT_PROVIDER = "openai"
SUPPORTED_PROVIDERS = ("openai", "gemini", "openrouter")
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_LLM_REQUEST_TIMEOUT = 30.0
DEFAULT_LLM_MAX_RETRIES = 2
DEFAULT_LLM_MAX_TOTAL_RETRY_TIME = 90.0
DEFAULT_LLM_RETRY_BASE_DELAY = 1.0
DEFAULT_SUPERVISOR_WORKFLOW_TIMEOUT = 240.0
MAX_RETRY_DELAY = 16.0

_RETRYABLE_HTTP_STATUSES = {429, 500, 503, 504}
_PERMANENT_HTTP_STATUSES = {400, 401, 403, 404}
_RETRYABLE_API_STATUSES = {
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "INTERNAL",
    "DEADLINE_EXCEEDED",
}
_PERMANENT_API_STATUSES = {
    "INVALID_ARGUMENT",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "NOT_FOUND",
}

_PROVIDER_DISPLAY_NAMES = {
    "openai": "OpenAI",
    "gemini": "Gemini",
    "openrouter": "OpenRouter",
}
_PROVIDER_ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
_PLACEHOLDER_KEYS = {
    "your_openai_api_key_here",
    "your_google_api_key_here",
    "your_gemini_api_key_here",
    "your_openrouter_api_key_here",
    "changeme",
    "none",
    "null",
}
_TRUTHY_VALUES = {"1", "true", "yes", "on"}


class LLMConfigurationError(RuntimeError):
    """Raised when required LLM environment configuration is missing or invalid."""


class LLMServiceError(RuntimeError):
    """Raised when a call to the LLM provider fails."""


class WorkflowDeadlineExceededError(LLMServiceError):
    """Raised when the overall Supervisor workflow time budget is exhausted."""


@dataclass
class WorkflowExecutionContext:
    """Workflow-scoped state isolated per request/task via ContextVar."""

    deadline_monotonic: float | None = None
    sticky_fallback_provider: str | None = None
    sticky_fallback_model: str | None = None
    sticky_reason: str | None = None


_current_workflow_context: ContextVar[WorkflowExecutionContext | None] = ContextVar(
    "agentos_workflow_context",
    default=None,
)

_provider_diagnostics_lock = threading.Lock()
_last_provider_failure_categories: dict[str, str] = {}


def classify_failure_category(exc: Exception) -> str:
    """Map a provider exception to a static, non-sensitive failure category."""
    if is_quota_exhausted_error(exc):
        return "quota_exhausted"
    if _is_timeout_error(exc):
        return "timeout"
    diag = extract_safe_error_diagnostics(exc)
    http_status = diag.get("http_status")
    if http_status == 429:
        return "rate_limited"
    if http_status in {401, 403}:
        return "auth_error"
    if http_status == 404:
        return "model_not_found"
    if http_status == 400:
        return "invalid_request"
    if isinstance(http_status, int) and 500 <= http_status < 600:
        return "server_error"
    name = type(exc).__name__.lower()
    if "authentication" in name or "permissiondenied" in name:
        return "auth_error"
    if "modelnotfound" in name:
        return "model_not_found"
    if "invalidrequest" in name:
        return "invalid_request"
    if "connection" in name:
        return "connection_error"
    if "ratelimit" in name:
        return "rate_limited"
    return "provider_error"


def record_provider_failure(provider: str, exc: Exception) -> str:
    """Record only a static failure category for a provider (never raw messages or secrets)."""
    category = classify_failure_category(exc)
    key = provider.strip().lower()
    with _provider_diagnostics_lock:
        _last_provider_failure_categories[key] = category
    return category


def reset_provider_diagnostics() -> None:
    """Clear in-memory provider failure categories (useful in tests)."""
    with _provider_diagnostics_lock:
        _last_provider_failure_categories.clear()


def get_provider_diagnostics() -> dict[str, Any]:
    """Return read-only provider configuration and last observed failure categories.

    Never makes live API calls and never exposes API keys or raw exception details.
    Actual `availability` is reported as `"unknown"` because configuration alone
    does not prove live provider reachability or remaining quota.
    """
    try:
        primary_provider = get_configured_provider()
    except LLMConfigurationError:
        primary_provider = "invalid"

    gemini_key_configured = is_api_key_configured(provider="gemini")
    gemini_model = get_configured_model(provider="gemini") or None

    openrouter_key_configured = is_api_key_configured(provider="openrouter")
    openrouter_model = get_configured_model(provider="openrouter") or None
    openrouter_enabled = is_openrouter_fallback_enabled()
    openrouter_configured = openrouter_key_configured and bool(openrouter_model)

    with _provider_diagnostics_lock:
        gemini_last_failure = _last_provider_failure_categories.get("gemini")
        openrouter_last_failure = _last_provider_failure_categories.get("openrouter")

    return {
        "primary_provider": primary_provider,
        "gemini": {
            "status": "configured" if gemini_key_configured else "not_configured",
            "api_key_configured": gemini_key_configured,
            "model": gemini_model,
            "availability": "unknown",
            "last_failure_category": gemini_last_failure,
        },
        "openrouter": {
            "status": "configured" if openrouter_configured else "not_configured",
            "fallback_enabled": openrouter_enabled,
            "api_key_configured": openrouter_key_configured,
            "model": openrouter_model,
            "availability": "unknown",
            "last_failure_category": openrouter_last_failure,
        },
    }


def start_workflow_context(
    deadline_seconds: float | None = None,
) -> tuple[WorkflowExecutionContext, Token[WorkflowExecutionContext | None]]:
    """Enter an isolated workflow context with optional wall-clock deadline."""
    deadline = (
        time.monotonic() + float(deadline_seconds)
        if deadline_seconds is not None and deadline_seconds > 0
        else None
    )
    ctx = WorkflowExecutionContext(deadline_monotonic=deadline)
    token = _current_workflow_context.set(ctx)
    return ctx, token


def reset_workflow_context(token: Token[WorkflowExecutionContext | None]) -> None:
    """Restore the previous workflow context (call inside a finally block)."""
    _current_workflow_context.reset(token)


def get_workflow_context() -> WorkflowExecutionContext | None:
    """Return the active WorkflowExecutionContext, if running inside a workflow."""
    return _current_workflow_context.get()


def get_remaining_workflow_budget() -> float | None:
    """Return remaining workflow budget in seconds, or None if no deadline is set."""
    ctx = _current_workflow_context.get()
    if ctx is None or ctx.deadline_monotonic is None:
        return None
    return max(0.0, ctx.deadline_monotonic - time.monotonic())


def get_supervisor_workflow_timeout(load_dotenv_file: bool = True) -> float:
    """Return the configured overall Supervisor workflow deadline in seconds (default: 240.0)."""
    if load_dotenv_file:
        _load_env()
    raw = os.getenv("SUPERVISOR_WORKFLOW_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_SUPERVISOR_WORKFLOW_TIMEOUT
    try:
        value = float(raw)
    except ValueError as exc:
        raise LLMConfigurationError(
            "SUPERVISOR_WORKFLOW_TIMEOUT must be a positive number of seconds."
        ) from exc
    if value <= 0:
        raise LLMConfigurationError(
            "SUPERVISOR_WORKFLOW_TIMEOUT must be a positive number of seconds."
        )
    return value


def _load_env() -> None:
    """Load environment variables from the project root .env file without overriding OS env."""
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)


def _normalize_provider(provider: str) -> str:
    """Validate and normalize an explicit provider name."""
    cleaned = provider.strip().lower()
    if cleaned not in SUPPORTED_PROVIDERS:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider.strip()}'. "
            f"Supported providers: {supported}."
        )
    return cleaned


def get_configured_provider() -> str:
    """Return the configured LLM provider name, defaulting to 'openai'."""
    _load_env()
    raw = os.getenv("LLM_PROVIDER", "").strip()
    if not raw:
        return DEFAULT_PROVIDER
    return _normalize_provider(raw)


def get_provider_display_name(provider: str | None = None) -> str:
    """Return a human-readable display name for the active or specified provider.

    Reads the already-loaded environment without triggering `.env` loading so
    formatting an exception from an injected model never mutates `os.environ`.
    """
    try:
        raw = provider if provider is not None else os.getenv("LLM_PROVIDER", "").strip()
        selected = _normalize_provider(raw) if raw else DEFAULT_PROVIDER
        return _PROVIDER_DISPLAY_NAMES.get(selected, "AI provider")
    except LLMConfigurationError:
        return "AI provider"


def _is_timeout_error(exc: Exception) -> bool:
    """Return True if an exception represents a request timeout or deadline."""
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    return "timeout" in name or "deadlineexceeded" in name


_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bAIza[A-Za-z0-9_-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-or-[A-Za-z0-9_-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b"), "[REDACTED]"),
    (
        re.compile(r"\b(bearer)\s+[A-Za-z0-9._-]+", re.IGNORECASE),
        r"\1 [REDACTED]",
    ),
    (
        re.compile(
            r"\b(api[_-]?key|google_api_key|gemini_api_key|openrouter_api_key|"
            r"openai_api_key|authorization|access[_-]?token|token|password|"
            r"passwd|secret|key)\s*([:=])\s*[^\s,&\"']+",
            re.IGNORECASE,
        ),
        r"\1\2[REDACTED]",
    ),
)


def _sanitize_error_text(value: Any, max_length: int = 200) -> str | None:
    """Redact credentials/tokens and truncate error messages safely."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for pattern, replacement in _REDACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    text = " ".join(text.split())
    if len(text) > max_length:
        text = text[: max_length - 3].rstrip() + "..."
    return text or None


def _get_header(headers: Any, *names: str) -> str | None:
    """Case-insensitively fetch a safe diagnostic header value."""
    if not headers or not hasattr(headers, "items"):
        return None
    lower_map = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    for name in names:
        val = lower_map.get(name.lower())
        if val:
            return _sanitize_error_text(val, max_length=80)
    return None


def extract_safe_error_diagnostics(exc: Exception) -> dict[str, Any]:
    """Extract safe, non-sensitive diagnostic fields from provider exceptions."""
    diagnostics: dict[str, Any] = {
        "error_type": type(exc).__name__,
    }

    candidates = [exc]
    if isinstance(exc.__cause__, Exception):
        candidates.append(exc.__cause__)

    for candidate in candidates:
        response = getattr(candidate, "response", None)
        response_json = getattr(candidate, "response_json", None)
        error_payload = (
            response_json.get("error")
            if isinstance(response_json, dict) and isinstance(response_json.get("error"), dict)
            else response_json if isinstance(response_json, dict) else {}
        )

        if "http_status" not in diagnostics:
            raw_code = (
                getattr(candidate, "code", None)
                or getattr(candidate, "status_code", None)
                or error_payload.get("code")
                or getattr(response, "status_code", None)
            )
            if isinstance(raw_code, int):
                diagnostics["http_status"] = raw_code

        if "api_status" not in diagnostics:
            raw_status = getattr(candidate, "status", None) or error_payload.get("status")
            if isinstance(raw_status, str) and raw_status.strip():
                safe_status = _sanitize_error_text(raw_status, max_length=64)
                if safe_status:
                    diagnostics["api_status"] = safe_status

        if "message" not in diagnostics:
            raw_message = error_payload.get("message") or getattr(candidate, "message", None)
            safe_message = _sanitize_error_text(raw_message, max_length=200)
            if safe_message:
                diagnostics["message"] = safe_message

        if "request_id" not in diagnostics:
            headers = getattr(response, "headers", None)
            req_id = _get_header(
                headers,
                "x-request-id",
                "x-goog-request-id",
                "request-id",
            )
            if req_id:
                diagnostics["request_id"] = req_id

        if "retry_after" not in diagnostics:
            headers = getattr(response, "headers", None)
            retry_header = _get_header(headers, "retry-after")
            if retry_header:
                diagnostics["retry_after"] = retry_header
            else:
                details = error_payload.get("details")
                if isinstance(details, list):
                    for item in details:
                        if isinstance(item, dict) and item.get("retryDelay"):
                            safe_delay = _sanitize_error_text(item["retryDelay"], max_length=40)
                            if safe_delay:
                                diagnostics["retry_after"] = safe_delay
                                break

    return diagnostics


def format_provider_error(exc: Exception, provider: str | None = None) -> str:
    """Build a safe, provider-aware error message without exposing secrets."""
    label = get_provider_display_name(provider)
    diagnostics = extract_safe_error_diagnostics(exc)
    detail_parts = []
    for key in ("http_status", "api_status", "retry_after", "request_id"):
        if key in diagnostics:
            detail_parts.append(f"{key}={diagnostics[key]}")

    logger.warning(
        "llm_provider_error provider=%s error_type=%s http_status=%s "
        "api_status=%s retry_after=%s request_id=%s message=%s",
        label,
        diagnostics.get("error_type"),
        diagnostics.get("http_status"),
        diagnostics.get("api_status"),
        diagnostics.get("retry_after"),
        diagnostics.get("request_id"),
        diagnostics.get("message"),
    )

    if _is_timeout_error(exc):
        base = (
            f"Timed out waiting for a response from {label} ({type(exc).__name__}). "
            "Check your network connection or increase LLM_REQUEST_TIMEOUT."
        )
    else:
        base = (
            f"Failed to get a response from {label} ({type(exc).__name__}). "
            "Check your network connection, model name, and API quota."
        )

    extras: list[str] = []
    if detail_parts:
        extras.append(", ".join(detail_parts))
    if diagnostics.get("message"):
        extras.append(diagnostics["message"])

    if extras:
        return f"{base} Diagnostics: {' | '.join(extras)}"
    return base


def get_request_timeout() -> float:
    """Return the configured LLM request timeout in seconds (default: 30.0)."""
    _load_env()
    raw = os.getenv("LLM_REQUEST_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_LLM_REQUEST_TIMEOUT
    try:
        timeout = float(raw)
    except ValueError as exc:
        raise LLMConfigurationError(
            "LLM_REQUEST_TIMEOUT must be a positive number of seconds."
        ) from exc
    if timeout <= 0:
        raise LLMConfigurationError(
            "LLM_REQUEST_TIMEOUT must be a positive number of seconds."
        )
    return timeout


def get_max_retries() -> int:
    """Return the configured bounded retry count for LLM requests (default: 2)."""
    _load_env()
    raw = os.getenv("LLM_MAX_RETRIES", "").strip()
    if not raw:
        return DEFAULT_LLM_MAX_RETRIES
    try:
        retries = int(raw)
    except ValueError as exc:
        raise LLMConfigurationError(
            "LLM_MAX_RETRIES must be a non-negative integer."
        ) from exc
    if retries < 0:
        raise LLMConfigurationError(
            "LLM_MAX_RETRIES must be a non-negative integer."
        )
    return retries


def get_max_total_retry_time() -> float:
    """Return the maximum wall-clock seconds across retries and fallback (default: 90.0)."""
    _load_env()
    raw = os.getenv("LLM_MAX_TOTAL_RETRY_TIME", "").strip()
    if not raw:
        return DEFAULT_LLM_MAX_TOTAL_RETRY_TIME
    try:
        value = float(raw)
    except ValueError as exc:
        raise LLMConfigurationError(
            "LLM_MAX_TOTAL_RETRY_TIME must be a positive number of seconds."
        ) from exc
    if value <= 0:
        raise LLMConfigurationError(
            "LLM_MAX_TOTAL_RETRY_TIME must be a positive number of seconds."
        )
    return value


def get_retry_base_delay() -> float:
    """Return the base delay in seconds for exponential backoff (default: 1.0)."""
    _load_env()
    raw = os.getenv("LLM_RETRY_BASE_DELAY", "").strip()
    if not raw:
        return DEFAULT_LLM_RETRY_BASE_DELAY
    try:
        value = float(raw)
    except ValueError as exc:
        raise LLMConfigurationError(
            "LLM_RETRY_BASE_DELAY must be a non-negative number of seconds."
        ) from exc
    if value < 0:
        raise LLMConfigurationError(
            "LLM_RETRY_BASE_DELAY must be a non-negative number of seconds."
        )
    return value


def get_fallback_model(provider: str | None = None) -> str | None:
    """Return the explicitly configured fallback model if distinct from primary.

    Never invents or automatically selects a fallback model.
    """
    _load_env()
    selected_provider = (
        _normalize_provider(provider)
        if provider is not None
        else get_configured_provider()
    )
    if selected_provider != "gemini":
        return None
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
    if not fallback:
        return None
    primary = get_configured_model(provider="gemini")
    if fallback == primary:
        return None
    return fallback


def list_available_gemini_models() -> list[str]:
    """List Gemini model names accessible to the configured GOOGLE_API_KEY.

    Uses `google.genai.Client.models.list()` without exposing or logging the key.
    Not called automatically during normal request handling.
    """
    api_key = _get_api_key(provider="gemini")
    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover - installed with langchain-google-genai
        raise LLMConfigurationError(
            "google-genai is not installed. Install dependencies from requirements.txt."
        ) from exc

    client = genai.Client(api_key=api_key)
    names: list[str] = []
    for item in client.models.list():
        name = getattr(item, "name", None)
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return sorted(names)


def _parse_retry_after_seconds(value: str | None) -> float | None:
    """Parse a retry-after / retryDelay value (e.g., '12s' or '5') into seconds."""
    if not value:
        return None
    cleaned = value.strip().lower()
    if cleaned.endswith("s"):
        cleaned = cleaned[:-1].strip()
    try:
        seconds = float(cleaned)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def is_retryable_provider_error(exc: Exception) -> bool:
    """Classify provider exceptions into transient (retryable) vs permanent errors."""
    if isinstance(exc, (LLMConfigurationError, ValueError)):
        return False

    diag = extract_safe_error_diagnostics(exc)
    http_status = diag.get("http_status")
    if isinstance(http_status, int):
        if http_status in _PERMANENT_HTTP_STATUSES:
            return False
        if http_status in _RETRYABLE_HTTP_STATUSES:
            return True

    api_status = str(diag.get("api_status") or "").strip().upper()
    if api_status in _PERMANENT_API_STATUSES:
        return False
    if api_status in _RETRYABLE_API_STATUSES:
        return True

    name = type(exc).__name__.lower()
    if any(
        marker in name
        for marker in (
            "authenticationerror",
            "permissiondenied",
            "modelnotfound",
            "invalidrequest",
            "contextoverflow",
        )
    ):
        return False

    if _is_timeout_error(exc) or any(
        marker in name
        for marker in (
            "ratelimit",
            "connectionerror",
            "serviceunavailable",
            "unavailable",
            "internalservererror",
            "servererror",
        )
    ):
        return True

    return False


def _get_api_key(provider: str | None = None) -> str:
    """Return the configured API key for the active provider or raise safely."""
    selected_provider = (
        _normalize_provider(provider)
        if provider is not None
        else get_configured_provider()
    )
    env_key = _PROVIDER_ENV_KEYS[selected_provider]
    api_key = os.getenv(env_key, "").strip()
    if not api_key or api_key.lower() in _PLACEHOLDER_KEYS:
        raise LLMConfigurationError(
            f"{env_key} is not configured. Copy .env.example to .env and set "
            f"a valid {env_key} before calling the AI model."
        )
    return api_key


def is_quota_exhausted_error(exc: Exception) -> bool:
    """Return True if an error clearly indicates exhausted API quota (429/RESOURCE_EXHAUSTED)."""
    diag = extract_safe_error_diagnostics(exc)
    http_status = diag.get("http_status")
    api_status = str(diag.get("api_status") or "").strip().upper()
    message = str(diag.get("message") or "").strip().lower()

    if api_status == "RESOURCE_EXHAUSTED":
        return True
    if http_status == 429 and any(
        phrase in message
        for phrase in (
            "free-models-per-day",
            "per-day",
            "per day",
            "quota",
            "daily limit",
            "insufficient_quota",
            "billing",
        )
    ):
        return True
    return False


def is_openrouter_fallback_enabled() -> bool:
    """Return True only when OpenRouter fallback is explicitly enabled and fully configured."""
    _load_env()
    enabled = os.getenv("OPENROUTER_ENABLED", "").strip().lower() in _TRUTHY_VALUES
    if not enabled:
        return False
    model = os.getenv("OPENROUTER_MODEL", "").strip()
    if not model:
        return False
    return is_api_key_configured(provider="openrouter")


def get_configured_model(provider: str | None = None) -> str:
    """Return the configured model name for the active or specified provider."""
    _load_env()
    selected_provider = (
        _normalize_provider(provider)
        if provider is not None
        else get_configured_provider()
    )
    if selected_provider == "gemini":
        model = os.getenv("GEMINI_MODEL", "").strip()
        return model or DEFAULT_GEMINI_MODEL
    if selected_provider == "openrouter":
        return os.getenv("OPENROUTER_MODEL", "").strip()
    model = os.getenv("OPENAI_MODEL", "").strip()
    return model or DEFAULT_OPENAI_MODEL


def is_api_key_configured(provider: str | None = None) -> bool:
    """Return True if the active provider's API key appears to be set."""
    try:
        _get_api_key(provider=provider)
        return True
    except LLMConfigurationError:
        return False


def is_workflow_deadline_error_message(error_message: str) -> bool:
    """Return True if an error message represents a Supervisor workflow deadline timeout."""
    return "Supervisor workflow deadline exceeded" in error_message


def is_configuration_error_message(error_message: str) -> bool:
    """Return True if an error message represents a missing or invalid LLM config."""
    return any(
        marker in error_message
        for marker in (
            "OPENAI_API_KEY is not configured",
            "GOOGLE_API_KEY is not configured",
            "OPENROUTER_API_KEY is not configured",
            "OPENROUTER_MODEL is not configured",
            "Unsupported LLM_PROVIDER",
            "LLM_REQUEST_TIMEOUT must be",
            "LLM_MAX_RETRIES must be",
            "LLM_MAX_TOTAL_RETRY_TIME must be",
            "LLM_RETRY_BASE_DELAY must be",
            "SUPERVISOR_WORKFLOW_TIMEOUT must be",
            "langchain-google-genai is not installed",
            "langchain-openrouter is not installed",
        )
    )


def _disable_google_sdk_retries(chat_model: Any, api_key: str) -> None:
    """Explicitly configure `HttpRetryOptions(attempts=1)` on the real GenAI client.

    `langchain-google-genai` 4.6.1 ignores `http_options` passed as a constructor
    kwarg (moving it to `model_kwargs`) and leaves `retry_options=None` when
    `max_retries=0`. Rebuilding `chat_model.client` with the existing
    `HttpOptions` plus `retry_options=HttpRetryOptions(attempts=1)` guarantees
    single-attempt behavior at the Google GenAI SDK layer without dropping
    `api_version`, `headers`, or `client_args`.
    """
    existing_client = getattr(chat_model, "client", None)
    api_client = getattr(existing_client, "_api_client", None)
    existing_opts = getattr(api_client, "_http_options", None)
    if existing_opts is None or not hasattr(existing_opts, "model_copy"):
        return
    try:
        from google.genai import Client
        from google.genai.types import HttpRetryOptions
    except ImportError:  # pragma: no cover
        return

    updated_opts = existing_opts.model_copy(
        update={"retry_options": HttpRetryOptions(attempts=1)}
    )
    chat_model.client = Client(api_key=api_key, http_options=updated_opts)


def get_chat_model(
    model: str | None = None,
    temperature: float = 0.0,
    provider: str | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    **kwargs: Any,
) -> Any:
    """Build and return a configured chat model for the active LLM provider."""
    selected_provider = (
        _normalize_provider(provider)
        if provider is not None
        else get_configured_provider()
    )
    api_key = _get_api_key(provider=selected_provider)
    selected_model = (model or get_configured_model(provider=selected_provider)).strip()

    if timeout is None:
        resolved_timeout = get_request_timeout()
    else:
        resolved_timeout = float(timeout)
        if resolved_timeout <= 0:
            raise LLMConfigurationError(
                "LLM_REQUEST_TIMEOUT must be a positive number of seconds."
            )

    if max_retries is None:
        resolved_retries = get_max_retries()
    else:
        resolved_retries = int(max_retries)
        if resolved_retries < 0:
            raise LLMConfigurationError(
                "LLM_MAX_RETRIES must be a non-negative integer."
            )

    if selected_provider == "gemini":
        if ChatGoogleGenerativeAI is None:
            raise LLMConfigurationError(
                "langchain-google-genai is not installed. "
                "Install it with 'pip install -r requirements.txt' to enable Gemini."
            )
        chat_model = ChatGoogleGenerativeAI(
            model=selected_model,
            google_api_key=api_key,
            temperature=temperature,
            timeout=resolved_timeout,
            max_retries=resolved_retries,
            **kwargs,
        )
        if resolved_retries == 0:
            _disable_google_sdk_retries(chat_model, api_key=api_key)
        return chat_model

    if selected_provider == "openrouter":
        if not selected_model:
            raise LLMConfigurationError(
                "OPENROUTER_MODEL is not configured. Set an explicit, verified "
                "model ID in OPENROUTER_MODEL before using OpenRouter."
            )
        if ChatOpenRouter is None:
            raise LLMConfigurationError(
                "langchain-openrouter is not installed. "
                "Install it with 'pip install -r requirements.txt' to enable OpenRouter."
            )
        return ChatOpenRouter(
            model=selected_model,
            api_key=api_key,
            temperature=temperature,
            # langchain-openrouter forwards `timeout` directly as `timeout_ms`.
            timeout=int(resolved_timeout * 1000),
            # AgentOS manages retries in invoke_with_resilience().
            max_retries=0,
            **kwargs,
        )

    return ChatOpenAI(
        model=selected_model,
        api_key=api_key,
        temperature=temperature,
        timeout=resolved_timeout,
        max_retries=resolved_retries,
        **kwargs,
    )


def _extract_text(content: Any) -> str:
    """Normalize LangChain AIMessage content to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "".join(parts)
    return str(content)


def invoke_with_resilience(
    messages: list[BaseMessage],
    model: str | None = None,
    temperature: float = 0.0,
    provider: str | None = None,
    tools: list[Any] | None = None,
    chat_model: Any | None = None,
) -> Any:
    """Invoke a chat model with controlled backoff retries and optional fallback.

    - When `chat_model` is explicitly injected (e.g., unit tests), it is called
      directly without retries or fallback to preserve deterministic behavior.
    - When using a live provider, the underlying SDK client is created with
      `max_retries=0` so LangChain and AgentOS retries never multiply.
    """
    if chat_model is not None:
        active = (
            chat_model.bind_tools(tools)
            if tools and hasattr(chat_model, "bind_tools")
            else chat_model
        )
        try:
            return active.invoke(messages)
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMServiceError(
                format_provider_error(exc, provider=provider)
            ) from exc

    remaining_before = get_remaining_workflow_budget()
    if remaining_before is not None and remaining_before <= 0:
        logger.warning("workflow_deadline_reached stage=llm_invoke remaining_s=0.00")
        raise WorkflowDeadlineExceededError(
            "Supervisor workflow deadline exceeded before starting LLM call."
        )

    selected_provider = (
        _normalize_provider(provider)
        if provider is not None
        else get_configured_provider()
    )
    primary_model = (model or get_configured_model(provider=selected_provider)).strip()
    wf_ctx = get_workflow_context()

    # If this workflow already hit Gemini quota exhaustion, route directly to OpenRouter.
    if (
        wf_ctx is not None
        and wf_ctx.sticky_fallback_provider
        and wf_ctx.sticky_fallback_model
        and selected_provider == "gemini"
        and model is None
    ):
        candidates: list[tuple[str, str]] = [
            (wf_ctx.sticky_fallback_provider, wf_ctx.sticky_fallback_model)
        ]
        logger.info(
            "llm_sticky_fallback_used provider=%s model=%s reason=%s",
            wf_ctx.sticky_fallback_provider,
            wf_ctx.sticky_fallback_model,
            wf_ctx.sticky_reason or "quota_exhausted",
        )
    else:
        candidates = [(selected_provider, primary_model)]
        if selected_provider == "gemini" and model is None:
            fallback_model = get_fallback_model(provider="gemini")
            if fallback_model and fallback_model != primary_model:
                candidates.append(("gemini", fallback_model))
            if is_openrouter_fallback_enabled():
                openrouter_model = get_configured_model(provider="openrouter")
                if openrouter_model:
                    candidates.append(("openrouter", openrouter_model))

    max_retries = get_max_retries()
    max_total_time = get_max_total_retry_time()
    base_timeout = get_request_timeout()
    base_delay = get_retry_base_delay()
    started = time.monotonic()
    attempts = 0
    last_exc: Exception | None = None
    last_provider = selected_provider

    for candidate_idx, (cand_provider, candidate_model) in enumerate(candidates):
        wf_remaining = get_remaining_workflow_budget()
        if wf_remaining is not None and wf_remaining <= 0:
            logger.warning(
                "workflow_deadline_reached stage=llm_candidate remaining_s=0.00"
            )
            if last_exc is not None:
                break
            raise WorkflowDeadlineExceededError(
                "Supervisor workflow deadline exceeded before calling provider."
            )

        has_next_candidate = candidate_idx + 1 < len(candidates)

        for attempt in range(max_retries + 1):
            elapsed = time.monotonic() - started
            wf_remaining = get_remaining_workflow_budget()
            if attempts > 0 and elapsed >= max_total_time:
                break
            if wf_remaining is not None and wf_remaining <= 0:
                logger.warning(
                    "workflow_deadline_reached stage=llm_attempt remaining_s=0.00"
                )
                break

            effective_timeout = (
                min(base_timeout, max(0.1, wf_remaining))
                if wf_remaining is not None
                else base_timeout
            )
            # Pass max_retries=0 to the SDK so AgentOS owns the single retry budget.
            client = get_chat_model(
                model=candidate_model,
                temperature=temperature,
                provider=cand_provider,
                timeout=effective_timeout,
                max_retries=0,
            )
            active = (
                client.bind_tools(tools)
                if tools and hasattr(client, "bind_tools")
                else client
            )

            attempts += 1
            last_provider = cand_provider
            logger.info(
                "llm_provider_selected provider=%s model=%s attempt=%d timeout_s=%.2f",
                cand_provider,
                candidate_model,
                attempts,
                effective_timeout,
            )
            try:
                return active.invoke(messages)
            except LLMConfigurationError:
                raise
            except Exception as exc:
                last_exc = exc
                record_provider_failure(cand_provider, exc)
                diag = extract_safe_error_diagnostics(exc)
                if not is_retryable_provider_error(exc):
                    logger.warning(
                        "llm_non_retryable_error provider=%s model=%s attempt=%d http_status=%s",
                        cand_provider,
                        candidate_model,
                        attempts,
                        diag.get("http_status"),
                    )
                    raise LLMServiceError(
                        format_provider_error(exc, provider=cand_provider)
                    ) from exc

                # Skip repeated retries on exhausted quota (both for immediate fallback
                # and when the final provider itself reports daily quota exhaustion).
                if is_quota_exhausted_error(exc):
                    logger.warning(
                        "llm_quota_exhausted provider=%s model=%s attempt=%d http_status=%s api_status=%s",
                        cand_provider,
                        candidate_model,
                        attempts,
                        diag.get("http_status"),
                        diag.get("api_status"),
                    )
                    if has_next_candidate and wf_ctx is not None and cand_provider == "gemini":
                        next_provider, next_model = candidates[candidate_idx + 1]
                        if next_provider == "openrouter":
                            wf_ctx.sticky_fallback_provider = next_provider
                            wf_ctx.sticky_fallback_model = next_model
                            wf_ctx.sticky_reason = "quota_exhausted"
                            logger.info(
                                "llm_sticky_fallback_activated from_provider=%s to_provider=%s to_model=%s reason=quota_exhausted",
                                cand_provider,
                                next_provider,
                                next_model,
                            )
                    break

                local_remaining = max_total_time - (time.monotonic() - started)
                wf_remaining = get_remaining_workflow_budget()
                remaining = (
                    min(local_remaining, wf_remaining)
                    if wf_remaining is not None
                    else local_remaining
                )
                if attempt < max_retries and remaining > 0:
                    delay = min(base_delay * (2**attempt), MAX_RETRY_DELAY)
                    retry_after_s = _parse_retry_after_seconds(diag.get("retry_after"))
                    if retry_after_s is not None:
                        delay = min(max(delay, retry_after_s), MAX_RETRY_DELAY)
                    delay = min(delay, remaining)
                    logger.warning(
                        "llm_retry provider=%s model=%s attempt=%d/%d http_status=%s delay_s=%.2f remaining_s=%.2f",
                        cand_provider,
                        candidate_model,
                        attempt + 1,
                        max_retries + 1,
                        diag.get("http_status"),
                        delay,
                        remaining,
                    )
                    if delay > 0:
                        time.sleep(delay)
                else:
                    logger.warning(
                        "llm_retries_exhausted provider=%s model=%s attempts=%d http_status=%s remaining_s=%.2f",
                        cand_provider,
                        candidate_model,
                        attempt + 1,
                        diag.get("http_status"),
                        max(0.0, remaining),
                    )
                    break

        if has_next_candidate:
            next_provider, next_model = candidates[candidate_idx + 1]
            local_remaining = max_total_time - (time.monotonic() - started)
            wf_remaining = get_remaining_workflow_budget()
            remaining = (
                min(local_remaining, wf_remaining)
                if wf_remaining is not None
                else local_remaining
            )
            if wf_remaining is not None and wf_remaining <= 0:
                logger.warning(
                    "workflow_deadline_reached stage=llm_fallback remaining_s=0.00"
                )
                break
            if remaining <= 0 and not (
                last_exc is not None and is_quota_exhausted_error(last_exc)
            ):
                break
            logger.warning(
                "llm_provider_fallback from_provider=%s from_model=%s to_provider=%s to_model=%s remaining_s=%.2f",
                cand_provider,
                candidate_model,
                next_provider,
                next_model,
                max(0.0, remaining),
            )

    wf_remaining_end = get_remaining_workflow_budget()
    if wf_remaining_end is not None and wf_remaining_end <= 0:
        raise WorkflowDeadlineExceededError(
            "Supervisor workflow deadline exceeded while waiting for LLM provider. "
            f"(attempts={attempts})"
        ) from last_exc

    if last_exc is not None:
        base_message = format_provider_error(last_exc, provider=last_provider)
        raise LLMServiceError(f"{base_message} (attempts={attempts})") from last_exc
    raise LLMServiceError(
        f"Failed to get a response from {get_provider_display_name(last_provider)}. "
        "No LLM attempts were executed."
    )


def generate_response(
    prompt: str,
    model: str | None = None,
    temperature: float = 0.0,
    system_prompt: str | None = None,
    chat_model: Any | None = None,
    provider: str | None = None,
) -> str:
    """Send a user message to the configured LLM provider and return its text response."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    messages: list[BaseMessage] = []
    if system_prompt and system_prompt.strip():
        messages.append(SystemMessage(content=system_prompt.strip()))
    messages.append(HumanMessage(content=prompt))

    response = invoke_with_resilience(
        messages=messages,
        model=model,
        temperature=temperature,
        provider=provider,
        chat_model=chat_model,
    )
    return _extract_text(response.content)
