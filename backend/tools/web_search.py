"""Modular web search tool for AgentOS using the `ddgs` package."""

import logging
import os
import re
from typing import Any, Protocol
from urllib.parse import urlparse

from ddgs import DDGS
from langchain_core.tools import tool

DEFAULT_MAX_RESULTS = 5
MAX_ALLOWED_RESULTS = 10
DEFAULT_SEARCH_TIMEOUT = 15
_ALLOWED_SCHEMES = {"http", "https"}

logger = logging.getLogger(__name__)


def get_search_timeout() -> int:
    """Return the configured DDGS search timeout in seconds (default: 15)."""
    raw = os.getenv("WEB_SEARCH_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_SEARCH_TIMEOUT
    try:
        parsed = int(float(raw))
        return parsed if parsed >= 1 else DEFAULT_SEARCH_TIMEOUT
    except ValueError:
        return DEFAULT_SEARCH_TIMEOUT


_GOOGLE_HOST_RE = re.compile(
    r"^(?:[^.]+\.)*google\.[a-z]{2,}(?:\.[a-z]{2})?$"
)


def _is_search_redirect_url(hostname: str, path: str) -> bool:
    """Return True for known search-engine advertising or tracking redirect URLs."""
    host = hostname.lower().rstrip(".")
    norm_path = (path or "").lower()

    if host == "bing.com" or host.endswith(".bing.com"):
        if (
            norm_path in {"/aclick", "/ck/a"}
            or norm_path.startswith(("/aclick/", "/ck/a/", "/fd/ls/"))
        ):
            return True

    if _GOOGLE_HOST_RE.match(host):
        if norm_path in {"/url", "/aclk"} or norm_path.startswith(("/url/", "/aclk/")):
            return True

    if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
        if norm_path == "/l" or norm_path.startswith("/l/"):
            return True

    if host == "r.search.yahoo.com" or host.endswith(".r.search.yahoo.com"):
        return True

    return False


def validate_public_http_url(raw_url: Any) -> tuple[str | None, str | None]:
    """Validate that `raw_url` is an absolute HTTP or HTTPS URL.

    Never fabricates or reconstructs URLs from relative redirect identifiers.

    Returns:
        `(original_url, None)` when valid, or `(None, reason)` when invalid.
    """
    if raw_url is None:
        return None, "missing_url"
    text = str(raw_url).strip()
    if not text:
        return None, "missing_url"
    if any(ch.isspace() for ch in text):
        return None, "contains_whitespace"
    if text.startswith(("/", "?", "#")):
        return None, "relative_path"

    try:
        parsed = urlparse(text)
        # Accessing `.port` validates malformed port strings (e.g., ':abc').
        _ = parsed.port
    except ValueError:
        return None, "malformed_url"

    scheme = (parsed.scheme or "").lower()
    if not scheme:
        return None, "relative_path"
    if scheme not in _ALLOWED_SCHEMES:
        return None, "invalid_scheme"

    hostname = parsed.hostname
    if not parsed.netloc or not hostname:
        return None, "missing_host"
    if hostname.startswith(".") or hostname.endswith(".") or ".." in hostname:
        return None, "malformed_host"
    if _is_search_redirect_url(hostname, parsed.path):
        return None, "redirect_url"

    return text, None


def filter_valid_search_results(
    results: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Keep only search results with valid absolute HTTP/HTTPS URLs."""
    valid: list[dict[str, str]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        raw_url = item.get("url")
        valid_url, reason = validate_public_http_url(raw_url)
        if valid_url is None:
            logger.info("web_search_result_excluded reason=%s", reason)
            continue
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        valid.append(
            {
                "title": title,
                "url": valid_url,
                "snippet": snippet,
            }
        )
    return valid


class SearchProvider(Protocol):
    """Protocol for pluggable web search providers."""

    def search(self, query: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        """Execute a web search and return normalized result dictionaries."""
        ...


class DuckDuckGoSearchProvider:
    """Default web search provider backed by DuckDuckGo (`ddgs`, no API key required)."""

    def __init__(self, timeout: int | None = None) -> None:
        self.timeout = timeout

    def search(self, query: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        active_timeout = (
            max(1, int(self.timeout))
            if self.timeout is not None
            else get_search_timeout()
        )
        with DDGS(timeout=active_timeout) as client:
            raw_results = list(client.text(query, max_results=max_results))

        normalized: list[dict[str, str]] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            raw_url = item.get("href") or item.get("url")
            valid_url, reason = validate_public_http_url(raw_url)
            if valid_url is None:
                logger.info("web_search_result_excluded reason=%s", reason)
                continue
            snippet = str(item.get("body") or item.get("snippet") or "").strip()
            normalized.append(
                {
                    "title": title,
                    "url": valid_url,
                    "snippet": snippet,
                }
            )
        return normalized


def perform_web_search(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS,
    provider: SearchProvider | None = None,
) -> dict[str, Any]:
    """Run a web search safely using the configured or injected provider.

    Returns a structured dictionary with `status` ("success", "empty", or "error"),
    `query`, `results` (list of `{title, url, snippet}`), and `error` (str or None).
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {
            "status": "error",
            "query": "",
            "results": [],
            "error": "Search query cannot be empty.",
        }

    limit = max(1, min(int(max_results), MAX_ALLOWED_RESULTS))
    active_provider = provider or DuckDuckGoSearchProvider()

    try:
        raw_results = active_provider.search(cleaned_query, max_results=limit)
    except Exception as exc:
        err_name = type(exc).__name__
        if isinstance(exc, TimeoutError) or "timeout" in err_name.lower():
            return {
                "status": "error",
                "query": cleaned_query,
                "results": [],
                "error": f"Web search timed out ({err_name}).",
            }
        return {
            "status": "error",
            "query": cleaned_query,
            "results": [],
            "error": f"Web search failed ({err_name}).",
        }

    results = filter_valid_search_results(raw_results or [])
    if not results:
        return {
            "status": "empty",
            "query": cleaned_query,
            "results": [],
            "error": None,
        }

    return {
        "status": "success",
        "query": cleaned_query,
        "results": results,
        "error": None,
    }


@tool("search_web")
def search_web(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> dict[str, Any]:
    """Search the web for current information and return structured results.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (1 to 10, default 5).
    """
    return perform_web_search(query=query, max_results=max_results)
