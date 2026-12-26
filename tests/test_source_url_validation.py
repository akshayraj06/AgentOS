"""Offline tests for strict source URL validation in web_search and Research Agent."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from backend.agents.research_agent import run_research_agent
from backend.tools.web_search import (
    perform_web_search,
    validate_public_http_url,
)


class _StaticSearchProvider:
    def __init__(self, results):
        self._results = results

    def search(self, query: str, max_results: int = 5):
        return self._results


class _FakeQuotaError(Exception):
    def __init__(self) -> None:
        super().__init__("quota exhausted")
        self.code = 429
        self.response_json = {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "quota exhausted",
            }
        }
        self.response = SimpleNamespace(status_code=429, headers={})


class _ToolThenSummaryModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, _messages):
        return self._responses.pop(0)


class TestSourceURLValidation(unittest.TestCase):
    """Verify only absolute HTTP/HTTPS URLs are accepted and invalid ones excluded."""

    def test_valid_https_and_http_urls(self) -> None:
        self.assertEqual(
            validate_public_http_url("https://example.com/docs?page=1"),
            ("https://example.com/docs?page=1", None),
        )
        self.assertEqual(
            validate_public_http_url("http://example.org/report"),
            ("http://example.org/report", None),
        )

    def test_relative_go_v1_path_rejected(self) -> None:
        url, reason = validate_public_http_url("/go/v1/AQVwGc_some_redirect_token")
        self.assertIsNone(url)
        self.assertEqual(reason, "relative_path")

    def test_empty_and_missing_urls_rejected(self) -> None:
        for bad in (None, "", "   "):
            url, reason = validate_public_http_url(bad)
            self.assertIsNone(url)
            self.assertEqual(reason, "missing_url")

    def test_malformed_and_non_http_urls_rejected(self) -> None:
        for bad in (
            "javascript:alert(1)",
            "ftp://example.com/file",
            "https:///missing-host",
            "https://example.com:notaport/path",
            "not-a-url",
            "https://..example.com",
        ):
            url, reason = validate_public_http_url(bad)
            self.assertIsNone(url, msg=f"Should reject {bad!r}")
            self.assertIsNotNone(reason)

    def test_urls_with_whitespace_rejected(self) -> None:
        url, reason = validate_public_http_url("https://example.com/my page")
        self.assertIsNone(url)
        self.assertEqual(reason, "contains_whitespace")

    def test_perform_web_search_excludes_invalid_and_preserves_valid_metadata(
        self,
    ) -> None:
        provider = _StaticSearchProvider(
            [
                {
                    "title": "Valid HTTPS",
                    "url": "https://example.com/valid-article",
                    "snippet": "Accurate public snippet.",
                },
                {
                    "title": "Broken Redirect",
                    "url": "/go/v1/AQVwGc_internal_only",
                    "snippet": "Should be excluded.",
                },
                {
                    "title": "Missing URL",
                    "url": "",
                    "snippet": "Should be excluded.",
                },
                {
                    "title": "Valid HTTP",
                    "url": "http://example.org/legacy",
                    "snippet": "Preserved HTTP snippet.",
                },
            ]
        )

        result = perform_web_search("test query", provider=provider)
        self.assertEqual(result["status"], "success")
        self.assertEqual(
            result["results"],
            [
                {
                    "title": "Valid HTTPS",
                    "url": "https://example.com/valid-article",
                    "snippet": "Accurate public snippet.",
                },
                {
                    "title": "Valid HTTP",
                    "url": "http://example.org/legacy",
                    "snippet": "Preserved HTTP snippet.",
                },
            ],
        )

    def test_all_invalid_results_return_empty_status(self) -> None:
        provider = _StaticSearchProvider(
            [{"title": "Redirect", "url": "/go/v1/AQVwGc_only", "snippet": "x"}]
        )
        result = perform_web_search("test query", provider=provider)
        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["results"], [])

    def test_research_agent_excludes_invalid_sources_and_preserves_valid_urls(
        self,
    ) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked search returning a mix of valid and invalid URLs."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Redirect Identifier",
                        "url": "/go/v1/AQVwGc_xyz",
                        "snippet": "Internal redirect path.",
                    },
                    {
                        "title": "Official Docs",
                        "url": "https://example.com/official-docs",
                        "snippet": "Authoritative documentation.",
                    },
                    {
                        "title": "Whitespace URL",
                        "url": "https://example.com/bad path",
                        "snippet": "Malformed URL with space.",
                    },
                    {
                        "title": "No URL Entry",
                        "url": "",
                        "snippet": "Missing URL.",
                    },
                ],
                "error": None,
            }

        model = _ToolThenSummaryModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "docs"},
                            "id": "call_url_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="Summary citing https://example.com/official-docs"
                ),
            ]
        )

        state = run_research_agent(
            query="Find official docs",
            model=model,
            tools=[fake_search_web],
        )

        self.assertEqual(state["status"], "completed")
        self.assertEqual(
            state["sources"],
            [
                {
                    "title": "Official Docs",
                    "url": "https://example.com/official-docs",
                    "snippet": "Authoritative documentation.",
                }
            ],
        )

    def test_fallback_compatibility_preserves_only_valid_sources(self) -> None:
        @tool("search_web")
        def fake_search_web(query: str, max_results: int = 5) -> dict:
            """Mocked search tool."""
            return {
                "status": "success",
                "query": query,
                "results": [
                    {
                        "title": "Redirect",
                        "url": "/go/v1/AQVwGc_fallback",
                        "snippet": "Drop me.",
                    },
                    {
                        "title": "Valid Fallback Source",
                        "url": "https://example.com/fallback-source",
                        "snippet": "Keep me.",
                    },
                ],
                "error": None,
            }

        gemini_client = MagicMock()
        gemini_client.bind_tools.return_value = gemini_client
        gemini_client.invoke.side_effect = _FakeQuotaError()

        or_model = _ToolThenSummaryModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "fallback"},
                            "id": "call_fb_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Cited https://example.com/fallback-source"),
            ]
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeGeminiKeyForUrlTest01",
                    "GEMINI_MODEL": "gemini-3.5-flash",
                    "GEMINI_FALLBACK_MODEL": "",
                    "OPENROUTER_ENABLED": "true",
                    "OPENROUTER_API_KEY": "sk-or-v1-fakeopenrouterkeyurltest01",
                    "OPENROUTER_MODEL": "openrouter/free",
                    "LLM_MAX_RETRIES": "2",
                    "LLM_MAX_TOTAL_RETRY_TIME": "90",
                    "LLM_RETRY_BASE_DELAY": "0",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=gemini_client,
            ),
            patch(
                "backend.services.llm_service.ChatOpenRouter",
                return_value=or_model,
            ),
        ):
            state = run_research_agent(
                query="Fallback URL check",
                tools=[fake_search_web],
            )

        self.assertEqual(state["status"], "completed")
        self.assertEqual(len(state["sources"]), 1)
        self.assertEqual(
            state["sources"][0]["url"],
            "https://example.com/fallback-source",
        )


if __name__ == "__main__":
    unittest.main()
