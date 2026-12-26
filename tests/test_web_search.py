"""Unit tests for backend.tools.web_search using mocked search providers."""

import unittest

from backend.tools.web_search import perform_web_search, search_web


class _MockSuccessProvider:
    def __init__(self, results):
        self._results = results
        self.calls = []

    def search(self, query: str, max_results: int = 5):
        self.calls.append((query, max_results))
        return self._results


class _MockErrorProvider:
    def search(self, query: str, max_results: int = 5):
        raise ConnectionError("Simulated network failure")


class TestWebSearchTool(unittest.TestCase):
    """Verify web_search behavior without making real network requests."""

    def test_search_tool_metadata(self) -> None:
        """search_web is registered as a LangChain tool with the expected name."""
        self.assertEqual(search_web.name, "search_web")

    def test_successful_search_with_mock_provider(self) -> None:
        """perform_web_search returns structured results from the provider."""
        provider = _MockSuccessProvider(
            [
                {
                    "title": "AgentOS Docs",
                    "url": "https://example.com/agentos",
                    "snippet": "Multi-agent intelligence platform.",
                }
            ]
        )

        result = perform_web_search("AgentOS", max_results=3, provider=provider)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["query"], "AgentOS")
        self.assertIsNone(result["error"])
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["url"], "https://example.com/agentos")
        self.assertEqual(provider.calls, [("AgentOS", 3)])

    def test_empty_search_results(self) -> None:
        """Empty provider results return status='empty' and an empty list."""
        provider = _MockSuccessProvider([])

        result = perform_web_search("obscure query", provider=provider)

        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["results"], [])
        self.assertIsNone(result["error"])

    def test_search_provider_error_handled_safely(self) -> None:
        """Provider exceptions return status='error' without crashing."""
        result = perform_web_search("AgentOS", provider=_MockErrorProvider())

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["results"], [])
        self.assertIn("ConnectionError", result["error"])

    def test_blank_query_returns_error(self) -> None:
        """Blank queries fail cleanly without calling the provider."""
        result = perform_web_search("   ")

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"], "Search query cannot be empty.")


if __name__ == "__main__":
    unittest.main()
