"""Unit tests for safe provider error diagnostics and secret redaction."""

from types import SimpleNamespace
import unittest

from backend.services.llm_service import (
    extract_safe_error_diagnostics,
    format_provider_error,
)


class _FakeGoogleAPIError(Exception):
    """Minimal stand-in matching google.genai.errors.APIError / GoogleAPIError shape."""

    def __init__(self, code: int, response_json: dict, headers: dict | None = None) -> None:
        super().__init__("Google API error")
        self.code = code
        self.response_json = response_json
        self.response = SimpleNamespace(status_code=code, headers=headers or {})


class TestGeminiSafeDiagnostics(unittest.TestCase):
    """Verify safe diagnostic extraction and redaction for Google API errors."""

    def test_extracts_status_code_message_request_id_and_retry_delay(self) -> None:
        exc = _FakeGoogleAPIError(
            code=503,
            response_json={
                "error": {
                    "code": 503,
                    "status": "UNAVAILABLE",
                    "message": "The model is overloaded. Please try again later.",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "12s",
                        }
                    ],
                }
            },
            headers={
                "X-Request-Id": "req-abc-123",
                "Authorization": "Bearer should-never-be-read",
            },
        )

        diag = extract_safe_error_diagnostics(exc)
        self.assertEqual(diag["error_type"], "_FakeGoogleAPIError")
        self.assertEqual(diag["http_status"], 503)
        self.assertEqual(diag["api_status"], "UNAVAILABLE")
        self.assertEqual(diag["request_id"], "req-abc-123")
        self.assertEqual(diag["retry_after"], "12s")
        self.assertIn("overloaded", diag["message"])

        formatted = format_provider_error(exc, provider="gemini")
        self.assertIn("Failed to get a response from Gemini", formatted)
        self.assertIn("http_status=503", formatted)
        self.assertIn("api_status=UNAVAILABLE", formatted)
        self.assertIn("retry_after=12s", formatted)
        self.assertIn("request_id=req-abc-123", formatted)
        self.assertNotIn("should-never-be-read", formatted)

    def test_redacts_api_keys_and_tokens_from_error_messages(self) -> None:
        fake_google_key = "AIzaSyFakeSecretKeyValue1234567890"
        fake_openai_key = "sk-FakeOpenAISecretKey999999999"
        exc = _FakeGoogleAPIError(
            code=500,
            response_json={
                "error": {
                    "code": 500,
                    "status": "INTERNAL",
                    "message": (
                        f"Request failed with {fake_google_key}, "
                        f"key={fake_openai_key}, Bearer topsecret.jwt.token"
                    ),
                }
            },
        )

        formatted = format_provider_error(exc, provider="gemini")
        self.assertNotIn(fake_google_key, formatted)
        self.assertNotIn(fake_openai_key, formatted)
        self.assertNotIn("topsecret.jwt.token", formatted)
        self.assertIn("[REDACTED]", formatted)

    def test_plain_exception_keeps_clean_backward_compatible_message(self) -> None:
        formatted = format_provider_error(RuntimeError("boom"), provider="openai")
        self.assertEqual(
            formatted,
            "Failed to get a response from OpenAI (RuntimeError). "
            "Check your network connection, model name, and API quota.",
        )


if __name__ == "__main__":
    unittest.main()
