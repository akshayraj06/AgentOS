"""Automated unit tests for backend.services.llm_service (no real API key required)."""

import os
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from backend.services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
    generate_response,
    is_api_key_configured,
)


class TestLLMService(unittest.TestCase):
    """Verify configuration checks, mocked responses, and error handling."""

    def test_missing_api_key_raises_configuration_error(self) -> None:
        """Missing OPENAI_API_KEY should raise LLMConfigurationError safely."""
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": ""},
                clear=False,
            ),
        ):
            self.assertFalse(is_api_key_configured())
            with self.assertRaises(LLMConfigurationError) as ctx:
                generate_response("Hello")
            self.assertIn("OPENAI_API_KEY is not configured", str(ctx.exception))

    def test_placeholder_api_key_is_rejected(self) -> None:
        """Placeholder OPENAI_API_KEY values should be treated as unconfigured."""
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "your_openai_api_key_here"},
                clear=False,
            ),
        ):
            self.assertFalse(is_api_key_configured())
            with self.assertRaises(LLMConfigurationError):
                generate_response("Hello")

    def test_successful_mocked_response(self) -> None:
        """generate_response returns text from the mocked ChatOpenAI model."""
        mock_instance = MagicMock()
        mock_instance.invoke.return_value = AIMessage(
            content="AgentOS is connected and ready."
        )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "openai",
                    "OPENAI_API_KEY": "sk-test-fake-key",
                    "OPENAI_MODEL": "gpt-4o-mini",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatOpenAI",
                return_value=mock_instance,
            ) as mock_chat_cls,
        ):
            self.assertTrue(is_api_key_configured())
            result = generate_response("Say hello")

        self.assertEqual(result, "AgentOS is connected and ready.")
        mock_chat_cls.assert_called_once_with(
            model="gpt-4o-mini",
            api_key="sk-test-fake-key",
            temperature=0.0,
            timeout=30.0,
            max_retries=0,
        )
        mock_instance.invoke.assert_called_once()

    def test_api_error_raises_service_error_without_leaking_key(self) -> None:
        """Provider errors should raise LLMServiceError without exposing the API key."""
        fake_key = "sk-test-secret-do-not-leak"
        mock_instance = MagicMock()
        mock_instance.invoke.side_effect = RuntimeError("Upstream connection failed")

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": fake_key},
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatOpenAI",
                return_value=mock_instance,
            ),
        ):
            with self.assertRaises(LLMServiceError) as ctx:
                generate_response("Hello")

        message = str(ctx.exception)
        self.assertIn("Failed to get a response from OpenAI", message)
        self.assertNotIn(fake_key, message)

    def test_empty_prompt_raises_value_error(self) -> None:
        """Blank prompts should fail fast before calling the model."""
        with self.assertRaises(ValueError):
            generate_response("   ")


if __name__ == "__main__":
    unittest.main()
