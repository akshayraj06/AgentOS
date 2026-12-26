"""Manual connection test script for the AgentOS OpenAI LLM service.

Run from the project root after configuring OPENAI_API_KEY in .env:
    python scripts/test_llm.py
"""

from pathlib import Path
import sys

# Ensure the project root is importable when running `python scripts/test_llm.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.llm_service import (  # noqa: E402
    LLMConfigurationError,
    LLMServiceError,
    generate_response,
    get_configured_model,
    is_api_key_configured,
)


def main() -> int:
    """Verify OpenAI configuration and send a single test prompt."""
    print("Checking AgentOS OpenAI configuration...")
    if not is_api_key_configured():
        print(
            "[ERROR] OPENAI_API_KEY is missing or still set to a placeholder. "
            "Copy .env.example to .env and add your key before running this script."
        )
        return 1

    model_name = get_configured_model()
    print(f"[OK] OPENAI_API_KEY is configured (value hidden). Model: {model_name}")

    test_prompt = "Reply in one short sentence confirming that AgentOS is connected."
    print(f"Sending test prompt: {test_prompt!r}")

    try:
        reply = generate_response(test_prompt)
    except LLMConfigurationError as exc:
        print(f"[CONFIG ERROR] {exc}")
        return 1
    except LLMServiceError as exc:
        print(f"[API ERROR] {exc}")
        return 1

    print("\nAI Response:")
    print(reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
