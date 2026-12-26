"""Regression tests for event-loop offloading, LLM timeouts, and safe memory init."""

import asyncio
import inspect
import os
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import httpx

from backend.api import agents as agents_api
from backend.api import memory as memory_api
from backend.api import supervisor as supervisor_api
from backend.api.auth import get_current_user
from backend.main import app
from backend.memory.context import retrieve_memory_context, save_workflow_memory
from backend.memory.embeddings import LocalSentenceTransformerProvider
from backend.services.llm_service import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_REQUEST_TIMEOUT,
    LLMConfigurationError,
    LLMServiceError,
    format_provider_error,
    generate_response,
    get_chat_model,
    get_max_retries,
    get_request_timeout,
)


class TestEventLoopProtection(unittest.TestCase):
    """Ensure slow Supervisor, Research, and Memory routes do not block GET /health."""

    def test_blocking_routes_are_sync_for_threadpool_offload(self) -> None:
        self.assertFalse(inspect.iscoroutinefunction(supervisor_api.run_supervisor))
        self.assertFalse(inspect.iscoroutinefunction(agents_api.run_research))
        self.assertFalse(inspect.iscoroutinefunction(memory_api.add_memory_endpoint))
        self.assertFalse(inspect.iscoroutinefunction(memory_api.search_memory_endpoint))
        self.assertFalse(inspect.iscoroutinefunction(memory_api.get_memory_endpoint))
        self.assertFalse(inspect.iscoroutinefunction(memory_api.delete_memory_endpoint))

    def test_health_remains_responsive_during_slow_supervisor_workflow(self) -> None:
        """GET /health completes on the event loop while Supervisor blocks a worker thread."""
        workflow_started = threading.Event()
        release_workflow = threading.Event()
        observed: dict[str, int] = {}

        def slow_supervisor_workflow(**kwargs):
            observed["worker_thread_id"] = threading.get_ident()
            workflow_started.set()
            release_workflow.wait(timeout=3.0)
            return {
                "user_query": kwargs["query"],
                "final_output": "Completed in worker thread.",
                "status": "completed",
                "plan": ["research"],
                "research_result": "Completed.",
                "sources": [],
                "analysis_result": {},
                "writer_result": {},
                "review_result": {},
                "retrieved_memories": [],
                "memory_saved": False,
                "memory_warning": None,
                "error": None,
            }

        async def run_concurrent_check() -> tuple[httpx.Response, httpx.Response]:
            observed["loop_thread_id"] = threading.get_ident()
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                supervisor_task = asyncio.create_task(
                    client.post(
                        "/api/agents/supervisor",
                        json={"query": "Slow workflow test"},
                    )
                )
                # Wait until Supervisor is genuinely executing inside the worker thread.
                for _ in range(100):
                    if workflow_started.is_set():
                        break
                    await asyncio.sleep(0.01)

                self.assertTrue(
                    workflow_started.is_set(),
                    "Supervisor workflow did not start inside worker thread.",
                )

                # GET /health MUST succeed while release_workflow is still unset.
                health_resp = await asyncio.wait_for(
                    client.get("/health"),
                    timeout=1.0,
                )
                release_workflow.set()
                supervisor_resp = await asyncio.wait_for(
                    supervisor_task,
                    timeout=2.0,
                )
                return health_resp, supervisor_resp

        user = MagicMock(
            id="00000000-0000-0000-0000-0000000000d7",
            role="user",
            is_active=True,
        )
        app.dependency_overrides[get_current_user] = lambda: user
        try:
            with patch(
                "backend.api.supervisor.run_supervisor_workflow",
                side_effect=slow_supervisor_workflow,
            ):
                health_response, supervisor_response = asyncio.run(run_concurrent_check())
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(health_response.status_code, 200)
        self.assertEqual(health_response.json()["status"], "healthy")
        self.assertEqual(supervisor_response.status_code, 200)
        self.assertEqual(
            supervisor_response.json()["final_output"],
            "Completed in worker thread.",
        )
        self.assertNotEqual(
            observed["worker_thread_id"],
            observed["loop_thread_id"],
        )


class TestLLMTimeoutsAndRetries(unittest.TestCase):
    """Verify configurable LLM_REQUEST_TIMEOUT / LLM_MAX_RETRIES and safe errors."""

    def test_default_and_custom_timeout_config(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_REQUEST_TIMEOUT": "", "LLM_MAX_RETRIES": ""},
                clear=False,
            ),
        ):
            self.assertEqual(get_request_timeout(), DEFAULT_LLM_REQUEST_TIMEOUT)
            self.assertEqual(get_max_retries(), DEFAULT_LLM_MAX_RETRIES)

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_REQUEST_TIMEOUT": "15.5", "LLM_MAX_RETRIES": "1"},
                clear=False,
            ),
        ):
            self.assertEqual(get_request_timeout(), 15.5)
            self.assertEqual(get_max_retries(), 1)

    def test_invalid_timeout_raises_configuration_error(self) -> None:
        for bad_value in ("abc", "0", "-10"):
            with (
                patch("backend.services.llm_service.load_dotenv"),
                patch.dict(
                    os.environ,
                    {"LLM_REQUEST_TIMEOUT": bad_value},
                    clear=False,
                ),
            ):
                with self.assertRaises(LLMConfigurationError):
                    get_request_timeout()

    def test_gemini_and_openai_receive_configured_timeout_and_retries(self) -> None:
        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": "AIzaSyFakeTimeoutTestKey000001",
                    "LLM_REQUEST_TIMEOUT": "25",
                    "LLM_MAX_RETRIES": "1",
                },
                clear=False,
            ),
            patch("backend.services.llm_service.ChatGoogleGenerativeAI") as mock_gemini,
        ):
            get_chat_model()
            mock_gemini.assert_called_once_with(
                model=DEFAULT_GEMINI_MODEL,
                google_api_key="AIzaSyFakeTimeoutTestKey000001",
                temperature=0.0,
                timeout=25.0,
                max_retries=1,
            )

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "openai",
                    "OPENAI_API_KEY": "sk-test-timeout-fake-key",
                    "LLM_REQUEST_TIMEOUT": "30",
                    "LLM_MAX_RETRIES": "3",
                },
                clear=False,
            ),
            patch("backend.services.llm_service.ChatOpenAI") as mock_openai,
        ):
            get_chat_model()
            mock_openai.assert_called_once_with(
                model="gpt-4o-mini",
                api_key="sk-test-timeout-fake-key",
                temperature=0.0,
                timeout=30.0,
                max_retries=3,
            )

    def test_timeout_error_message_is_provider_aware_and_safe(self) -> None:
        fake_key = "AIzaSySecretTimeoutKey99999"
        mock_instance = MagicMock()
        mock_instance.invoke.side_effect = TimeoutError(f"deadline hit {fake_key}")

        with (
            patch("backend.services.llm_service.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "GOOGLE_API_KEY": fake_key,
                    "OPENROUTER_API_KEY": "",
                },
                clear=False,
            ),
            patch(
                "backend.services.llm_service.ChatGoogleGenerativeAI",
                return_value=mock_instance,
            ),
        ):
            with self.assertRaises(LLMServiceError) as ctx:
                generate_response("Hello")

        message = str(ctx.exception)
        self.assertIn("Timed out waiting for a response from Gemini", message)
        self.assertNotIn(fake_key, message)

        self.assertIn(
            "Timed out waiting for a response from OpenAI",
            format_provider_error(TimeoutError("timeout"), provider="openai"),
        )


class TestSafeMemoryInitialization(unittest.TestCase):
    """Verify lazy, thread-safe embedding initialization and graceful error handling."""

    def test_sentence_transformer_is_lazy_and_initialized_once(self) -> None:
        provider = LocalSentenceTransformerProvider(model_name="fake-model")
        self.assertIsNone(provider._model)

        init_calls = 0

        class _FakeST:
            def __init__(self, name: str) -> None:
                nonlocal init_calls
                time.sleep(0.05)
                init_calls += 1
                self.name = name

            def encode(self, text, normalize_embeddings=True):
                return [0.1, 0.2, 0.3]

        fake_module = MagicMock(SentenceTransformer=_FakeST)
        results: list[list[float]] = []

        def worker():
            results.append(provider.embed_text("hello"))

        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        self.assertEqual(init_calls, 1)
        self.assertEqual(len(results), 4)

    def test_memory_errors_never_crash_or_claim_saved(self) -> None:
        broken_service = MagicMock()
        broken_service.search_memories.side_effect = RuntimeError("embed init failed")
        broken_service.add_memory.side_effect = RuntimeError("embed init failed")

        memories, ctx, warn = retrieve_memory_context(
            service=broken_service,
            query="test query",
            conversation_id="11111111-1111-1111-1111-111111111111",
        )
        self.assertEqual(memories, [])
        self.assertEqual(ctx, "")
        self.assertIsNotNone(warn)

        saved, save_warn = save_workflow_memory(
            service=broken_service,
            content="A substantive approved report for memory storage.",
            conversation_id="11111111-1111-1111-1111-111111111111",
            status="completed",
            approved=True,
        )
        self.assertFalse(saved)
        self.assertIsNotNone(save_warn)


if __name__ == "__main__":
    unittest.main()
