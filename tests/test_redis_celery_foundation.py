"""Offline tests for Phase 9.2 Redis + Celery foundation."""

from __future__ import annotations

import importlib
import sys
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.main import app as fastapi_app
from backend.services.celery_app import (
    CELERY_APP_NAME,
    TASK_HARD_TIME_LIMIT_S,
    TASK_SOFT_TIME_LIMIT_S,
    celery_app,
    create_celery_app,
)
from backend.services.redis_service import (
    DEFAULT_REDIS_TIMEOUT_S,
    DEFAULT_REDIS_URL,
    RedisConfigurationError,
    check_redis_availability,
    get_redis_timeout,
    get_redis_url,
)


class TestRedisConfigurationAndAvailability(unittest.TestCase):
    def test_default_redis_url_and_env_override(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            with patch.dict("os.environ", {"REDIS_URL": ""}):
                self.assertEqual(get_redis_url(load_dotenv_file=False), DEFAULT_REDIS_URL)
            with patch.dict("os.environ", {"REDIS_URL": "redis://custom-host:6380/2"}):
                self.assertEqual(
                    get_redis_url(load_dotenv_file=False),
                    "redis://custom-host:6380/2",
                )

    def test_invalid_redis_url_rejected_without_leaking_secret(self) -> None:
        secret = "MY_REDIS_SECRET_PASS_999"
        with patch.dict("os.environ", {"REDIS_URL": f"http://user:{secret}@host:6379/0"}):
            with self.assertRaises(RedisConfigurationError) as ctx:
                get_redis_url(load_dotenv_file=False)
        self.assertNotIn(secret, str(ctx.exception))

    def test_redis_timeout_default_and_validation(self) -> None:
        with patch.dict("os.environ", {"REDIS_CONNECT_TIMEOUT": ""}):
            self.assertEqual(get_redis_timeout(), DEFAULT_REDIS_TIMEOUT_S)
        with patch.dict("os.environ", {"REDIS_CONNECT_TIMEOUT": "3.5"}):
            self.assertEqual(get_redis_timeout(), 3.5)
        with patch.dict("os.environ", {"REDIS_CONNECT_TIMEOUT": "bad"}):
            self.assertEqual(get_redis_timeout(), DEFAULT_REDIS_TIMEOUT_S)

    def test_availability_succeeds_with_mocked_client_and_closes(self) -> None:
        fake_client = MagicMock()
        fake_client.ping.return_value = True
        factory = MagicMock(return_value=fake_client)

        result = check_redis_availability(
            redis_url="redis://localhost:6379/0",
            timeout=1.5,
            client_factory=factory,
        )
        self.assertEqual(
            result,
            {"available": True, "status": "available", "error_type": None},
        )
        factory.assert_called_once_with(
            "redis://localhost:6379/0",
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
        )
        fake_client.ping.assert_called_once()
        fake_client.close.assert_called_once()

    def test_availability_handles_connection_error_without_leaking_secret(self) -> None:
        secret = "REDIS_CONN_SECRET_XYZ"
        fake_client = MagicMock()
        fake_client.ping.side_effect = ConnectionError(
            f"failed to reach redis://default:{secret}@localhost:6379/0"
        )
        factory = MagicMock(return_value=fake_client)

        result = check_redis_availability(
            redis_url=f"redis://default:{secret}@localhost:6379/0",
            timeout=1.0,
            client_factory=factory,
        )
        self.assertFalse(result["available"])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["error_type"], "ConnectionError")
        self.assertNotIn(secret, str(result))
        fake_client.close.assert_called_once()

    def test_availability_handles_invalid_url_safely(self) -> None:
        secret = "BAD_URL_SECRET_123"
        result = check_redis_availability(redis_url=f"ftp://u:{secret}@host/0")
        self.assertEqual(
            result,
            {
                "available": False,
                "status": "unavailable",
                "error_type": "RedisConfigurationError",
            },
        )
        self.assertNotIn(secret, str(result))


class TestCeleryFoundation(unittest.TestCase):
    def test_celery_app_configuration(self) -> None:
        self.assertEqual(celery_app.main, CELERY_APP_NAME)
        self.assertEqual(celery_app.conf.task_serializer, "json")
        self.assertEqual(celery_app.conf.result_serializer, "json")
        self.assertEqual(celery_app.conf.accept_content, ["json"])
        self.assertEqual(celery_app.conf.timezone, "UTC")
        self.assertTrue(celery_app.conf.enable_utc)
        self.assertTrue(celery_app.conf.task_ignore_result)
        self.assertTrue(celery_app.conf.task_track_started)
        self.assertEqual(celery_app.conf.worker_prefetch_multiplier, 1)
        self.assertTrue(celery_app.conf.task_acks_late)
        self.assertTrue(celery_app.conf.task_reject_on_worker_lost)
        self.assertTrue(celery_app.conf.broker_connection_retry_on_startup)
        self.assertEqual(celery_app.conf.task_soft_time_limit, TASK_SOFT_TIME_LIMIT_S)
        self.assertEqual(celery_app.conf.task_time_limit, TASK_HARD_TIME_LIMIT_S)
        self.assertIsNone(celery_app.conf.result_backend)

    def test_create_celery_app_uses_configured_broker_url(self) -> None:
        custom = create_celery_app(broker_url="redis://broker.local:6379/5")
        self.assertEqual(custom.conf.broker_url, "redis://broker.local:6379/5")
        self.assertTrue(custom.conf.task_ignore_result)

    def test_importing_modules_does_not_connect_to_redis(self) -> None:
        mod_names = ("backend.services.redis_service", "backend.services.celery_app")
        saved = {name: sys.modules.get(name) for name in mod_names}
        try:
            with patch("redis.Redis.from_url", side_effect=AssertionError("Must not connect on import")):
                for mod_name in mod_names:
                    sys.modules.pop(mod_name, None)
                    importlib.import_module(mod_name)
        finally:
            for name, original in saved.items():
                if original is not None:
                    sys.modules[name] = original
                else:
                    sys.modules.pop(name, None)

    def test_fastapi_health_works_without_redis(self) -> None:
        with patch("backend.main.init_checkpointer"), patch("backend.main.close_checkpointer"):
            with TestClient(fastapi_app) as client:
                resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "healthy")
