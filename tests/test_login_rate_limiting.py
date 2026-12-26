"""Isolated offline tests for Stage 5C login rate limiting."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api.auth import (
    INVALID_CREDENTIALS_MESSAGE,
    RATE_LIMITED_MESSAGE,
    RATE_LIMITER_UNAVAILABLE_MESSAGE,
)
from backend.database.session import get_db
from backend.main import app
from backend.services.login_rate_limiter import (
    LoginRateLimiter,
    RateLimiterUnavailableError,
    get_login_rate_limiter,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestLoginRateLimiterUnit(unittest.TestCase):
    def test_expiry_bounded_cleanup_and_concurrency(self) -> None:
        clock = _FakeClock()
        limiter = LoginRateLimiter(
            max_ip_failures=5,
            max_email_failures=5,
            window_seconds=900.0,
            max_entries=10,
            clock=clock,
        )

        # Fill up to limit for one email
        for _ in range(5):
            limiter.record_failure("10.0.0.1", "User@Example.com")
        retry_after = limiter.check_allowed("10.0.0.2", "user@example.com")
        self.assertGreater(retry_after, 0)
        self.assertLessEqual(retry_after, 900)

        # Advance past window -> eligible again
        clock.advance(901.0)
        self.assertEqual(limiter.check_allowed("10.0.0.2", "user@example.com"), 0)

        # Bounded state cleanup keeps entries <= max_entries
        for i in range(25):
            limiter.record_failure(f"10.0.1.{i}", f"u{i}@example.com")
        stats = limiter.stats()
        self.assertLessEqual(stats["ip_entries"], 10)
        self.assertLessEqual(stats["email_entries"], 10)

        # Concurrent failure recording is thread-safe
        limiter.reset()

        def fail_once(idx: int) -> None:
            limiter.record_failure("192.0.2.1", f"race{idx}@example.com")

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(fail_once, range(20)))
        self.assertGreater(limiter.check_allowed("192.0.2.1", "other@example.com"), 0)


class TestLoginEndpointRateLimiting(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = _FakeClock()
        self.limiter = LoginRateLimiter(
            max_ip_failures=5,
            max_email_failures=5,
            window_seconds=900.0,
            clock=self.clock,
        )
        self._patches = [
            patch("backend.main.init_checkpointer"),
            patch("backend.main.close_checkpointer"),
        ]
        for p in self._patches:
            p.start()

        def override_get_db():
            yield MagicMock()

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_login_rate_limiter] = lambda: self.limiter
        self.client = TestClient(app, base_url="http://127.0.0.1:8000")

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        app.dependency_overrides.clear()

    def test_failed_attempts_return_401_then_429_with_retry_after_and_generic_error(self) -> None:
        with patch("backend.api.auth.authenticate_user", return_value=None):
            for _ in range(5):
                resp = self.client.post(
                    "/api/auth/login",
                    json={"email": "unknown@example.com", "password": "wrong"},
                )
                self.assertEqual(resp.status_code, 401)
                self.assertEqual(resp.json()["detail"], INVALID_CREDENTIALS_MESSAGE)

            # 6th attempt from same IP / email -> 429 with Retry-After, ignoring spoofed X-Forwarded-For
            blocked = self.client.post(
                "/api/auth/login",
                json={"email": "UNKNOWN@example.com", "password": "wrong"},
                headers={"X-Forwarded-For": "203.0.113.99"},
            )
        self.assertEqual(blocked.status_code, 429)
        self.assertEqual(blocked.json()["detail"], RATE_LIMITED_MESSAGE)
        self.assertGreater(int(blocked.headers.get("Retry-After", "0")), 0)

    def test_per_email_throttling_across_different_ips(self) -> None:
        self.limiter.record_failure("10.1.0.1", "target@example.com")
        self.limiter.record_failure("10.1.0.2", "TARGET@example.com")
        self.limiter.record_failure("10.1.0.3", "target@example.com")
        self.limiter.record_failure("10.1.0.4", "target@example.com")
        self.limiter.record_failure("10.1.0.5", "target@example.com")

        with patch("backend.api.auth.authenticate_user", return_value=None):
            resp = self.client.post(
                "/api/auth/login",
                json={"email": "target@example.com", "password": "wrong"},
            )
        self.assertEqual(resp.status_code, 429)
        self.assertIn("Retry-After", resp.headers)

    def test_successful_login_clears_email_counter_and_is_not_blocked_below_limit(self) -> None:
        for _ in range(4):
            self.limiter.record_failure("10.2.0.1", "alice@example.com")

        fake_user = MagicMock(
            id="00000000-0000-0000-0000-0000000000e1",
            email="alice@example.com",
            role="user",
            is_active=True,
            created_at=datetime.now(timezone.utc),
        )
        with (
            patch("backend.api.auth.authenticate_user", return_value=fake_user),
            patch(
                "backend.api.auth.create_user_session",
                return_value=(MagicMock(), "dummy-raw-token"),
            ),
            patch.dict("os.environ", {"APP_ENV": "development"}, clear=False),
        ):
            ok_resp = self.client.post(
                "/api/auth/login",
                json={"email": "Alice@example.com", "password": "correct"},
            )
        self.assertEqual(ok_resp.status_code, 200)
        # Email counter cleared -> still allowed from a different IP
        self.assertEqual(
            self.limiter.check_allowed("10.2.0.99", "alice@example.com"),
            0,
        )

    def test_concurrent_failed_logins_do_not_exceed_limit(self) -> None:
        import threading

        barrier = threading.Barrier(10)
        verify_calls = 0
        verify_lock = threading.Lock()

        def slow_auth(_db, _email, _password):
            nonlocal verify_calls
            with verify_lock:
                verify_calls += 1
            return None

        def attempt(idx: int) -> int:
            c = TestClient(app, base_url="http://127.0.0.1:8000")
            barrier.wait()
            return c.post(
                "/api/auth/login",
                json={"email": f"burst{idx}@example.com", "password": "wrong"},
            ).status_code

        with patch("backend.api.auth.authenticate_user", side_effect=slow_auth):
            with ThreadPoolExecutor(max_workers=10) as ex:
                codes = list(ex.map(attempt, range(10)))

        self.assertEqual(codes.count(401), 5)
        self.assertEqual(codes.count(429), 5)
        self.assertEqual(verify_calls, 5)

    def test_fail_closed_redis_outage_returns_503_with_retry_after(self) -> None:
        broken_limiter = MagicMock()
        broken_limiter.reserve_attempt.side_effect = RateLimiterUnavailableError(
            retry_after_s=42
        )
        app.dependency_overrides[get_login_rate_limiter] = lambda: broken_limiter
        resp = self.client.post(
            "/api/auth/login",
            json={"email": "user@example.com", "password": "pw"},
        )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["detail"], RATE_LIMITER_UNAVAILABLE_MESSAGE)
        self.assertEqual(resp.headers.get("Retry-After"), "42")


if __name__ == "__main__":
    unittest.main()
