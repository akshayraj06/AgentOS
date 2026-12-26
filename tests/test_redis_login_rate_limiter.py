"""Isolated offline tests for Stage 6C.2 RedisLoginRateLimiter (zero live Redis)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
import threading
import unittest
from unittest.mock import MagicMock, patch

from backend import main as backend_main
from backend.services import login_rate_limiter as rl_module
from backend.services.login_rate_limiter import (
    DEFAULT_FAIL_CLOSED_RETRY_AFTER_S,
    LoginRateLimiter,
    RateLimiterUnavailableError,
    RedisLoginRateLimiter,
    _CHECK_WINDOW_LUA,
    _RECORD_FAILURE_LUA,
    _RESERVE_ATTEMPT_LUA,
    build_login_rate_limiter,
    close_default_login_rate_limiter,
)


class _FakeRedisZSetClient:
    """Deterministic in-memory stand-in executing the exact Lua script contracts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.sets: dict[str, dict[str, int]] = {}
        self.ttls_ms: dict[str, int] = {}
        self.eval_calls: list[tuple] = []
        self.deleted_keys: list[str] = []
        self.zrem_calls: list[tuple[str, str]] = []
        self.closed = False

    def eval(self, script: str, numkeys: int, *args):
        self.eval_calls.append((script, numkeys, args))
        if script == _RESERVE_ATTEMPT_LUA:
            keys = list(args[:numkeys])
            rest = args[numkeys:]
            has_email = int(rest[0]) == 1
            now_ms = int(rest[1])
            window_ms = int(rest[2])
            ip_limit = int(rest[3])
            email_limit = int(rest[4])
            member = str(rest[5])
            cutoff_ms = now_ms - window_ms
            with self._lock:
                def _check(k: str, limit: int) -> int:
                    bucket = self.sets.setdefault(k, {})
                    for m in [m for m, s in bucket.items() if s <= cutoff_ms]:
                        del bucket[m]
                    if len(bucket) >= limit:
                        oldest_ms = min(bucket.values())
                        return max(1, int(math.ceil(((oldest_ms + window_ms) - now_ms) / 1000.0)))
                    return 0

                ip_retry = _check(keys[0], ip_limit)
                email_retry = _check(keys[1], email_limit) if has_email else 0
                retry_after = max(ip_retry, email_retry)
                if retry_after > 0:
                    return retry_after
                self.sets.setdefault(keys[0], {})[member] = now_ms
                self.ttls_ms[keys[0]] = window_ms
                if has_email:
                    self.sets.setdefault(keys[1], {})[member] = now_ms
                    self.ttls_ms[keys[1]] = window_ms
                return 0

        key = args[0]
        now_ms = int(args[1])
        window_ms = int(args[2])
        cutoff_ms = now_ms - window_ms

        with self._lock:
            bucket = self.sets.setdefault(key, {})
            expired = [m for m, score in bucket.items() if score <= cutoff_ms]
            for m in expired:
                del bucket[m]

            if script == _CHECK_WINDOW_LUA:
                limit = int(args[3])
                if len(bucket) >= limit:
                    oldest_ms = min(bucket.values())
                    remaining_ms = (oldest_ms + window_ms) - now_ms
                    return max(1, int(math.ceil(remaining_ms / 1000.0)))
                return 0

            if script == _RECORD_FAILURE_LUA:
                member = str(args[3])
                bucket[member] = now_ms
                self.ttls_ms[key] = window_ms
                return 1

            raise AssertionError("Unexpected Lua script passed to fake Redis.")

    def zrem(self, key: str, member: str) -> int:
        self.zrem_calls.append((key, member))
        with self._lock:
            bucket = self.sets.get(key)
            if bucket is None or member not in bucket:
                return 0
            del bucket[member]
            if not bucket:
                del self.sets[key]
            return 1

    def delete(self, key: str) -> int:
        self.deleted_keys.append(key)
        with self._lock:
            return 1 if self.sets.pop(key, None) is not None else 0

    def close(self) -> None:
        self.closed = True


class TestRedisLoginRateLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.now_ms = 1_700_000_000_000
        self.fake_redis = _FakeRedisZSetClient()
        self.limiter = RedisLoginRateLimiter(
            redis_client=self.fake_redis,
            namespace="test:rl",
            window_seconds=900.0,
            max_ip_failures=5,
            max_email_failures=5,
            fail_closed=True,
            clock_ms=lambda: self.now_ms,
        )

    def test_in_memory_limiter_remains_unchanged(self) -> None:
        mem = LoginRateLimiter(max_ip_failures=5, max_email_failures=5, window_seconds=900.0)
        self.assertEqual(mem.check_allowed("10.0.0.1", "a@example.com"), 0)
        for _ in range(5):
            mem.record_failure("10.0.0.1", "a@example.com")
        self.assertGreater(mem.check_allowed("10.0.0.1", "other@example.com"), 0)
        mem.record_success("a@example.com")
        # Email cleared, IP still limited
        self.assertEqual(mem.check_allowed("10.0.0.2", "a@example.com"), 0)
        self.assertGreater(mem.check_allowed("10.0.0.1", "a@example.com"), 0)

    def test_allowed_attempt_and_sha256_key_privacy_and_ttl(self) -> None:
        raw_ip = "203.0.113.42"
        raw_email = "PrivateUser@Example.COM"
        self.assertEqual(self.limiter.check_allowed(raw_ip, raw_email), 0)
        self.limiter.record_failure(raw_ip, raw_email)

        expected_ip_hash = hashlib.sha256(raw_ip.encode("utf-8")).hexdigest()
        expected_email_hash = hashlib.sha256(
            raw_email.strip().lower().encode("utf-8")
        ).hexdigest()
        ip_key = f"test:rl:ip:{expected_ip_hash}"
        email_key = f"test:rl:email:{expected_email_hash}"

        self.assertIn(ip_key, self.fake_redis.sets)
        self.assertIn(email_key, self.fake_redis.sets)
        self.assertEqual(self.fake_redis.ttls_ms[ip_key], 900_000)
        self.assertEqual(self.fake_redis.ttls_ms[email_key], 900_000)
        # Never expose raw IP or email in keys
        for k in self.fake_redis.sets:
            self.assertNotIn(raw_ip, k)
            self.assertNotIn("privateuser", k.lower())

    def test_five_failure_ip_and_email_limits_expiry_and_retry_after(self) -> None:
        for i in range(5):
            self.limiter.record_failure("198.51.100.10", f"u{i}@example.com")
            self.now_ms += 1000

        # IP limit hit -> accurate Retry-After from oldest entry
        retry_ip = self.limiter.check_allowed("198.51.100.10", "fresh@example.com")
        self.assertEqual(retry_ip, 895)

        # Separate email limit across different IPs
        for i in range(5):
            self.limiter.record_failure(f"198.51.101.{i}", "Victim@Example.com")
        self.assertGreater(
            self.limiter.check_allowed("198.51.102.99", "victim@example.com"),
            0,
        )

        # Advance past 900s window -> allowed again
        self.now_ms += 901_000
        self.assertEqual(
            self.limiter.check_allowed("198.51.100.10", "victim@example.com"),
            0,
        )

    def test_record_success_deletes_only_email_key(self) -> None:
        for _ in range(5):
            self.limiter.record_failure("192.0.2.5", "alice@example.com")

        self.limiter.record_success("ALICE@example.com")
        self.assertEqual(len(self.fake_redis.deleted_keys), 1)
        self.assertIn(":email:", self.fake_redis.deleted_keys[0])
        # Email allowed from new IP, IP still blocked
        self.assertEqual(self.limiter.check_allowed("192.0.2.99", "alice@example.com"), 0)
        self.assertGreater(self.limiter.check_allowed("192.0.2.5", "alice@example.com"), 0)

    def test_atomic_lua_used_and_concurrent_records_are_safe(self) -> None:
        def fail_once(idx: int) -> None:
            self.limiter.record_failure("192.0.2.50", f"c{idx}@example.com")

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(fail_once, range(10)))

        # Every check/record uses EVAL with atomic Lua scripts
        self.assertTrue(all(call[0] in {_CHECK_WINDOW_LUA, _RECORD_FAILURE_LUA} for call in self.fake_redis.eval_calls))
        self.assertGreater(self.limiter.check_allowed("192.0.2.50", "other@example.com"), 0)

    def test_redis_outage_fail_closed_vs_explicit_fallback(self) -> None:
        broken_redis = MagicMock()
        broken_redis.eval.side_effect = ConnectionError("redis://:secret@host:6379/0 down")

        strict = RedisLoginRateLimiter(
            redis_client=broken_redis,
            fail_closed=True,
            fail_closed_retry_after_s=45,
        )
        self.assertEqual(strict.check_allowed("10.0.0.1", "a@example.com"), 45)

        fallback_mem = LoginRateLimiter()
        with_fallback = RedisLoginRateLimiter(
            redis_client=broken_redis,
            fail_closed=False,
            fallback_limiter=fallback_mem,
        )
        self.assertEqual(with_fallback.check_allowed("10.0.0.1", "a@example.com"), 0)
        for _ in range(5):
            with_fallback.record_failure("10.0.0.1", "a@example.com")
        self.assertGreater(with_fallback.check_allowed("10.0.0.1", "a@example.com"), 0)

    def test_malformed_redis_response_fails_closed(self) -> None:
        bad_redis = MagicMock()
        bad_redis.eval.return_value = {"unexpected": "dict"}
        strict = RedisLoginRateLimiter(redis_client=bad_redis, fail_closed=True)
        self.assertEqual(
            strict.check_allowed("10.0.0.1", "a@example.com"),
            DEFAULT_FAIL_CLOSED_RETRY_AFTER_S,
        )

    def test_lazy_client_init_and_reuse_and_factory_selection(self) -> None:
        fake_client = _FakeRedisZSetClient()
        mock_from_url = MagicMock(return_value=fake_client)
        limiter = RedisLoginRateLimiter(
            redis_url="redis://127.0.0.1:6379/0",
            timeout_seconds=1.5,
            clock_ms=lambda: self.now_ms,
        )
        # No connection on construction
        with patch("redis.Redis.from_url", mock_from_url):
            self.assertEqual(limiter.check_allowed("10.0.0.1", "a@example.com"), 0)
            limiter.record_failure("10.0.0.1", "a@example.com")
            self.assertEqual(mock_from_url.call_count, 1)
            mock_from_url.assert_called_once_with(
                "redis://127.0.0.1:6379/0",
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )

        with patch.dict(os.environ, {"LOGIN_RATE_LIMIT_BACKEND": "memory"}, clear=False):
            self.assertIsInstance(build_login_rate_limiter(), LoginRateLimiter)

        with patch.dict(
            os.environ,
            {
                "LOGIN_RATE_LIMIT_BACKEND": "redis",
                "LOGIN_RATE_LIMIT_FAIL_CLOSED": "true",
                "LOGIN_RATE_LIMIT_NAMESPACE": "custom:ns",
            },
            clear=False,
        ):
            built = build_login_rate_limiter(redis_client=self.fake_redis)
            self.assertIsInstance(built, RedisLoginRateLimiter)

        with patch.dict(os.environ, {"LOGIN_RATE_LIMIT_BACKEND": "bogus"}, clear=False):
            with self.assertRaises(ValueError):
                build_login_rate_limiter()

    def test_atomic_reserve_and_settle_burst_and_close(self) -> None:
        # 12 concurrent reservations for same IP -> strictly 5 admitted, 7 rejected
        barrier = threading.Barrier(12)

        def try_reserve(idx: int):
            barrier.wait()
            return self.limiter.reserve_attempt("203.0.113.9", f"burst{idx}@example.com")

        with ThreadPoolExecutor(max_workers=12) as ex:
            results = list(ex.map(try_reserve, range(12)))

        admitted = [r for r in results if r[0] == 0 and r[1] is not None]
        blocked = [r for r in results if r[0] > 0 and r[1] is None]
        self.assertEqual(len(admitted), 5)
        self.assertEqual(len(blocked), 7)

        # Failed settlement leaves all 5 counted
        for _, tok in admitted:
            self.limiter.release_attempt(tok, succeeded=False)
        self.assertGreater(self.limiter.reserve_attempt("203.0.113.9", "x@example.com")[0], 0)

        # Success settlement removes ONLY matching IP reservation and clears email key
        self.limiter.release_attempt(admitted[0][1], succeeded=True)
        self.assertEqual(len(self.fake_redis.zrem_calls), 1)
        self.assertEqual(len(self.fake_redis.deleted_keys), 1)
        self.assertEqual(self.limiter.check_allowed("203.0.113.9", "fresh@example.com"), 0)

        # Invalid token settlement is a safe no-op
        self.limiter.release_attempt(None, succeeded=True)
        self.limiter.release_attempt(("bad", ""), succeeded=True)

        # Fail-closed outage on reserve raises RateLimiterUnavailableError
        broken = MagicMock()
        broken.eval.side_effect = ConnectionError("down")
        strict = RedisLoginRateLimiter(
            redis_client=broken,
            fail_closed=True,
            fail_closed_retry_after_s=30,
        )
        with self.assertRaises(RateLimiterUnavailableError) as ctx:
            strict.reserve_attempt("10.0.0.1", "a@example.com")
        self.assertEqual(ctx.exception.retry_after_s, 30)

        # Safe close clears client reference
        self.limiter.close()
        self.assertTrue(self.fake_redis.closed)


class TestDefaultRateLimiterLifecycleCleanup(unittest.TestCase):
    """Isolated tests for close_default_login_rate_limiter() and FastAPI lifespan."""

    def setUp(self) -> None:
        self._original_singleton = rl_module._default_login_rate_limiter
        rl_module._default_login_rate_limiter = None

    def tearDown(self) -> None:
        rl_module._default_login_rate_limiter = self._original_singleton

    def test_close_default_noop_when_uninitialized(self) -> None:
        with patch.object(rl_module, "build_login_rate_limiter") as mock_build:
            close_default_login_rate_limiter()
            mock_build.assert_not_called()
        self.assertIsNone(rl_module._default_login_rate_limiter)

    def test_close_default_clears_in_memory_limiter_without_close_method(self) -> None:
        mem = LoginRateLimiter()
        rl_module._default_login_rate_limiter = mem
        close_default_login_rate_limiter()
        self.assertIsNone(rl_module._default_login_rate_limiter)

    def test_close_default_closes_redis_limiter_and_clears_singleton(self) -> None:
        fake_redis = _FakeRedisZSetClient()
        limiter = RedisLoginRateLimiter(redis_client=fake_redis)
        rl_module._default_login_rate_limiter = limiter

        close_default_login_rate_limiter()

        self.assertTrue(fake_redis.closed)
        self.assertIsNone(rl_module._default_login_rate_limiter)

    def test_close_default_is_idempotent(self) -> None:
        fake_redis = _FakeRedisZSetClient()
        fake_redis.close = MagicMock(wraps=fake_redis.close)
        limiter = RedisLoginRateLimiter(redis_client=fake_redis)
        rl_module._default_login_rate_limiter = limiter

        close_default_login_rate_limiter()
        close_default_login_rate_limiter()

        self.assertEqual(fake_redis.close.call_count, 1)
        self.assertIsNone(rl_module._default_login_rate_limiter)

    def test_close_default_swallows_close_exceptions_and_clears_singleton(self) -> None:
        exploding = MagicMock()
        exploding.close.side_effect = RuntimeError("simulated close failure")
        rl_module._default_login_rate_limiter = exploding

        close_default_login_rate_limiter()

        exploding.close.assert_called_once()
        self.assertIsNone(rl_module._default_login_rate_limiter)

    def test_lifespan_closes_default_limiter_after_checkpointer(self) -> None:
        call_order: list[str] = []

        async def run_lifespan() -> None:
            async with backend_main.lifespan(backend_main.app):
                call_order.append("body")

        with (
            patch.object(
                backend_main,
                "init_checkpointer",
                side_effect=lambda: call_order.append("init"),
            ),
            patch.object(
                backend_main,
                "close_checkpointer",
                side_effect=lambda: call_order.append("close_checkpointer"),
            ),
            patch.object(
                backend_main,
                "close_default_login_rate_limiter",
                side_effect=lambda: call_order.append("close_limiter"),
            ),
        ):
            asyncio.run(run_lifespan())

        self.assertEqual(
            call_order,
            ["init", "body", "close_checkpointer", "close_limiter"],
        )

    def test_lifespan_closes_default_limiter_even_when_checkpointer_close_raises(self) -> None:
        mock_close_limiter = MagicMock()

        async def run_lifespan() -> None:
            async with backend_main.lifespan(backend_main.app):
                pass

        with (
            patch.object(backend_main, "init_checkpointer"),
            patch.object(
                backend_main,
                "close_checkpointer",
                side_effect=RuntimeError("checkpointer shutdown error"),
            ),
            patch.object(
                backend_main,
                "close_default_login_rate_limiter",
                mock_close_limiter,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "checkpointer shutdown error"):
                asyncio.run(run_lifespan())

        mock_close_limiter.assert_called_once()


if __name__ == "__main__":
    unittest.main()
