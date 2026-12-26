"""Bounded login rate limiters (in-memory default + Redis-backed multi-worker).

Operational notes:
- `LoginRateLimiter` counters are process-local and reset on restart.
- `RedisLoginRateLimiter` shares sliding-window sorted-set counters across
  workers via atomic Lua scripts and SHA-256 hashed keys (never storing raw
  IP addresses, emails, passwords, or session tokens).
- Concurrency note: the existing `check_allowed()` -> authenticate ->
  `record_failure()` call sequence is not a single atomic reservation, so two
  concurrent requests can both pass `check_allowed()` before either failure is
  recorded. Each individual Redis operation IS atomic via Lua.
"""

from __future__ import annotations

from collections import OrderedDict, deque
import hashlib
import logging
import math
import os
import threading
import time
from typing import Any, Callable
import uuid

from backend.services.redis_service import get_redis_timeout, get_redis_url

logger = logging.getLogger(__name__)

DEFAULT_MAX_FAILED_ATTEMPTS = 5
DEFAULT_WINDOW_SECONDS = 900.0  # 15 minutes
DEFAULT_MAX_ENTRIES = 10_000
DEFAULT_REDIS_NAMESPACE = "agentos:login_rl"
DEFAULT_FAIL_CLOSED_RETRY_AFTER_S = 60
ReservationToken = tuple[str, str]


class RateLimiterUnavailableError(RuntimeError):
    """Raised when a fail-closed distributed rate limiter is unavailable."""

    def __init__(self, retry_after_s: int = DEFAULT_FAIL_CLOSED_RETRY_AFTER_S) -> None:
        super().__init__("Login rate limiter is temporarily unavailable.")
        self.retry_after_s = max(1, int(retry_after_s))


_RESERVE_ATTEMPT_LUA = """
local ip_key = KEYS[1]
local has_email = tonumber(ARGV[1]) == 1
local now_ms = tonumber(ARGV[2])
local window_ms = tonumber(ARGV[3])
local ip_limit = tonumber(ARGV[4])
local email_limit = tonumber(ARGV[5])
local member = ARGV[6]
local cutoff_ms = now_ms - window_ms

local function check_retry(key, limit)
    redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff_ms)
    local count = redis.call('ZCARD', key)
    if count >= limit then
        local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
        if #oldest >= 2 then
            local oldest_ms = tonumber(oldest[2])
            local remaining_ms = (oldest_ms + window_ms) - now_ms
            local retry_s = math.ceil(remaining_ms / 1000)
            if retry_s < 1 then retry_s = 1 end
            return retry_s
        end
        return 1
    end
    return 0
end

local ip_retry = check_retry(ip_key, ip_limit)
local email_retry = 0
if has_email then
    email_retry = check_retry(KEYS[2], email_limit)
end

local retry_after = ip_retry
if email_retry > retry_after then
    retry_after = email_retry
end
if retry_after > 0 then
    return retry_after
end

redis.call('ZADD', ip_key, now_ms, member)
redis.call('PEXPIRE', ip_key, window_ms)
if has_email then
    redis.call('ZADD', KEYS[2], now_ms, member)
    redis.call('PEXPIRE', KEYS[2], window_ms)
end
return 0
"""

_CHECK_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local cutoff_ms = now_ms - window_ms

redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff_ms)
local count = redis.call('ZCARD', key)
if count >= limit then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    if #oldest >= 2 then
        local oldest_ms = tonumber(oldest[2])
        local remaining_ms = (oldest_ms + window_ms) - now_ms
        local retry_s = math.ceil(remaining_ms / 1000)
        if retry_s < 1 then retry_s = 1 end
        return retry_s
    end
    return 1
end
return 0
"""

_RECORD_FAILURE_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local member = ARGV[3]
local cutoff_ms = now_ms - window_ms

redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff_ms)
redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
return 1
"""


class LoginRateLimiter:
    """Sliding-window per-IP and per-normalized-email failed-login limiter."""

    def __init__(
        self,
        *,
        max_ip_failures: int = DEFAULT_MAX_FAILED_ATTEMPTS,
        max_email_failures: int = DEFAULT_MAX_FAILED_ATTEMPTS,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_ip_failures = max(1, int(max_ip_failures))
        self._max_email_failures = max(1, int(max_email_failures))
        self._window_seconds = max(1.0, float(window_seconds))
        self._max_entries = max(1, int(max_entries))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._ip_failures: OrderedDict[str, deque[tuple[float, str]]] = OrderedDict()
        self._email_failures: OrderedDict[str, deque[tuple[float, str]]] = OrderedDict()

    @staticmethod
    def _normalize_key(value: str | None) -> str:
        return (value or "").strip().lower()

    def _prune_bucket(
        self,
        store: OrderedDict[str, deque[tuple[float, str]]],
        key: str,
        cutoff: float,
    ) -> deque[tuple[float, str]] | None:
        bucket = store.get(key)
        if bucket is None:
            return None
        while bucket and bucket[0][0] <= cutoff:
            bucket.popleft()
        if not bucket:
            del store[key]
            return None
        return bucket

    def _enforce_bound(
        self,
        store: OrderedDict[str, deque[tuple[float, str]]],
        cutoff: float,
    ) -> None:
        if len(store) < self._max_entries:
            return
        # First pass: drop expired keys.
        expired_keys = [
            k
            for k, bucket in store.items()
            if not bucket or bucket[-1][0] <= cutoff
        ]
        for k in expired_keys:
            del store[k]
        # Second pass: evict oldest keys if still at capacity.
        while len(store) >= self._max_entries:
            store.popitem(last=False)

    def _retry_after_for(
        self,
        bucket: deque[tuple[float, str]] | None,
        limit: int,
        now: float,
    ) -> int:
        if bucket is None or len(bucket) < limit:
            return 0
        remaining = (bucket[0][0] + self._window_seconds) - now
        return max(1, int(math.ceil(remaining)))

    def reserve_attempt(
        self,
        client_ip: str,
        email: str,
    ) -> tuple[int, ReservationToken | None]:
        """Atomically check limits and reserve one login attempt under lock."""
        now = self._clock()
        cutoff = now - self._window_seconds
        ip_key = self._normalize_key(client_ip) or "unknown"
        email_key = self._normalize_key(email)
        member = uuid.uuid4().hex

        with self._lock:
            ip_bucket = self._prune_bucket(self._ip_failures, ip_key, cutoff)
            email_bucket = (
                self._prune_bucket(self._email_failures, email_key, cutoff)
                if email_key
                else None
            )
            ip_retry = self._retry_after_for(ip_bucket, self._max_ip_failures, now)
            email_retry = self._retry_after_for(
                email_bucket, self._max_email_failures, now
            )
            retry_after = max(ip_retry, email_retry)
            if retry_after > 0:
                return retry_after, None

            self._append_failure(self._ip_failures, ip_key, now, cutoff, member)
            if email_key:
                self._append_failure(self._email_failures, email_key, now, cutoff, member)

        return 0, (f"{ip_key}\n{member}", email_key or "")

    def release_attempt(
        self,
        token: ReservationToken | None,
        *,
        succeeded: bool,
    ) -> None:
        """Settle a reserved attempt; keep on failure, remove IP entry & clear email on success."""
        if not succeeded or not isinstance(token, tuple) or len(token) != 2:
            return
        ip_token, email_key = token
        if not isinstance(ip_token, str) or "\n" not in ip_token:
            return
        ip_key, member = ip_token.rsplit("\n", 1)
        if not ip_key or not member:
            return

        with self._lock:
            bucket = self._ip_failures.get(ip_key)
            if bucket is not None:
                remaining = deque(item for item in bucket if item[1] != member)
                if remaining:
                    self._ip_failures[ip_key] = remaining
                else:
                    del self._ip_failures[ip_key]
            if isinstance(email_key, str) and email_key:
                self._email_failures.pop(email_key, None)

    def check_allowed(self, client_ip: str, email: str) -> int:
        """Return 0 if login may proceed, else Retry-After seconds (>= 1)."""
        now = self._clock()
        cutoff = now - self._window_seconds
        ip_key = self._normalize_key(client_ip) or "unknown"
        email_key = self._normalize_key(email)

        with self._lock:
            ip_bucket = self._prune_bucket(self._ip_failures, ip_key, cutoff)
            email_bucket = (
                self._prune_bucket(self._email_failures, email_key, cutoff)
                if email_key
                else None
            )
            ip_retry = self._retry_after_for(ip_bucket, self._max_ip_failures, now)
            email_retry = self._retry_after_for(
                email_bucket, self._max_email_failures, now
            )
            return max(ip_retry, email_retry)

    def record_failure(self, client_ip: str, email: str) -> None:
        """Record a failed login attempt against both IP and normalized email."""
        now = self._clock()
        cutoff = now - self._window_seconds
        ip_key = self._normalize_key(client_ip) or "unknown"
        email_key = self._normalize_key(email)
        member = uuid.uuid4().hex

        with self._lock:
            self._append_failure(self._ip_failures, ip_key, now, cutoff, member)
            if email_key:
                self._append_failure(self._email_failures, email_key, now, cutoff, member)

    def _append_failure(
        self,
        store: OrderedDict[str, deque[tuple[float, str]]],
        key: str,
        now: float,
        cutoff: float,
        member: str,
    ) -> None:
        bucket = self._prune_bucket(store, key, cutoff)
        if bucket is None:
            self._enforce_bound(store, cutoff)
            bucket = deque()
            store[key] = bucket
        bucket.append((now, member))
        store.move_to_end(key)

    def record_success(self, email: str) -> None:
        """Clear the normalized email failure counter after valid authentication."""
        email_key = self._normalize_key(email)
        if not email_key:
            return
        with self._lock:
            self._email_failures.pop(email_key, None)

    def reset(self) -> None:
        """Clear all in-memory counters (intended for isolated tests)."""
        with self._lock:
            self._ip_failures.clear()
            self._email_failures.clear()

    def stats(self) -> dict[str, int]:
        """Return bounded-state counts for inspection/testing (no PII)."""
        with self._lock:
            return {
                "ip_entries": len(self._ip_failures),
                "email_entries": len(self._email_failures),
            }


class RedisLoginRateLimiter:
    """Multi-worker Redis sorted-set login rate limiter using atomic Lua scripts.

    Keys store only SHA-256 digests under `{namespace}:ip:<hash>` and
    `{namespace}:email:<hash>` — never raw IPs, emails, passwords, or tokens.

    Concurrency limitation: each Redis check/record/reset call is atomic via
    Lua, but because `auth.py` calls `check_allowed()` and `record_failure()`
    separately, concurrent requests may both pass `check_allowed()` before
    either failure is recorded.
    """

    def __init__(
        self,
        *,
        redis_client: Any | None = None,
        redis_url: str | None = None,
        timeout_seconds: float | None = None,
        namespace: str = DEFAULT_REDIS_NAMESPACE,
        max_ip_failures: int = DEFAULT_MAX_FAILED_ATTEMPTS,
        max_email_failures: int = DEFAULT_MAX_FAILED_ATTEMPTS,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        fail_closed: bool = True,
        fail_closed_retry_after_s: int = DEFAULT_FAIL_CLOSED_RETRY_AFTER_S,
        fallback_limiter: LoginRateLimiter | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._client = redis_client
        self._redis_url = redis_url
        self._timeout_seconds = timeout_seconds
        self._namespace = (namespace or DEFAULT_REDIS_NAMESPACE).strip().rstrip(":")
        self._max_ip_failures = max(1, int(max_ip_failures))
        self._max_email_failures = max(1, int(max_email_failures))
        self._window_seconds = max(1.0, float(window_seconds))
        self._window_ms = int(self._window_seconds * 1000)
        self._fail_closed = bool(fail_closed)
        self._fail_closed_retry_after_s = max(1, int(fail_closed_retry_after_s))
        self._fallback_limiter = fallback_limiter
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._client_lock = threading.Lock()

    @staticmethod
    def _normalize_key(value: str | None) -> str:
        return (value or "").strip().lower()

    @staticmethod
    def _hash_value(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def _ip_key(self, client_ip: str) -> str:
        normalized = self._normalize_key(client_ip) or "unknown"
        return f"{self._namespace}:ip:{self._hash_value(normalized)}"

    def _email_key(self, email: str) -> str | None:
        normalized = self._normalize_key(email)
        if not normalized:
            return None
        return f"{self._namespace}:email:{self._hash_value(normalized)}"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client
            import redis  # lazy import so module import never touches network

            url = (
                self._redis_url
                if self._redis_url is not None
                else get_redis_url(load_dotenv_file=False)
            )
            timeout = (
                float(self._timeout_seconds)
                if self._timeout_seconds is not None and self._timeout_seconds > 0
                else get_redis_timeout()
            )
            self._client = redis.Redis.from_url(
                url,
                socket_connect_timeout=timeout,
                socket_timeout=timeout,
            )
            return self._client

    @staticmethod
    def _parse_retry_after(raw: Any) -> int:
        if isinstance(raw, bool):
            raise ValueError("Boolean is not a valid retry-after integer.")
        if isinstance(raw, (int, float)):
            value = int(math.ceil(float(raw)))
            return value if value >= 0 else 0
        if isinstance(raw, (bytes, str)):
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            value = int(math.ceil(float(text.strip())))
            return value if value >= 0 else 0
        raise ValueError(f"Unexpected Redis script return type: {type(raw).__name__}")

    def _log_redis_error(self, operation: str, exc: Exception) -> None:
        # Never log Redis URLs, credentials, raw IPs, emails, or exception bodies.
        logger.warning(
            "login_rate_limiter backend=redis op=%s error_type=%s fail_closed=%s",
            operation,
            type(exc).__name__,
            self._fail_closed,
        )

    def close(self) -> None:
        """Safely close the pooled Redis client if initialized."""
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def reserve_attempt(
        self,
        client_ip: str,
        email: str,
    ) -> tuple[int, ReservationToken | None]:
        """Atomically check IP+email limits and reserve one attempt via Lua."""
        now_ms = int(self._clock_ms())
        ip_key = self._ip_key(client_ip)
        email_key = self._email_key(email)
        member = f"{now_ms}:{uuid.uuid4().hex}"
        keys = [ip_key, email_key] if email_key is not None else [ip_key]
        has_email = 1 if email_key is not None else 0

        try:
            client = self._get_client()
            raw = client.eval(
                _RESERVE_ATTEMPT_LUA,
                len(keys),
                *keys,
                has_email,
                now_ms,
                self._window_ms,
                self._max_ip_failures,
                self._max_email_failures,
                member,
            )
            retry_after = self._parse_retry_after(raw)
            if retry_after > 0:
                return retry_after, None
            return 0, (f"{ip_key}\n{member}", email_key or "")
        except Exception as exc:
            self._log_redis_error("reserve_attempt", exc)
            if not self._fail_closed and self._fallback_limiter is not None:
                return self._fallback_limiter.reserve_attempt(client_ip, email)
            raise RateLimiterUnavailableError(
                retry_after_s=self._fail_closed_retry_after_s
            ) from None

    def release_attempt(
        self,
        token: ReservationToken | None,
        *,
        succeeded: bool,
    ) -> None:
        """Settle a reserved attempt; keep on failure, remove IP entry & clear email on success."""
        if not succeeded or not isinstance(token, tuple) or len(token) != 2:
            return
        ip_token, email_key = token
        if not isinstance(ip_token, str) or "\n" not in ip_token:
            return
        ip_key, member = ip_token.rsplit("\n", 1)
        if not ip_key or not member:
            return

        try:
            client = self._get_client()
            client.zrem(ip_key, member)
            if isinstance(email_key, str) and email_key:
                client.delete(email_key)
        except Exception as exc:
            self._log_redis_error("release_attempt", exc)
            if not self._fail_closed and self._fallback_limiter is not None:
                self._fallback_limiter.release_attempt(token, succeeded=succeeded)

    def check_allowed(self, client_ip: str, email: str) -> int:
        """Return 0 if login may proceed, else Retry-After seconds (>= 1)."""
        now_ms = int(self._clock_ms())
        try:
            client = self._get_client()
            raw_ip = client.eval(
                _CHECK_WINDOW_LUA,
                1,
                self._ip_key(client_ip),
                now_ms,
                self._window_ms,
                self._max_ip_failures,
            )
            ip_retry = self._parse_retry_after(raw_ip)

            email_retry = 0
            email_key = self._email_key(email)
            if email_key is not None:
                raw_email = client.eval(
                    _CHECK_WINDOW_LUA,
                    1,
                    email_key,
                    now_ms,
                    self._window_ms,
                    self._max_email_failures,
                )
                email_retry = self._parse_retry_after(raw_email)

            return max(ip_retry, email_retry)
        except Exception as exc:
            self._log_redis_error("check_allowed", exc)
            if not self._fail_closed and self._fallback_limiter is not None:
                return self._fallback_limiter.check_allowed(client_ip, email)
            return self._fail_closed_retry_after_s

    def record_failure(self, client_ip: str, email: str) -> None:
        """Atomically record a failed login attempt for IP and normalized email."""
        now_ms = int(self._clock_ms())
        member_ip = f"{now_ms}:{uuid.uuid4().hex}"
        try:
            client = self._get_client()
            client.eval(
                _RECORD_FAILURE_LUA,
                1,
                self._ip_key(client_ip),
                now_ms,
                self._window_ms,
                member_ip,
            )
            email_key = self._email_key(email)
            if email_key is not None:
                member_email = f"{now_ms}:{uuid.uuid4().hex}"
                client.eval(
                    _RECORD_FAILURE_LUA,
                    1,
                    email_key,
                    now_ms,
                    self._window_ms,
                    member_email,
                )
        except Exception as exc:
            self._log_redis_error("record_failure", exc)
            if not self._fail_closed and self._fallback_limiter is not None:
                self._fallback_limiter.record_failure(client_ip, email)

    def record_success(self, email: str) -> None:
        """Delete only the hashed email key after successful authentication."""
        email_key = self._email_key(email)
        if email_key is None:
            return
        try:
            client = self._get_client()
            client.delete(email_key)
        except Exception as exc:
            self._log_redis_error("record_success", exc)
            if not self._fail_closed and self._fallback_limiter is not None:
                self._fallback_limiter.record_success(email)


def build_login_rate_limiter(
    *,
    redis_client: Any | None = None,
) -> LoginRateLimiter | RedisLoginRateLimiter:
    """Build the configured login rate limiter (`memory` default or `redis`).

    Environment variables:
    - `LOGIN_RATE_LIMIT_BACKEND`: `memory` (default) or `redis`.
    - `LOGIN_RATE_LIMIT_NAMESPACE`: key namespace (default `agentos:login_rl`).
    - `LOGIN_RATE_LIMIT_FAIL_CLOSED`: `true` (default) or `false`. When `false`,
      explicitly falls back to an in-memory limiter if Redis is unavailable.
    """
    backend = os.getenv("LOGIN_RATE_LIMIT_BACKEND", "memory").strip().lower() or "memory"
    if backend == "memory":
        return LoginRateLimiter()
    if backend != "redis":
        raise ValueError(
            f"Unsupported LOGIN_RATE_LIMIT_BACKEND='{backend}'. Expected 'memory' or 'redis'."
        )

    namespace = os.getenv("LOGIN_RATE_LIMIT_NAMESPACE", DEFAULT_REDIS_NAMESPACE).strip()
    fail_closed_raw = os.getenv("LOGIN_RATE_LIMIT_FAIL_CLOSED", "true").strip().lower()
    fail_closed = fail_closed_raw not in {"0", "false", "no", "off"}
    fallback = None if fail_closed else LoginRateLimiter()

    return RedisLoginRateLimiter(
        redis_client=redis_client,
        namespace=namespace or DEFAULT_REDIS_NAMESPACE,
        fail_closed=fail_closed,
        fallback_limiter=fallback,
    )


_default_limiter_lock = threading.Lock()
_default_login_rate_limiter: LoginRateLimiter | RedisLoginRateLimiter | None = None


def get_login_rate_limiter() -> LoginRateLimiter | RedisLoginRateLimiter:
    """FastAPI dependency returning the lazily initialized configured limiter."""
    global _default_login_rate_limiter
    if _default_login_rate_limiter is not None:
        return _default_login_rate_limiter
    with _default_limiter_lock:
        if _default_login_rate_limiter is None:
            _default_login_rate_limiter = build_login_rate_limiter()
        return _default_login_rate_limiter


def close_default_login_rate_limiter() -> None:
    """Close and clear the cached default login rate limiter without initializing it."""
    global _default_login_rate_limiter
    with _default_limiter_lock:
        limiter = _default_login_rate_limiter
        _default_login_rate_limiter = None
    if limiter is None:
        return
    close_fn = getattr(limiter, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass
