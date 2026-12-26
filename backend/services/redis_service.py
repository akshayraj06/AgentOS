"""Safe Redis configuration and connectivity helper for AgentOS.

Important safety guarantees:
- Never connects to Redis during module import.
- Never prints, logs, or includes full Redis URLs, passwords, or raw
  connection exceptions in returned dictionaries or raised errors.
- Always uses short connection/socket timeouts and closes created clients.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_REDIS_TIMEOUT_S = 2.0
_ALLOWED_REDIS_SCHEMES = ("redis://", "rediss://", "unix://")


class RedisConfigurationError(RuntimeError):
    """Raised when REDIS_URL uses an unsupported or malformed scheme."""


def get_redis_url(*, load_dotenv_file: bool = True) -> str:
    """Read REDIS_URL from the environment with a safe local default.

    Validates the URL scheme without exposing credentials or the full URL.
    """
    if load_dotenv_file:
        load_dotenv(override=False)

    raw_url = os.getenv("REDIS_URL", "").strip()
    if not raw_url:
        return DEFAULT_REDIS_URL

    if not any(raw_url.startswith(scheme) for scheme in _ALLOWED_REDIS_SCHEMES):
        raise RedisConfigurationError(
            "REDIS_URL must start with redis://, rediss://, or unix://."
        )
    return raw_url


def get_redis_timeout() -> float:
    """Return configurable Redis socket/connect timeout in seconds."""
    raw = os.getenv("REDIS_CONNECT_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_REDIS_TIMEOUT_S
    try:
        value = float(raw)
        return value if value > 0 else DEFAULT_REDIS_TIMEOUT_S
    except ValueError:
        return DEFAULT_REDIS_TIMEOUT_S


def check_redis_availability(
    *,
    redis_url: str | None = None,
    timeout: float | None = None,
    client_factory: Any | None = None,
) -> dict[str, Any]:
    """Check whether Redis is reachable using a short timeout.

    Always returns a safe status dictionary without exposing URLs or secrets,
    and always closes the temporary client if one was created.
    """
    resolved_timeout = (
        float(timeout) if timeout is not None and timeout > 0 else get_redis_timeout()
    )
    try:
        resolved_url = (
            redis_url
            if redis_url is not None
            else get_redis_url(load_dotenv_file=False)
        )
        if not any(resolved_url.startswith(scheme) for scheme in _ALLOWED_REDIS_SCHEMES):
            raise RedisConfigurationError(
                "REDIS_URL must start with redis://, rediss://, or unix://."
            )
    except RedisConfigurationError:
        return {
            "available": False,
            "status": "unavailable",
            "error_type": "RedisConfigurationError",
        }

    if client_factory is None:
        import redis  # lazy import so module import never touches network/state

        def _default_factory(url: str, *, socket_connect_timeout: float, socket_timeout: float):
            return redis.Redis.from_url(
                url,
                socket_connect_timeout=socket_connect_timeout,
                socket_timeout=socket_timeout,
            )

        client_factory = _default_factory

    client: Any | None = None
    try:
        client = client_factory(
            resolved_url,
            socket_connect_timeout=resolved_timeout,
            socket_timeout=resolved_timeout,
        )
        pong = bool(client.ping())
        return {
            "available": pong,
            "status": "available" if pong else "unavailable",
            "error_type": None if pong else "PingFailed",
        }
    except Exception as exc:
        logger.debug("redis availability check failed error_type=%s", type(exc).__name__)
        return {
            "available": False,
            "status": "unavailable",
            "error_type": type(exc).__name__,
        }
    finally:
        if client is not None:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
