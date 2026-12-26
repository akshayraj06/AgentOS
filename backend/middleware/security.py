"""Fail-closed Origin/Referer CSRF validation for cookie-authenticated unsafe requests.

Security guarantees:
- Validates POST, PUT, PATCH, and DELETE requests carrying the session cookie.
- Parses and compares exact (scheme, hostname, effective_port) tuples.
- Rejects wildcard origins, `null` origins, malformed headers, and missing
  Origin/Referer on cookie-authenticated unsafe requests with HTTP 403.
- Never trusts X-Forwarded-Host, X-Forwarded-Proto, or arbitrary proxy headers.
- Never logs cookies, session tokens, or sensitive request headers.
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

from fastapi import Request, status
from fastapi.responses import JSONResponse

from backend.services.auth_service import SESSION_COOKIE_NAME, get_app_env

UNSAFE_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}
_DEV_VITE_ORIGINS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("http", "127.0.0.1", 5173),
        ("http", "localhost", 5173),
    }
)

ParsedOrigin = tuple[str, str, int]


def parse_origin(raw_value: str | None) -> ParsedOrigin | None:
    """Parse an Origin or Referer URL into `(scheme, hostname, effective_port)`.

    Returns `None` for missing, `null`, wildcard, non-HTTP(S), or malformed values.
    """
    if not raw_value:
        return None
    cleaned = raw_value.strip()
    if not cleaned or cleaned.lower() == "null" or "*" in cleaned:
        return None

    try:
        parts = urlsplit(cleaned)
    except ValueError:
        return None

    scheme = (parts.scheme or "").lower()
    if scheme not in _DEFAULT_PORTS:
        return None

    hostname = (parts.hostname or "").lower()
    if not hostname:
        return None

    try:
        port = parts.port if parts.port is not None else _DEFAULT_PORTS[scheme]
    except ValueError:
        return None

    return (scheme, hostname, int(port))


def get_trusted_origins(request: Request) -> set[ParsedOrigin]:
    """Build the set of trusted origins for the incoming request.

    Includes:
    1. Request's own same-origin derived strictly from `request.url.scheme`
       and the `Host` header (never X-Forwarded-Host / X-Forwarded-Proto).
    2. Explicit origins listed in `ALLOWED_ORIGINS` (comma-separated, no wildcards).
    3. Local Vite dev-proxy origins strictly when `APP_ENV == 'development'`.
    """
    trusted: set[ParsedOrigin] = set()

    scheme = (request.url.scheme or "").lower()
    host = (request.headers.get("host") or "").strip()
    if scheme in _DEFAULT_PORTS and host:
        same_origin = parse_origin(f"{scheme}://{host}")
        if same_origin is not None:
            trusted.add(same_origin)

    raw_allowed = os.getenv("ALLOWED_ORIGINS", "")
    for item in raw_allowed.split(","):
        parsed = parse_origin(item)
        if parsed is not None:
            trusted.add(parsed)

    if get_app_env() == "development":
        trusted.update(_DEV_VITE_ORIGINS)

    return trusted


def validate_csrf_origin(request: Request) -> JSONResponse | None:
    """Return a 403 JSONResponse if CSRF validation fails, else None."""
    if request.method.upper() not in UNSAFE_METHODS:
        return None

    # Enforce only on requests presenting the session cookie; unauthenticated
    # requests (including login) pass through to endpoint authentication.
    if not request.cookies.get(SESSION_COOKIE_NAME):
        return None

    trusted = get_trusted_origins(request)
    origin_header = request.headers.get("origin")
    referer_header = request.headers.get("referer")

    if origin_header is not None:
        candidate = parse_origin(origin_header)
        if candidate is None or candidate not in trusted:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": "CSRF validation failed: untrusted request origin."},
            )
        return None

    if referer_header is not None:
        candidate = parse_origin(referer_header)
        if candidate is None or candidate not in trusted:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": "CSRF validation failed: untrusted request referer."},
            )
        return None

    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={"detail": "CSRF validation failed: missing Origin or Referer header."},
    )
