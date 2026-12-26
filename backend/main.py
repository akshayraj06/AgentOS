"""FastAPI entry point for AgentOS – Multi-Agent Intelligence Platform."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.api.agents import router as agents_router
from backend.api.approvals import router as approvals_router
from backend.api.auth import router as auth_router
from backend.api.conversations import router as conversations_router
from backend.api.memory import router as memory_router
from backend.api.supervisor import router as supervisor_router
from backend.api.tasks import router as tasks_router
from backend.database.checkpointer import close_checkpointer, init_checkpointer
from backend.database.config import DatabaseConfigurationError
from backend.database.session import get_engine
from backend.middleware.security import validate_csrf_origin
from backend.services.auth_service import get_app_env
from backend.services.llm_service import get_provider_diagnostics
from backend.services.login_rate_limiter import close_default_login_rate_limiter
from backend.services.redis_service import check_redis_availability

APP_TITLE = "AgentOS – Multi-Agent Intelligence Platform"
APP_NAME = "AgentOS"
APP_VERSION = "0.1.0"

TAGS_METADATA = [
    {
        "name": "System",
        "description": "Root welcome endpoint and service health checks.",
    },
    {
        "name": "Agents",
        "description": "Endpoints for invoking AgentOS specialized AI agents.",
    },
    {
        "name": "Conversations",
        "description": "Persistent conversation and message storage endpoints.",
    },
    {
        "name": "Memory",
        "description": "Long-term semantic vector memory endpoints (ChromaDB).",
    },
    {
        "name": "Approvals",
        "description": "Human-in-the-loop approval request inspection and decision endpoints.",
    },
    {
        "name": "Tasks",
        "description": "Background Supervisor task submission and durable status endpoints.",
    },
    {
        "name": "Auth",
        "description": "Server-side session authentication endpoints.",
    },
]

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage durable checkpointer and login rate limiter lifecycles."""
    init_checkpointer()
    try:
        yield
    finally:
        try:
            close_checkpointer()
        finally:
            close_default_login_rate_limiter()


app = FastAPI(
    title=APP_TITLE,
    description=(
        "Backend API for AgentOS, a modular multi-agent orchestration platform "
        "built with FastAPI and LangGraph."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=TAGS_METADATA,
    lifespan=lifespan,
)

app.include_router(agents_router)
app.include_router(approvals_router)
app.include_router(auth_router)
app.include_router(supervisor_router)
app.include_router(tasks_router)
app.include_router(conversations_router)
app.include_router(memory_router)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Enforce CSRF Origin/Referer checks and apply HTTP security headers."""
    csrf_error = validate_csrf_origin(request)
    response = csrf_error if csrf_error is not None else await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.url.path.startswith("/api/auth/"):
        response.headers["Cache-Control"] = "no-store"
    # Never trust X-Forwarded-Proto or arbitrary proxy headers for HSTS.
    if get_app_env() != "development" and request.url.scheme == "https":
        response.headers["Strict-Transport-Security"] = (
            "max-age=31536000; includeSubDomains"
        )
    return response


@app.exception_handler(DatabaseConfigurationError)
async def database_configuration_error_handler(
    _request,
    exc: DatabaseConfigurationError,
) -> JSONResponse:
    """Return HTTP 503 when DATABASE_URL is missing or invalid during dependency resolution."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


@app.get("/", tags=["System"], summary="Welcome message")
async def read_root() -> dict[str, str]:
    """Return a welcome message and helpful API links."""
    return {
        "message": f"Welcome to {APP_TITLE}",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["System"], summary="Health check")
async def health_check() -> dict[str, str]:
    """Return service health status and application metadata."""
    return {
        "status": "healthy",
        "application": APP_NAME,
        "version": APP_VERSION,
    }


def _check_postgres_readiness() -> dict[str, object]:
    """Perform a lightweight read-only PostgreSQL connectivity check without exposing secrets."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1")).scalar()
        return {"available": True, "status": "available", "error_type": None}
    except Exception as exc:
        return {
            "available": False,
            "status": "unavailable",
            "error_type": type(exc).__name__,
        }


@app.get(
    "/ready",
    tags=["System"],
    summary="Readiness check (PostgreSQL and Redis)",
)
def readiness_check(response: Response) -> dict[str, object]:
    """Verify PostgreSQL and Redis connectivity without requiring auth or leaking secrets."""
    postgres = _check_postgres_readiness()
    redis_status = check_redis_availability()
    ready = bool(postgres.get("available")) and bool(redis_status.get("available"))
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ready" if ready else "unavailable",
        "application": APP_NAME,
        "version": APP_VERSION,
        "checks": {
            "postgresql": postgres,
            "redis": redis_status,
        },
    }


@app.get(
    "/health/providers",
    tags=["System"],
    summary="Read-only LLM provider diagnostics",
)
def provider_diagnostics() -> dict[str, object]:
    """Return safe configuration status and last observed failure categories."""
    return get_provider_diagnostics()
