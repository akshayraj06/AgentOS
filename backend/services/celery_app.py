"""Lazy Celery application configuration for AgentOS (Phase 9.2 foundation).

Design notes:
- Broker: Redis (`REDIS_URL`), defaulting to `redis://localhost:6379/0`.
- Result backend: intentionally omitted (`task_ignore_result=True`) because
  PostgreSQL is the durable source of truth for task status and outputs.
- Safe import: creating the Celery app does NOT open a Redis connection.
- No task functions or workers are defined in Phase 9.2.
"""

from __future__ import annotations

from celery import Celery

from backend.services.redis_service import get_redis_url

CELERY_APP_NAME = "agentos"
TASK_SOFT_TIME_LIMIT_S = 270
TASK_HARD_TIME_LIMIT_S = 300


def create_celery_app(broker_url: str | None = None) -> Celery:
    """Create and configure the AgentOS Celery application lazily."""
    resolved_broker = (
        broker_url
        if broker_url is not None
        else get_redis_url(load_dotenv_file=False)
    )
    app = Celery(
        CELERY_APP_NAME,
        broker=resolved_broker,
        backend=None,
        include=["backend.tasks.supervisor_tasks"],
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        task_ignore_result=True,
        task_track_started=True,
        worker_prefetch_multiplier=1,
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        broker_connection_retry_on_startup=True,
        task_soft_time_limit=TASK_SOFT_TIME_LIMIT_S,
        task_time_limit=TASK_HARD_TIME_LIMIT_S,
    )
    return app


celery_app = create_celery_app()
