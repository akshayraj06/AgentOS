# Background Tasks Architecture (Redis + Celery)

## Overview
- **Redis** acts solely as the **Celery message broker** (`REDIS_URL`, default `redis://localhost:6379/0`).
- **PostgreSQL** remains the durable **source of truth** for task status, outputs, HITL approvals, and LangGraph checkpoints (`task_ignore_result=True`; no Redis result backend).
- **Docker and Redis are not required** to run the existing synchronous FastAPI application, Supervisor workflow, HITL endpoints, or `/health`.

## Windows Development Note
Celery's default `prefork` pool is not supported on Windows. During later live worker testing on Windows, start Celery with:

```powershell
.\.venv\Scripts\celery.exe -A backend.services.celery_app:celery_app worker --pool=solo --loglevel=info
```

## Phase Status
- **Phase 9.2 (Foundation):** Dependencies, Redis configuration/availability helper, and lazy Celery app configuration only. Background task functions, task submission APIs, and worker execution are not implemented yet.
