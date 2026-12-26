<div align="center">

<img src="docs/media/assets/hero/agentos-hero-3d.jpg" alt="AgentOS 3D Multi-Agent Neural Core" width="100%" />

# AgentOS

### Multi-Agent Intelligence &amp; Orchestration Platform

*Coordinated LangGraph agents · Durable PostgreSQL checkpoints · Redis &amp; Celery workers · Human-in-the-Loop approvals · Fail-closed security*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3b82f6?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-06b6d4?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-8b5cf6?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![React 19](https://img.shields.io/badge/React-19-38bdf8?style=for-the-badge&logo=react&logoColor=white)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17%20%2F%2018-1d4ed8?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Redis](https://img.shields.io/badge/Redis-7-dc2626?style=for-the-badge&logo=redis&logoColor=white)](https://redis.io/)
[![Celery](https://img.shields.io/badge/Celery-5.7-37814A?style=for-the-badge&logo=celery&logoColor=white)](https://docs.celeryq.dev/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[Developer Overview PDF](docs/AgentOS_Developer_Overview.pdf) · [Architecture](#-high-level-system-architecture) · [Agents](#-multi-agent-workflow) · [HITL](#-human-in-the-loop-approval-workflow) · [Security](#-authentication--security-architecture) · [Quick Start](#-installation--local-setup) · [Deployment](DEPLOYMENT.md)

</div>

> **New here?** Read the 6-page **[AgentOS Developer Overview (PDF)](docs/AgentOS_Developer_Overview.pdf)** for a concise visual guide to architecture, APIs, security, local setup, testing, and Docker deployment.

---

## Project Overview

**AgentOS** is a modular, production-oriented multi-agent AI orchestration platform built with **FastAPI**, **LangGraph**, **PostgreSQL**, **ChromaDB**, **Redis/Celery**, and **React/Vite**. It coordinates specialized AI agents under a central Supervisor workflow, executes long-running jobs asynchronously, persists durable checkpoints for human-in-the-loop (HITL) approvals, and enforces strict multi-user security and tenant isolation.

## Problem Statement

Single-prompt LLM scripts struggle when real workflows require multi-step research, structured synthesis, revision loops, retries across provider outages, durable audit trails, and human oversight. AgentOS separates **orchestration**, **memory**, **background execution**, **human approval**, and **security** into clean, testable layers.

---

## Key Capabilities

| Capability | Status | Details |
| :--- | :---: | :--- |
| **Multi-Agent Supervisor (LangGraph)** | Implemented | `research`, `analysis`, `writer`, and `reviewer` agents under a 240s deadline |
| **Provider Resilience & Fallback** | Implemented | Gemini primary with backoff retries (`503`/`504`) + sticky `openrouter/free` fallback (`429`) |
| **Bounded Tool Calling** | Implemented | `web_search` tool with URL validation and turn/call limits |
| **Dual-Layer Persistent Memory** | Implemented | PostgreSQL relational state/checkpoints + `owner_id`-isolated ChromaDB vectors |
| **Background Task Execution** | Implemented | Redis + Celery with atomic DB claims, late acks, and disabled result backend |
| **Human-in-the-Loop (HITL)** | Verified | Checkpointed pause, authorized approve/resume and reject/stop (live-verified) |
| **Auth, RBAC & Security Hardening** | Implemented | Argon2id, SHA-256 hashed sessions, CSRF, headers, rate limiting (`memory` / `redis`) |
| **React Monitoring Dashboard** | Implemented | Auth, task submission, StrictMode-safe polling, task details, role-aware approvals |
| **Docker Compose Packaging** | Local-Verified | Isolated 5-service stack built & runtime-verified locally (cloud hosting pending) |

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, Vite 6, TypeScript (strict), Tailwind CSS, React Router, Lucide React, Vitest |
| **Backend API** | Python 3.12, FastAPI, Uvicorn, Pydantic v2 |
| **Orchestration** | LangGraph + `langgraph-checkpoint-postgres` |
| **AI Providers** | Gemini (primary), OpenRouter (optional fallback), OpenAI (optional) |
| **Persistence** | PostgreSQL (`SQLAlchemy 2`, `psycopg 3`, `Alembic`), ChromaDB (`sentence-transformers`) |
| **Background Queue** | Redis + Celery (`backend.services.celery_app:celery_app`) |
| **Security** | `pwdlib[argon2]`, SHA-256 server-side sessions, CSRF middleware, sliding-window rate limiter |
| **Deployment** | Docker (`Dockerfile.backend`, multi-stage Nginx `frontend/Dockerfile`, `docker-compose.yml`) |

---

## High-Level System Architecture

```mermaid
flowchart LR
    U[Browser / React SPA] -->|Same-Origin Cookies| N[Nginx / Vite Proxy]
    N -->|/api, /health, /ready| F[FastAPI Backend]
    F -->|Source of Truth| P[(PostgreSQL + Checkpoints)]
    F -->|owner_id filtered| C[(ChromaDB Vectors)]
    F -->|HTTP 202 + JSON IDs| R[(Redis Broker)]
    R --> W[Celery Worker]
    W -->|Atomic DB Claim| P
    W --> S[LangGraph Supervisor]
    S --> L[Gemini / OpenRouter]
    S --> C
```

---

## Multi-Agent Workflow

<p align="center">
  <img src="docs/media/assets/agents/multi-agent-orchestration.svg" alt="AgentOS Multi-Agent Orchestration Diagram" width="100%" />
</p>

### Agent Roles

- **Supervisor Agent (`supervisor_agent.py`):** Coordinates state transitions, enforces the 240s workflow deadline, triggers memory retrieval/save, and pauses at durable HITL checkpoints when `require_approval=true`.
- **Research Agent (`research_agent.py`):** Gathers grounded context using bounded `web_search` tool calls with strict URL validation.
- **Analysis Agent (`analysis_agent.py`):** Distills patterns, trade-offs, and key findings from research output.
- **Writer Agent (`writer_agent.py`):** Produces structured, readable reports and summaries.
- **Reviewer Agent (`reviewer_agent.py`):** Evaluates quality, completeness, and approval readiness before completion or HITL pause.

---

## Tool Calling & Persistent Memory

<p align="center">
  <img src="docs/media/assets/memory/memory-architecture.svg" alt="AgentOS Persistent Memory Architecture" width="100%" />
</p>

- **Controlled Tool Calling:** `backend/tools/web_search.py` validates source URLs and enforces strict turn and tool-call caps inside the Research Agent.
- **PostgreSQL Persistence:** Authoritative storage for `users`, `user_sessions`, `conversations`, `messages`, `agent_tasks`, `approval_requests`, and LangGraph checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`).
- **ChromaDB Vector Memory:** Persists semantic memories under `CHROMA_PERSIST_DIRECTORY` with mandatory `owner_id` metadata filters to prevent cross-tenant leakage.

---

## Background Execution Architecture

<p align="center">
  <img src="docs/media/assets/background-tasks/background-execution.svg" alt="AgentOS Background Execution Pipeline" width="100%" />
</p>

- **Result backend intentionally disabled:** PostgreSQL is the sole durable source of truth (`task_ignore_result=True`).
- **Reliability settings:** `task_acks_late=True`, `task_reject_on_worker_lost=True`, `worker_prefetch_multiplier=1`, `soft_time_limit=270s`, `time_limit=300s`, `autoretry_for=()`.
- **Registered tasks:** `agentos.tasks.run_supervisor_task` and `agentos.tasks.resume_supervisor_task`.
- **Duplicate protection:** Atomic SQL claims (`claim_queued_task` / `claim_awaiting_task`) run before any LLM invocation.

---

## Human-in-the-Loop Approval Workflow

<p align="center">
  <img src="docs/media/assets/hitl/hitl-workflow.svg" alt="AgentOS HITL Approval Workflow" width="100%" />
</p>

1. Submit a task with `require_approval: true`.
2. Supervisor writes a LangGraph checkpoint and pauses at `awaiting_approval`.
3. An authorized `approver` or `admin` owning the task submits `POST /api/tasks/{task_id}/decision`.
4. **Reject:** Marks both records `rejected` immediately with `decision_note`; zero Celery resume tasks queued.
5. **Approve:** Commits decision and enqueues `resume_supervisor_task` (HTTP `202`). If Redis publishing fails, `POST /api/tasks/{task_id}/resume` supports safe, idempotent recovery.

---

## Authentication & Security Architecture

<p align="center">
  <img src="docs/media/assets/security/auth-security-architecture.svg" alt="AgentOS Security Architecture" width="100%" />
</p>

- **Argon2id passwords** + **SHA-256 hashed server-side sessions** (`agentos_session` cookie: `HttpOnly`, `SameSite=Lax`, conditional `Secure`).
- **CSRF protection:** Strict `Origin` / `Referer` validation on unsafe cookie-authenticated requests.
- **Security headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Cache-Control: no-store` on `/api/auth/`, and conditional HSTS on HTTPS outside development.
- **Rate limiting:** 5 failed logins / 15 min per IP and per normalized email (`memory` default; atomic Lua `redis` backend fails closed with HTTP `503`).
- **Ownership isolation:** Strict `owner_id` enforcement across tasks, approvals, conversations, and ChromaDB. Historical `NULL`-owner records fail closed with HTTP `404`.

---

## Frontend Interface & Backend API

- **Frontend Pages (`frontend/src/pages/`):** `LoginPage`, `DashboardPage`, `RunAgentPage`, `TasksPage`, `TaskDetailPage`, `ApprovalsPage`, `HistoryPage`, `SettingsPage`, `NotFoundPage`.
- **Key Backend Routers (`backend/api/`):**
  - System: `GET /`, `GET /health`, `GET /ready`, `GET /health/providers`
  - Auth: `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`
  - Tasks: `POST /api/tasks/supervisor`, `GET /api/tasks`, `GET /api/tasks/{task_id}`, `POST /api/tasks/{task_id}/decision`, `POST /api/tasks/{task_id}/resume`
  - Approvals, Agents, Conversations, Memory, Supervisor routers (all protected)
- **Interactive OpenAPI Docs:** Available locally at `http://127.0.0.1:8000/docs` and `/redoc`.

---

## Database Structure & Migrations

Managed by **Alembic** (`alembic/versions/`):
`0001_initial_schema` → `0002_approval_requests` → `0003_task_execution_metadata` → `0004_users_and_sessions` → `0005_user_role` → **`0006_add_owner_id_columns` (head)**.

---

## Docker Deployment Architecture

<div align="center">
  <img src="docs/media/assets/architecture/agentos-docker-3d.jpg" alt="AgentOS 3D Docker Architecture" width="90%" />
</div>

<p align="center">
  <img src="docs/media/assets/architecture/docker-deployment.svg" alt="AgentOS Docker Compose Network Diagram" width="100%" />
</p>

See [DEPLOYMENT.md](DEPLOYMENT.md) for isolated Compose commands, environment variables, health checks, backups, and troubleshooting.

---

## Installation & Local Setup

### 1. Clone & Configure Environment

```powershell
git clone https://github.com/akshayraj06/AgentOS.git
cd AgentOS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in `.env` with your local `DATABASE_URL`, `REDIS_URL`, and LLM provider keys (**never commit `.env`**).

### 2. Run Migrations & Checkpoint Setup

```powershell
alembic upgrade head
python scripts/setup_checkpoints.py --dry-run
python scripts/setup_checkpoints.py --apply
```

### 3. Provision a Local User

```powershell
python scripts/create_user.py --email user@example.com --role user
python scripts/create_user.py --email approver@example.com --role approver
```

### 4. Start Backend, Celery Worker & Frontend

```powershell
# Terminal 1 — FastAPI
$env:APP_ENV="development"
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Celery Worker (use --pool=solo on Windows)
$env:APP_ENV="development"
celery -A backend.services.celery_app:celery_app worker --pool=solo --loglevel=info

# Terminal 3 — Frontend
cd frontend
npm ci
npm run dev
```

### 5. Run Tests

```powershell
# Backend offline suite (excludes live-DB test_hitl_postgres_restart.py)
$mods = Get-ChildItem -Path tests -Filter "test_*.py" | Where-Object { $_.BaseName -ne "test_hitl_postgres_restart" } | Sort-Object BaseName | ForEach-Object { "tests.$($_.BaseName)" }
.\.venv\Scripts\python.exe -m unittest $mods

# Frontend Vitest + TypeScript check + production build
cd frontend
npm test -- --run
npm run typecheck
npm run build
```

---

## Project Directory Structure

```text
AgentOS/
├── alembic/                 # Database migrations (0001 → 0006)
├── backend/                 # FastAPI, agents, database, memory, middleware, models, services, tasks, tools
├── docs/
│   ├── architecture/        # Deep-dive technical architecture docs
│   └── media/               # 3D visuals, animated SVGs, video script, storyboard & subtitles
├── frontend/                # React + Vite + TypeScript dashboard, Vitest tests, Nginx Dockerfile
├── scripts/                 # Operational CLIs (create_user, cleanup_sessions, manage_background_tasks)
├── tests/                   # 48 backend test modules (334 offline tests passing)
├── Dockerfile.backend       # Production-oriented backend & worker image
├── docker-compose.yml       # Isolated 5-service deployment template
├── DEPLOYMENT.md            # Production deployment & operations guide
└── .env.example             # Safe environment template (placeholders only)
```

---

## Screenshots

*(Real UI screenshots can be added under `docs/media/assets/screenshots/`.)*

---

## Known Limitations & Production-Readiness Notes

- Cloud hosting, public domain, and TLS/HTTPS termination have **not** been deployed yet.
- Backend Docker image is currently large (`~10.7 GB` with CUDA PyTorch wheels); switching to CPU-only PyTorch wheels is recommended before pushing to registries.
- No automated stale-task `--execute` recovery yet (deferred until worker heartbeat/lease & outbox columns are added).
- Session cleanup (`scripts/cleanup_sessions.py --apply`) requires an external cron/scheduler.
- No automated Playwright/browser E2E test suite yet.

---

## Future Improvements

- CPU-only PyTorch Dockerfile optimization for fast CI/CD builds and smaller images.
- Heartbeat/lease-based automatic stale-task recovery.
- Automated Playwright E2E suite covering login, task submission, and HITL flows.
- Cloud deployment with HTTPS, managed PostgreSQL/Redis, and Redis-backed multi-worker rate limiting.
- Conversation and semantic memory browsing pages in the React dashboard.

---

## Contributing

1. Fork the repository and create a feature branch from `main`.
2. Keep changes focused and covered by offline unit tests (`unittest` for backend, `vitest` for frontend).
3. Never commit `.env`, credentials, database dumps, `data/`, or `backups/`.
4. Open a pull request describing the change and verification results.

---

## License & Credits

- **License:** No license file is currently present in this repository.
- **Author:** Maintained by [`akshayraj06`](https://github.com/akshayraj06).
