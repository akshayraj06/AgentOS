# AgentOS – Multi-Agent Intelligence Platform

AgentOS is a modular multi-agent orchestration platform built with **FastAPI**, **LangGraph**, **PostgreSQL**, **ChromaDB**, **Redis/Celery**, and **React/Vite**. It coordinates specialized AI agents under a Supervisor workflow with web search tool calling, persistent memory, durable human-in-the-loop (HITL) approvals, background task execution, and role-based access control.

---

## Problem Statement

Single-prompt LLM scripts struggle to handle multi-step research, structured analysis, revision loops, durable background execution, and human oversight reliably. AgentOS provides an auditable, persistent architecture where multi-agent workflows can run asynchronously, pause safely at checkpoints for human approval or rejection, isolate data per authenticated user, and recover gracefully from transient LLM provider outages.

---

## Key Features

- **Multi-Agent Supervisor Orchestration (LangGraph):** Coordinates `research`, `analysis`, `writer`, and `reviewer` agents with bounded workflows and structured observability.
- **Tool Calling:** Controlled `web_search` tool execution with URL validation and tool-call limits.
- **Provider Resilience & Fallback:** Primary **Gemini** support with exponential backoff retries on transient errors (`503`/`504`) and automatic fallback (including sticky quota fallback) to **OpenRouter** (`openai` also supported when configured).
- **Persistent Memory:** PostgreSQL relational persistence (conversations, messages, tasks, approvals, users, sessions, LangGraph checkpoints) plus **ChromaDB** semantic vector memory with mandatory `owner_id` tenant isolation.
- **Human-in-the-Loop (HITL):** Durable checkpointed pause at `awaiting_approval`, authorized approve/reject decisions, and idempotent Celery-backed resume.
- **Background Task Processing:** **Redis + Celery** worker queue with atomic task claims, `task_acks_late=True`, `worker_prefetch_multiplier=1`, soft/hard time limits, and PostgreSQL as the single durable source of truth (result backend disabled).
- **Authentication, RBAC & Ownership Isolation:** Argon2id password hashing, SHA-256 hashed server-side PostgreSQL sessions (`HttpOnly`, `SameSite=Lax`, conditional `Secure` cookies), roles (`user`, `approver`, `admin`), fail-closed ownership checks (`NULL`-owner legacy records return `404`), CSRF Origin/Referer validation, HTTP security headers, and sliding-window login rate limiting (`memory` default; atomic Lua `redis` backend available).
- **React Monitoring Dashboard:** Strict TypeScript SPA with authentication, task submission, live status polling, task history, and role-aware approval controls.

---

## Architecture & Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Backend API** | Python 3.12, FastAPI, Uvicorn, Pydantic v2 |
| **Orchestration** | LangGraph + PostgreSQL Checkpointer (`langgraph-checkpoint-postgres`) |
| **LLM Providers** | Gemini (primary), OpenRouter (optional fallback), OpenAI (optional) |
| **Database & Migrations** | PostgreSQL, SQLAlchemy 2, psycopg 3, Alembic (`0006_add_owner_id_columns`) |
| **Vector Memory** | ChromaDB + `sentence-transformers` |
| **Background Jobs** | Redis + Celery (`backend.services.celery_app:celery_app`) |
| **Authentication** | `pwdlib[argon2]` + PostgreSQL server-side sessions |
| **Frontend** | React 19, Vite 6, TypeScript, Tailwind CSS, React Router, Lucide React |
| **Packaging** | Docker (`Dockerfile.backend`, `frontend/Dockerfile`, `docker-compose.yml`) |

```text
React/Vite SPA ──► FastAPI (/api/*, /health, /ready) ──► PostgreSQL (source of truth + checkpoints)
                           │                                       ▲
                           ├──► ChromaDB (tenant-isolated memory)  │
                           └──► Redis Broker ──► Celery Worker ────┘
                                                     └──► Supervisor / Agents / LLM Providers
```

---

## Project Structure

```text
AgentOS/
├── alembic/                 # Alembic database migrations (0001 → 0006)
├── backend/
│   ├── agents/              # Supervisor, Research, Analysis, Writer, Reviewer
│   ├── api/                 # FastAPI routers (auth, agents, tasks, approvals, conversations, memory, supervisor)
│   ├── database/            # SQLAlchemy engine/session, config, LangGraph checkpointer
│   ├── memory/              # ChromaDB config, embeddings, tenant-isolated memory service
│   ├── middleware/          # Fail-closed CSRF Origin/Referer validation
│   ├── models/              # ORM & Pydantic request/response schemas
│   ├── services/            # Auth, approvals, tasks, conversations, LLM, Redis, Celery, rate limiter
│   ├── tasks/               # Celery background task wrappers
│   └── tools/               # Web search tool with URL validation
├── frontend/                # React + Vite + TypeScript dashboard + Vitest tests + Nginx Dockerfile
├── scripts/                 # Operational CLIs (create_user, cleanup_sessions, manage_background_tasks, setup_checkpoints)
├── tests/                   # Backend offline unit & integration test suites
├── Dockerfile.backend       # Production-oriented backend/worker container image
├── docker-compose.yml       # Isolated multi-service deployment template
├── DEPLOYMENT.md            # Deployment, security, backup, and operational guide
└── .env.example             # Environment variable template (placeholders only)
```

---

## Local Setup

### 1. Backend Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in your local database URL, Redis URL, and LLM provider keys inside `.env` (**never commit `.env`**).

### 2. Database Migrations & Checkpoints

```powershell
alembic upgrade head
python scripts/setup_checkpoints.py --dry-run
python scripts/setup_checkpoints.py --apply
```

### 3. Provision a Local User Account

Use the interactive CLI (prompts privately via `getpass`):

```powershell
python scripts/create_user.py --email alice@example.com --role user
python scripts/create_user.py --email approver@example.com --role approver
```

### 4. Start Services (Local Development)

- **FastAPI:**
  ```powershell
  $env:APP_ENV="development"
  uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
- **Celery Worker (Windows uses `--pool=solo`):**
  ```powershell
  $env:APP_ENV="development"
  celery -A backend.services.celery_app:celery_app worker --pool=solo --loglevel=info
  ```
- **Frontend:**
  ```powershell
  cd frontend
  npm ci
  npm run dev
  ```

---

## Testing

- **Backend offline suite (Python `unittest`):**
  ```powershell
  # Excludes tests/test_hitl_postgres_restart.py which requires a live PostgreSQL instance
  $mods = Get-ChildItem -Path tests -Filter "test_*.py" | Where-Object { $_.BaseName -ne "test_hitl_postgres_restart" } | Sort-Object BaseName | ForEach-Object { "tests.$($_.BaseName)" }
  .\.venv\Scripts\python.exe -m unittest $mods
  ```
- **Frontend tests, typecheck & build:**
  ```powershell
  cd frontend
  npm test -- --run
  npm run typecheck
  npm run build
  ```

---

## Operational CLIs

- `scripts/create_user.py` — Interactive Argon2id user provisioning (`user`, `approver`, `admin` with explicit confirmation).
- `scripts/cleanup_sessions.py` — Default read-only dry-run; `--apply` deletes expired/revoked sessions.
- `scripts/manage_background_tasks.py` — Read-only task inspection and `--dry-run-recover` stale-task scanner (redacts queries/outputs).

---

## Deployment Overview

See [DEPLOYMENT.md](DEPLOYMENT.md) for full production configuration, security headers, CSRF rules, Redis login rate limiting, liveness/readiness probes (`GET /health`, `GET /ready`), backup/restore commands, and isolated Docker Compose instructions (`docker-compose.yml`).

---

## Security Notes

- Keep `APP_ENV=production` in production so session cookies are marked `Secure=True` and `AUTH_DEV_BYPASS` is strictly forbidden.
- Never commit `.env`, database dumps, `data/`, `backups/`, logs, or private credentials.
- Set `LOGIN_RATE_LIMIT_BACKEND=redis` and `LOGIN_RATE_LIMIT_FAIL_CLOSED=true` for multi-worker deployments.
- Client-supplied `owner_id`, `user_id`, and `decided_by` fields are never trusted.

---

## Screenshots

*(Screenshots will be added here.)*
