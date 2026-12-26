# AgentOS Production Deployment Guide

This guide documents how to deploy, configure, back up, maintain, and troubleshoot **AgentOS** safely.

> **Important:** Commands using placeholders such as `<PUBLIC_ORIGIN>`, `<PROXY_IP>`, `<DATABASE_URL>`, `<REDIS_URL>`, `<BACKUP_DESTINATION>`, `<BACKUP_RETENTION_POLICY>`, and `<SESSION_CLEANUP_SCHEDULE>` must be filled in by the operator. Never commit real credentials or `.env` files to version control.

---

## 1. Architecture Overview

| Component | Technology | Role | Default Local Bind |
| :--- | :--- | :--- | :--- |
| **Frontend** | React 19, Vite 6, TypeScript, Tailwind CSS | Static SPA (`frontend/dist/`) served behind a same-origin reverse proxy in production | `127.0.0.1:5173` (dev only) |
| **Backend API** | FastAPI (`backend.main:app`) | Auth, RBAC, ownership checks, REST APIs, LangGraph orchestration | `127.0.0.1:8000` |
| **Database** | PostgreSQL (verified local `18.7`) + Alembic | Authoritative store for users, sessions, conversations, messages, tasks, approvals, and LangGraph checkpoints | `127.0.0.1:5432` |
| **Broker** | Redis | Celery message broker and optional multi-worker login rate-limiter store | `127.0.0.1:6379` |
| **Worker** | Celery (`backend.services.celery_app:celery_app`) | Executes `agentos.tasks.run_supervisor_task` and `agentos.tasks.resume_supervisor_task` | Queue: `celery` |
| **Vector Store** | ChromaDB | Persistent semantic memory (`CHROMA_PERSIST_DIRECTORY`), tenant-isolated via `owner_id` metadata | Local directory (`./data/chroma_db`) |
| **LLM Providers** | Gemini (primary), optional OpenRouter / OpenAI | Configured server-side only; never exposed to the browser | Outbound HTTPS |

Celery result backend is intentionally disabled (`backend=None`, `task_ignore_result=True`); **PostgreSQL is the sole durable source of truth** for task state and outputs.

---

## 2. Prerequisites

### Verified Application Requirements
- Python environment with dependencies installed (`pip check` passes; `redis` Python package `8.2.1` verified locally).
- Node.js and `npm` for building the frontend (`frontend/package.json`).
- PostgreSQL database reachable via `DATABASE_URL`.
- Redis server reachable via `REDIS_URL` (required for Celery background tasks and recommended for multi-worker login rate limiting).
- Writable persistent disk directory for ChromaDB (`CHROMA_PERSIST_DIRECTORY`).

### Recommended Production Choices (Operator-Provided)
- Linux host or container orchestrator running separate FastAPI, Celery worker, PostgreSQL, and Redis processes.
- TLS-terminating reverse proxy (e.g., Nginx or Caddy) serving `frontend/dist/` and proxying `/api` and `/health` to FastAPI on the same origin (`<PUBLIC_ORIGIN>`).
- Automated off-host backups (`<BACKUP_DESTINATION>`) with a documented retention policy (`<BACKUP_RETENTION_POLICY>`).

---

## 3. Environment Configuration

Copy `.env.example` to `.env` for local development or supply variables through your production secret manager. **Never commit `.env`.**

> **Critical:** `backend/services/auth_service.py:get_app_env()` reads `os.getenv("APP_ENV")` directly **without** loading `.env`. Always export `APP_ENV=production` in the **process environment** of FastAPI (and `APP_ENV=development` explicitly in the local shell for plain HTTP development).

### Core & Security

| Variable | Default (Verified) | Production Requirement |
| :--- | :--- | :--- |
| `APP_ENV` | `production` (fail-closed default if unset) | Set `APP_ENV=production` in process env |
| `APP_NAME` | `AgentOS` | Optional display name |
| `APP_HOST` | `127.0.0.1` | Bind behind reverse proxy |
| `APP_PORT` | `8000` | Internal API port |
| `AUTH_DEV_BYPASS` | `false` | **Must remain `false`** (enabling outside `development` raises `AuthConfigurationError`) |
| `SESSION_TTL_HOURS` | `24.0` | Positive number of hours |
| `ALLOWED_ORIGINS` | *(empty — same-origin only)* | Comma-separated exact origins, e.g. `<PUBLIC_ORIGIN>` (no wildcards `*`) |

### Login Rate Limiting

| Variable | Default (Verified) | Production Requirement |
| :--- | :--- | :--- |
| `LOGIN_RATE_LIMIT_BACKEND` | `memory` | Set to `redis` for multi-worker deployments |
| `LOGIN_RATE_LIMIT_NAMESPACE` | `agentos:login_rl` | Optional key prefix |
| `LOGIN_RATE_LIMIT_FAIL_CLOSED` | `true` | Keep `true` so Redis outages do not silently bypass limiting |

### Databases, Broker & Vector Store

| Variable | Default (Verified) | Notes |
| :--- | :--- | :--- |
| `DATABASE_URL` | *(required)* | Operator-supplied `<DATABASE_URL>` (`postgresql+psycopg://...`) |
| `REDIS_URL` | `redis://localhost:6379/0` | Operator-supplied `<REDIS_URL>` (`redis://`, `rediss://`, or `unix://`) |
| `REDIS_CONNECT_TIMEOUT` | `2.0` | Socket/connect timeout in seconds |
| `CHROMA_PERSIST_DIRECTORY` | `./data/chroma_db` | Persistent volume path for vector memory |

### LLM Providers & Resilience

| Variable | Default (Verified) | Notes |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `gemini` | Primary provider |
| `GOOGLE_API_KEY` | *(empty)* | Required when using Gemini |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Configured Gemini model |
| `GEMINI_FALLBACK_MODEL` | *(empty)* | Optional verified fallback model |
| `OPENROUTER_ENABLED` | `false` | Enable only with verified key & model |
| `OPENROUTER_API_KEY` | *(empty)* | Server-side secret only |
| `OPENROUTER_MODEL` | *(empty)* | Required if OpenRouter enabled |
| `OPENAI_API_KEY` | *(empty)* | Server-side secret only |
| `OPENAI_MODEL` | `gpt-4o-mini` | Configured OpenAI model |
| `LLM_REQUEST_TIMEOUT` | `30` | Per-attempt timeout (seconds) |
| `LLM_MAX_RETRIES` | `2` | Transient retry count |
| `LLM_MAX_TOTAL_RETRY_TIME` | `90` | Retry wall-clock budget (seconds) |
| `LLM_RETRY_BASE_DELAY` | `1` | Exponential backoff base delay (seconds) |
| `SUPERVISOR_WORKFLOW_TIMEOUT` | `240` | Overall workflow deadline (seconds) |
| `APPROVAL_TTL_HOURS` | `24.0` | Pending approval expiration TTL (hours) |

---

## 4. Production Security

1. **Authentication & Cookies:**
   - Server-side sessions stored in PostgreSQL `user_sessions` as **SHA-256 token hashes** only.
   - Passwords hashed with **Argon2id** (`pwdlib[argon2]`).
   - Cookie `agentos_session` is set with `HttpOnly`, `SameSite=Lax`, `Path=/`, and `Secure=True` whenever `APP_ENV != "development"`.
   - Frontend never stores tokens or passwords in `localStorage` or `sessionStorage`.
2. **RBAC & Ownership Isolation:**
   - Roles: `user` (default), `approver`, `admin`.
   - Approval decisions and task resumes require `approver` or `admin` **and** task ownership (`401` unauthenticated, `403` insufficient role, `404` cross-user or legacy `NULL`-owner records).
   - Client-supplied `owner_id`, `user_id`, and `decided_by` are never trusted.
   - ChromaDB queries enforce mandatory `owner_id` metadata filters.
3. **CSRF Protection (`backend/middleware/security.py`):**
   - Unsafe cookie-authenticated requests (`POST`, `PUT`, `PATCH`, `DELETE`) require a valid `Origin` (or `Referer` if `Origin` is absent) matching `(scheme, hostname, effective_port)` of same-origin or explicit `ALLOWED_ORIGINS`.
   - Wildcards (`*`), `null` origins, cross-origin values, and missing headers fail closed with HTTP `403`.
   - Arbitrary `X-Forwarded-Host` and `X-Forwarded-Proto` headers are **not** trusted.
   - Vite dev-proxy origins (`http://127.0.0.1:5173`, `http://localhost:5173`) are allowed **only** when `APP_ENV=development`.
4. **HTTP Security Headers (`backend/main.py`):**
   - `X-Content-Type-Options: nosniff`
   - `X-Frame-Options: DENY`
   - `Referrer-Policy: strict-origin-when-cross-origin`
   - `Cache-Control: no-store` on all `/api/auth/` responses
   - `Strict-Transport-Security: max-age=31536000; includeSubDomains` **only** when `APP_ENV != "development"` and `request.url.scheme == "https"`.
5. **Login Rate Limiting (`backend/services/login_rate_limiter.py`):**
   - Sliding window of 15 minutes (`900s`): max 5 failed attempts per IP and 5 failed attempts per normalized email.
   - `LOGIN_RATE_LIMIT_BACKEND=memory` is the default; set `LOGIN_RATE_LIMIT_BACKEND=redis` for shared multi-worker rate limiting.
   - Redis backend uses atomic Lua scripts (`_RESERVE_ATTEMPT_LUA`) on Sorted Sets (`ZSET`) with `PEXPIRE` TTLs and SHA-256 hashed keys (`<namespace>:ip:<hash>`, `<namespace>:email:<hash>`; default namespace `agentos:login_rl`).
   - Atomic reservation/settlement: attempts are reserved **before** Argon2id verification. Failed authentication retains the reservation; successful authentication removes only that reservation's IP entry and deletes the normalized email bucket.
   - Uses `request.client.host` directly (ignores arbitrary `X-Forwarded-For`).
   - Rate-limit exhaustion returns HTTP **`429`** with `Retry-After`.
   - With `LOGIN_RATE_LIMIT_FAIL_CLOSED=true` (default), Redis outages raise `RateLimiterUnavailableError` and return HTTP **`503 Service Unavailable`** with `Retry-After`. Setting `LOGIN_RATE_LIMIT_FAIL_CLOSED=false` explicitly permits fallback to the process-local in-memory limiter (not suitable for consistent multi-worker enforcement).
   - `close_default_login_rate_limiter()` is wired into FastAPI's `lifespan` shutdown hook in `backend/main.py` (Stage 6E.4.2), ensuring pooled Redis limiter clients close cleanly even if `close_checkpointer()` raises.

   **Local integration verification (Stage 6E.3.2 — local test results only, not a production guarantee):**
   - Verified against Redis `7.4.12` at `127.0.0.1:6379`: live Tests A–G all passed.
   - Concurrent reservation burst (`threading.Barrier`): 12 simultaneous attempts → **5 admitted, 7 rejected**.
   - Key TTL verified strictly positive and `<= 900,000 ms`.
   - All `21` temporary test keys cleaned up under isolated namespace; Redis `DBSIZE` remained `5` before and after.
   - Offline regression tests (`test_redis_login_rate_limiter` + `test_login_rate_limiting`): **15/15 passed**.

---

## 5. Database Setup and Migrations

Current verified Alembic migration head: **`0006_add_owner_id_columns`**.

Migration chain:
`0001_initial_schema` → `0002_approval_requests` → `0003_task_execution_metadata` → `0004_users_and_sessions` → `0005_user_role` → `0006_add_owner_id_columns`

Safe migration procedure (always back up first):

```bash
# 1. Verify current live revision and source head
alembic current
alembic heads

# 2. Take and verify a backup before applying migrations (see Section 6)

# 3. Apply migrations
alembic upgrade head

# 4. Confirm revision matches expected head
alembic current
```

For LangGraph checkpoint tables (first-time setup):

```bash
python scripts/setup_checkpoints.py --dry-run
python scripts/setup_checkpoints.py --apply
```

---

## 6. Backup and Restore

**Create and verify a custom-format PostgreSQL backup** (illustrative; replace placeholders):

```bash
pg_dump -Fc -f <BACKUP_DESTINATION>/agentos_$(date +%Y%m%d_%H%M%S).dump "<DATABASE_URL>"
pg_restore --list <BACKUP_DESTINATION>/agentos_YYYYMMDD_HHMMSS.dump
```

Windows PowerShell equivalent:

```powershell
pg_dump.exe -Fc -f "<BACKUP_DESTINATION>\agentos_YYYYMMDD_HHMMSS.dump" "<DATABASE_URL>"
pg_restore.exe --list "<BACKUP_DESTINATION>\agentos_YYYYMMDD_HHMMSS.dump"
```

Store backups off-host and apply your retention policy (`<BACKUP_RETENTION_POLICY>`).

> **WARNING — DESTRUCTIVE OPERATION:**
> `pg_restore --clean --if-exists` **drops and recreates existing database objects and overwrites live data**.
> Before running a restore:
> 1. Stop FastAPI and Celery workers.
> 2. Confirm the exact target `<DATABASE_URL>` is correct (never restore over the wrong environment).
> 3. Confirm the backup file passed `pg_restore --list`.

Illustrative restore command (do **not** run without operator confirmation):

```bash
pg_restore --clean --if-exists -d "<DATABASE_URL>" <BACKUP_DESTINATION>/agentos_YYYYMMDD_HHMMSS.dump
```

Always verify row counts and `alembic current` after restoring.

---

## 7. Redis and Celery

### Redis Health Check

```bash
redis-cli -u "<REDIS_URL>" PING
# Expected: PONG
```

### Start Celery Worker

**Linux (production):**

```bash
export APP_ENV=production
export REDIS_URL="<REDIS_URL>"
export DATABASE_URL="<DATABASE_URL>"
celery -A backend.services.celery_app:celery_app worker --loglevel=info
```

**Windows (local development only — use `solo` pool):**

```powershell
$env:APP_ENV="development"
.\.venv\Scripts\celery.exe -A backend.services.celery_app:celery_app worker --pool=solo --loglevel=info
```

### Verify Worker Registration & Queues

```bash
celery -A backend.services.celery_app:celery_app inspect ping
celery -A backend.services.celery_app:celery_app inspect registered
celery -A backend.services.celery_app:celery_app inspect active_queues
```

Confirm both registered tasks appear on queue `celery`:
- `agentos.tasks.run_supervisor_task`
- `agentos.tasks.resume_supervisor_task`

Stop workers gracefully with `SIGTERM` / `Ctrl+C` so late acknowledgements (`task_acks_late=True`) can complete cleanly.

---

## 8. FastAPI Deployment

**Linux (production behind a trusted TLS-terminating reverse proxy):**

```bash
export APP_ENV=production
export ALLOWED_ORIGINS="<PUBLIC_ORIGIN>"
export LOGIN_RATE_LIMIT_BACKEND=redis
export LOGIN_RATE_LIMIT_FAIL_CLOSED=true
uvicorn backend.main:app \
  --host 127.0.0.1 \
  --port 8000 \
  --proxy-headers \
  --forwarded-allow-ips="<PROXY_IP>"
```

**Windows (local development only):**

```powershell
$env:APP_ENV="development"
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

Health endpoints (unauthenticated, safe — no credentials or connection strings exposed):
- `GET /health` (liveness) → `200 {"status":"healthy","application":"AgentOS","version":"0.1.0"}`
- `GET /ready` (readiness) → `200` when PostgreSQL (`SELECT 1`) and Redis (`PING`) are reachable; `503` with sanitized `error_type` when unavailable.
- `GET /health/providers` → read-only LLM provider configuration diagnostics (no secrets)

### Isolated Docker Compose Packaging (Stage 1 Runtime-Verified)

The repository provides an isolated production-oriented packaging setup (`Dockerfile.backend`, `frontend/Dockerfile`, `frontend/nginx.conf`, and `docker-compose.yml`) using project-scoped container names (`<PROJECT>-*`), isolated named volumes (`agentos_deploy_*`), an isolated bridge network, and default host port `18080` so it never collides with local development services (`8000`/`5173`/`5432`/`6379`).

> **Stage 1 Verification Note:** Built and runtime-verified locally using Compose project `agentos-stage1-validation` on `http://127.0.0.1:18080` (PostgreSQL `17-alpine`, Redis `7.4.12`, FastAPI, Celery worker, Nginx/Vite frontend). Public domain, TLS/HTTPS, production hosting, and live LLM calls inside Docker have **not** been executed. Also pass `--env-file /dev/null` (or a dedicated deployment env file) if you want to prevent Docker Compose from interpolating variables from a local `.env` file.

```bash
# Validate Compose config:
docker compose -p agentos-stage1-validation -f docker-compose.yml config -q

# Build images:
docker compose -p agentos-stage1-validation -f docker-compose.yml build frontend backend

# Start isolated stack and wait for healthchecks:
docker compose -p agentos-stage1-validation -f docker-compose.yml up -d --wait

# Run Alembic migrations against the fresh isolated database only:
docker exec agentos-stage1-validation-backend alembic upgrade head
docker exec agentos-stage1-validation-backend alembic current

# Inspect logs:
docker compose -p agentos-stage1-validation -f docker-compose.yml logs --tail=100 backend worker frontend

# Safe shutdown preserving named volumes (NEVER pass -v unless intentionally wiping isolated data):
docker compose -p agentos-stage1-validation -f docker-compose.yml down
```

Verified Stage 1 endpoints:
- Frontend (SPA): `http://127.0.0.1:18080/`
- Liveness: `http://127.0.0.1:18080/health` (`200`)
- Readiness: `http://127.0.0.1:18080/ready` (`200`)
- Provider diagnostics: `http://127.0.0.1:18080/health/providers` (`200`)
- Unauthenticated auth check: `http://127.0.0.1:18080/api/auth/me` (`401`, `Cache-Control: no-store`)

---

## 9. Frontend Deployment

Build the static production bundle:

```bash
cd frontend
npm ci
npm run build
```

Output directory: `frontend/dist/`.

Serve `frontend/dist/` from the reverse proxy on the **same origin** (`<PUBLIC_ORIGIN>`) as `/api` and `/health` so HttpOnly `SameSite=Lax` cookies and strict Origin CSRF validation work without CORS complexity. Do **not** place API keys, database URLs, or backend secrets in `VITE_*` variables.

(In local development, `frontend/vite.config.ts` proxies `/api`, `/health`, and `/health/providers` to `http://127.0.0.1:8000`.)

---

## 10. Maintenance

### User Account Provisioning

Use the interactive CLI (`scripts/create_user.py`), which reuses `backend.services.auth_service` (`normalize_email`, `validate_user_role`, Argon2id `hash_password`) and prompts for passwords privately via `getpass` (never pass passwords as CLI arguments):

```bash
# Standard user:
python scripts/create_user.py --email user@example.com --role user

# HITL approver:
python scripts/create_user.py --email approver@example.com --role approver

# Administrator (requires typing 'CREATE ADMIN' to confirm):
python scripts/create_user.py --email admin@example.com --role admin
```

### Background Task Inspection & Dry-Run Recovery

Inspect background task status counts and safe redacted metadata, or scan for stale tasks without modifying PostgreSQL or Redis:

```bash
# Read-only status summary and recent task metadata:
python scripts/manage_background_tasks.py
python scripts/manage_background_tasks.py --status queued

# Read-only dry-run stale-task scan:
python scripts/manage_background_tasks.py --dry-run-recover
```

- **Excluded from recovery:** `awaiting_approval`, `rejected`, `completed`, `failed`, `cancelled`, `pending`, and uncertain `running` tasks.
- **Limitation:** Automatic `--execute` requeuing is intentionally deferred until worker heartbeat/lease and transactional outbox columns are added via a future migration.

### Expired & Revoked Session Cleanup

The cleanup CLI defaults to **read-only dry-run**:

```bash
# Inspect eligible expired/revoked sessions without modifying data:
python scripts/cleanup_sessions.py
python scripts/cleanup_sessions.py --dry-run

# Explicitly delete expired/revoked sessions (preserves active sessions):
python scripts/cleanup_sessions.py --apply
```

Schedule `python scripts/cleanup_sessions.py --apply` externally (`<SESSION_CLEANUP_SCHEDULE>`, e.g., daily cron or systemd timer); no built-in scheduler runs inside FastAPI or Celery.

### Ongoing Checks
- Monitor `/health`, Redis `PING`, and Celery `inspect ping`.
- Review application logs for `status=failed`, `broker_error`, `approval_owner_mismatch`, and `login_rate_limiter backend=redis` warnings.
- Run `pip check` after dependency updates.

---

## 11. Troubleshooting

- **PostgreSQL unavailable / `DatabaseConfigurationError`:** Confirm `DATABASE_URL` is valid and PostgreSQL is accepting connections; verify schema with `alembic current`.
- **Redis unavailable:** Check `redis-cli -u "<REDIS_URL>" PING`. When `LOGIN_RATE_LIMIT_BACKEND=redis` and `LOGIN_RATE_LIMIT_FAIL_CLOSED=true`, Redis outages block login with HTTP `503` and `Retry-After` (rate-limit exhaustion returns HTTP `429`). Background task submissions return HTTP `503`.
- **Celery worker not responding:** Check `celery -A backend.services.celery_app:celery_app inspect ping` and verify the worker uses the same `REDIS_URL` and latest codebase.
- **Provider connectivity or quota errors:** Check `GET /health/providers` for safe status categories (`api_key_configured`, `last_failure_category`). Confirm outbound HTTPS egress is allowed.
- **HTTP `403` CSRF rejection:** Verify requests come from the same origin or an origin listed in `ALLOWED_ORIGINS` (exact scheme, hostname, port). Confirm `Origin` or `Referer` is sent on unsafe cookie-authenticated requests.
- **Cookies not sent over local HTTP:** Confirm `APP_ENV=development` is exported in the FastAPI **process environment** so cookies are not marked `Secure=True`.
- **HTTP `429` on login:** Wait for `Retry-After` seconds or verify client IP forwarding (`--forwarded-allow-ips=<PROXY_IP>`) behind a reverse proxy.

---

## 12. Production Readiness Checklist

- [ ] `APP_ENV=production` exported in FastAPI process environment
- [ ] `AUTH_DEV_BYPASS` unset or `false`
- [ ] `ALLOWED_ORIGINS` set to exact `<PUBLIC_ORIGIN>` (no wildcards)
- [ ] HTTPS enabled with HSTS verified on confirmed HTTPS responses
- [ ] Trusted reverse-proxy IP configured (`<PROXY_IP>`)
- [ ] `LOGIN_RATE_LIMIT_BACKEND=redis` and `LOGIN_RATE_LIMIT_FAIL_CLOSED=true` configured
- [x] Local live Redis integration test performed for `RedisLoginRateLimiter` (Stage 6E.3.2 — re-validate against production Redis infrastructure before launch)
- [ ] `alembic current` matches `0006_add_owner_id_columns`
- [ ] Verified `pg_dump` backup stored off-host (`<BACKUP_DESTINATION>`) with `<BACKUP_RETENTION_POLICY>`
- [ ] External schedule configured for `python scripts/cleanup_sessions.py --apply` (`<SESSION_CLEANUP_SCHEDULE>`)
- [ ] Persistent volume configured for `CHROMA_PERSIST_DIRECTORY`
- [ ] Full backend offline suite and frontend `npm test`, `npm run typecheck`, `npm run build` passing
- [ ] `npm audit` findings reviewed prior to public launch

---

## 13. Known Limitations

- **Production Redis infrastructure validation pending:** `RedisLoginRateLimiter` passed isolated local integration tests against Redis `7.4.12` (Stage 6E.3.2), but production Redis networking, TLS, auth, and failover still require independent validation before launch.
- **`RedisLoginRateLimiter.close()` shutdown hook:** Resolved in Stage 6E.4.2 — `close_default_login_rate_limiter()` is invoked in FastAPI `lifespan` shutdown inside a nested `try/finally`.
- **In-memory fallback scope:** Setting `LOGIN_RATE_LIMIT_FAIL_CLOSED=false` permits fallback to a process-local in-memory limiter, which is not suitable for consistent multi-worker enforcement.
- **External session cleanup scheduling:** `cleanup_expired_sessions()` is opt-in only; operators must schedule `scripts/cleanup_sessions.py --apply`.
- **No automated browser E2E suite:** Frontend has Vitest + Testing Library unit/component coverage (26 tests), but no automated Playwright/browser E2E suite yet.
- **Reverse-proxy configuration required:** HSTS and IP-based rate limiting intentionally ignore untrusted forwarding headers; operators must configure trusted proxy IPs (`<PROXY_IP>`).
- **Frontend `npm audit` advisories:** Advisories were reported during Stage 5F dev-dependency installation and have not yet been triaged or resolved.
- **No automatic stale-task sweeper:** `find_stale_tasks()` is read-only; automated recovery requires future lease/heartbeat schema work.
- **Legacy `NULL`-owner records:** Historical records created before ownership enforcement remain inaccessible to normal users and admins by design.
