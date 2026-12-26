# PostgreSQL Setup & Persistent Storage Guide

This guide explains how to configure PostgreSQL 18 for **AgentOS**, run Alembic database migrations, and verify conversation persistence.

---

## 1. Environment Variables

Copy `.env.example` to `.env` (never commit `.env`) and set `DATABASE_URL`:

```env
DATABASE_URL=postgresql+psycopg://agentos_user:YOUR_PASSWORD@localhost:5432/agentos_db
```

Replace `YOUR_PASSWORD` with the password for your PostgreSQL user. `backend/database/config.py` reads `DATABASE_URL` via `python-dotenv` and validates it without logging credentials.

---

## 2. Database Schema

AgentOS uses SQLAlchemy 2.x with three tables defined in `backend/models/database_models.py`:

* **`conversations`**: `id` (UUID string PK), `title`, `created_at`, `updated_at`
* **`messages`**: `id` (UUID string PK), `conversation_id` (FK → `conversations.id`, cascade delete), `role` (`user`, `assistant`, or `system`), `content`, `created_at`
* **`agent_tasks`**: `id` (UUID string PK), `conversation_id` (optional FK → `conversations.id`, set null on delete), `user_query`, `status`, `final_output`, `created_at`, `updated_at`

---

## 3. Running Alembic Migrations

Ensure PostgreSQL 18 is running and `agentos_db` exists, then activate `.venv` and run:

```powershell
.\.venv\Scripts\Activate.ps1
alembic upgrade head
```

Useful Alembic commands:
* Check current revision: `alembic current`
* View migration history: `alembic history`
* Generate a new migration after model changes: `alembic revision --autogenerate -m "describe_change"`

---

## 4. Starting the Backend

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload
```

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

---

## 5. Testing Conversation Persistence

* **Automated offline tests** (use an isolated in-memory SQLite database — never touch production PostgreSQL):
  ```powershell
  .\.venv\Scripts\Activate.ps1
  python -m unittest discover -s tests -v
  ```
* **Manual API test** (with PostgreSQL running and migrations applied):
  1. `POST /api/conversations` with `{"title": "My First Thread"}`
  2. `POST /api/conversations/{id}/messages` with `{"role": "user", "content": "Hello AgentOS"}`
  3. `GET /api/conversations/{id}/messages` to verify chronological persistence.

---

## 6. Troubleshooting Common Connection Errors

| Error | Likely Cause | Fix |
| :--- | :--- | :--- |
| `connection refused` / `could not connect to server` | PostgreSQL 18 service is stopped | Start `postgresql-x64-18` from an Administrator PowerShell (`Start-Service postgresql-x64-18`) or `services.msc`. |
| `password authentication failed` | Wrong username or password in `.env` | Verify `agentos_user` and password in `DATABASE_URL`. |
| `database "agentos_db" does not exist` | Database has not been created yet | Create `agentos_db` in pgAdmin or `psql` (`CREATE DATABASE agentos_db;`). |
| `DATABASE_URL still contains the placeholder` | `.env` still has `YOUR_PASSWORD` | Replace `YOUR_PASSWORD` in `.env` with your actual password. |
