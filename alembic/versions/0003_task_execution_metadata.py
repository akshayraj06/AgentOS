"""Additive migration adding execution metadata columns to agent_tasks.

Revision ID: 0003_task_execution_metadata
Revises: 0002_approval_requests
Create Date: 2026-12-23
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0003_task_execution_metadata"
down_revision: str | Sequence[str] | None = "0002_approval_requests"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "agent_tasks",
        sa.Column("celery_task_id", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "agent_tasks",
        sa.Column("error_message", sa.Text(), nullable=True),
    )
    op.add_column(
        "agent_tasks",
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "agent_tasks",
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "agent_tasks",
        sa.Column(
            "attempt_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.create_index(
        op.f("ix_agent_tasks_celery_task_id"),
        "agent_tasks",
        ["celery_task_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_agent_tasks_celery_task_id"), table_name="agent_tasks")
    op.drop_column("agent_tasks", "attempt_count")
    op.drop_column("agent_tasks", "completed_at")
    op.drop_column("agent_tasks", "started_at")
    op.drop_column("agent_tasks", "error_message")
    op.drop_column("agent_tasks", "celery_task_id")
