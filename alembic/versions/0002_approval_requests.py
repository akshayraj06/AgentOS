"""Additive migration adding the approval_requests table for HITL workflows.

Revision ID: 0002_approval_requests
Revises: 0001_initial_schema
Create Date: 2026-12-23
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0002_approval_requests"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "approval_requests",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("task_id", sa.String(length=36), nullable=False),
        sa.Column(
            "approval_step",
            sa.String(length=64),
            nullable=False,
            server_default="default",
        ),
        sa.Column("conversation_id", sa.String(length=36), nullable=True),
        sa.Column("action_type", sa.String(length=64), nullable=False),
        sa.Column("action_summary", sa.String(length=255), nullable=False),
        sa.Column("action_payload", sa.JSON(), nullable=False),
        sa.Column("requested_by_agent", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("decision_note", sa.Text(), nullable=True),
        sa.Column("decided_by", sa.String(length=128), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["task_id"], ["agent_tasks.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"], ["conversations.id"], ondelete="SET NULL"
        ),
        sa.UniqueConstraint(
            "task_id",
            "approval_step",
            name="uq_approval_requests_task_step",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_approval_requests_task_id"),
        "approval_requests",
        ["task_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_approval_requests_conversation_id"),
        "approval_requests",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_approval_requests_action_type"),
        "approval_requests",
        ["action_type"],
        unique=False,
    )
    op.create_index(
        op.f("ix_approval_requests_status"),
        "approval_requests",
        ["status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_approval_requests_expires_at"),
        "approval_requests",
        ["expires_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_approval_requests_created_at"),
        "approval_requests",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_approval_requests_task_status",
        "approval_requests",
        ["task_id", "status"],
        unique=False,
    )
    op.create_index(
        "ix_approval_requests_status_expires",
        "approval_requests",
        ["status", "expires_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_approval_requests_status_expires", table_name="approval_requests")
    op.drop_index("ix_approval_requests_task_status", table_name="approval_requests")
    op.drop_index(op.f("ix_approval_requests_created_at"), table_name="approval_requests")
    op.drop_index(op.f("ix_approval_requests_expires_at"), table_name="approval_requests")
    op.drop_index(op.f("ix_approval_requests_status"), table_name="approval_requests")
    op.drop_index(op.f("ix_approval_requests_action_type"), table_name="approval_requests")
    op.drop_index(op.f("ix_approval_requests_conversation_id"), table_name="approval_requests")
    op.drop_index(op.f("ix_approval_requests_task_id"), table_name="approval_requests")
    op.drop_table("approval_requests")
