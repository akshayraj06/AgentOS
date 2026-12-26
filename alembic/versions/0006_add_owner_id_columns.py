"""Additive migration adding nullable owner_id columns for Stage 3A.

Revision ID: 0006_add_owner_id_columns
Revises: 0005_user_role
Create Date: 2026-12-26
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0006_add_owner_id_columns"
down_revision: str | Sequence[str] | None = "0005_user_role"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES: tuple[str, ...] = ("conversations", "agent_tasks", "approval_requests")


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(
            table,
            sa.Column("owner_id", sa.String(length=36), nullable=True),
        )
        op.create_foreign_key(
            f"fk_{table}_owner_id_users",
            table,
            "users",
            ["owner_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.create_index(
            op.f(f"ix_{table}_owner_id"),
            table,
            ["owner_id"],
            unique=False,
        )


def downgrade() -> None:
    for table in reversed(_TABLES):
        op.drop_index(op.f(f"ix_{table}_owner_id"), table_name=table)
        op.drop_constraint(f"fk_{table}_owner_id_users", table, type_="foreignkey")
        op.drop_column(table, "owner_id")
