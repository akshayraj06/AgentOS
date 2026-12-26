"""Alembic environment configuration using AgentOS database settings."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool

from backend.database.config import get_database_url
from backend.database.session import Base, create_db_engine
import backend.models.database_models  # noqa: F401 - register ORM models

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode using DATABASE_URL."""
    url = config.get_main_option("sqlalchemy.url") or get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using the application's database engine."""
    override_url = config.get_main_option("sqlalchemy.url")
    connectable = (
        create_db_engine(override_url)
        if override_url
        else create_db_engine(get_database_url())
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
