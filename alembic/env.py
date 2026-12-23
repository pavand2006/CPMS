"""Alembic environment — reads DATABASE_URL from the environment so no
credentials are ever hardcoded in source control.

Falls back to the same SQLite default as src/db/session.py so
`alembic upgrade head` works out-of-the-box without any env vars.
"""
import os
import sys
from pathlib import Path

# Make project root importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from logging.config import fileConfig
from alembic import context
from sqlalchemy import create_engine, pool

# Import all ORM models and unified URL resolution
from src.db.session import Base, _resolve_database_url  # noqa: F401
import src.db.models  # noqa: F401

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

RESOLVED_DATABASE_URL = _resolve_database_url()

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=RESOLVED_DATABASE_URL,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,  # required for SQLite ALTER TABLE support
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_engine(
        RESOLVED_DATABASE_URL,
        poolclass=pool.NullPool,
        pool_pre_ping=True,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,  # required for SQLite ALTER TABLE support
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
