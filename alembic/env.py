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
from sqlalchemy import engine_from_config, pool

# Import all ORM models so Alembic autogenerate can detect them
from src.db.session import Base  # noqa: F401 — registers DeclarativeBase
import src.db.models  # noqa: F401 — registers Machine + PredictionRecord

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Override sqlalchemy.url from environment so secrets stay out of alembic.ini
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./pdm_local.db")
config.set_main_option("sqlalchemy.url", DATABASE_URL)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,  # required for SQLite ALTER TABLE support
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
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
