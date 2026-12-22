"""SQLAlchemy session factory.

The DATABASE_URL environment variable drives the connection.
Falls back to a SQLite database so the API starts in local dev / CI
when Postgres is not available.

Supported URL schemes
---------------------
  postgresql+psycopg2://user:pass@host:5432/dbname   (production / Docker)
  sqlite:///./pdm_local.db                            (quick local dev)
  sqlite:///:memory:                                  (test isolation)
"""
from __future__ import annotations

import os
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, DeclarativeBase

DATABASE_URL: str = os.environ.get(
    "DATABASE_URL",
    "sqlite:///./pdm_local.db",  # safe default — no creds required
)

# SQLite needs check_same_thread=False for FastAPI's sync workers
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=_connect_args,
    pool_pre_ping=True,   # detect stale connections
    pool_recycle=1800,    # recycle connections after 30 min
    echo=False,
)

if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Shared declarative base — all ORM models inherit from this."""
    pass


def get_db():
    """FastAPI dependency: yields a database session and closes it when done."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
