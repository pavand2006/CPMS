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
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker, DeclarativeBase


def _clean_raw_database_url(raw: str) -> str:
    val = raw.strip()
    if val.startswith("DATABASE_URL="):
        val = val[len("DATABASE_URL="):].strip()
    if val.startswith("psql "):
        val = val[len("psql "):].strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1].strip()
    return val


def _resolve_database_url() -> str:
    env_mode = os.environ.get("ENVIRONMENT", "development").strip().lower()
    raw = _clean_raw_database_url(os.environ.get("DATABASE_URL", ""))
    if not raw:
        if env_mode == "production":
            raise RuntimeError("DATABASE_URL must be configured when ENVIRONMENT=production")
        raw = "sqlite:///./pdm_local.db"
    if raw.startswith("postgres://"):
        raw = "postgresql+psycopg2://" + raw[len("postgres://"):]
    elif raw.startswith("postgresql://"):
        raw = "postgresql+psycopg2://" + raw[len("postgresql://"):]
    if env_mode == "production" and raw.startswith("sqlite"):
        raise RuntimeError("SQLite DATABASE_URL is not permitted when ENVIRONMENT=production")
    if raw.startswith("postgresql+psycopg2://") and "sslmode=" not in raw:
        if env_mode == "production" or ".neon.tech" in raw:
            sep = "&" if "?" in raw else "?"
            raw = f"{raw}{sep}sslmode=require"
    try:
        make_url(raw)
    except Exception as exc:
        raise ValueError(
            "DATABASE_URL could not be parsed as a valid SQLAlchemy URL (check for stray quotes or whitespace)"
        ) from exc
    return raw


DATABASE_URL: str = _resolve_database_url()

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
