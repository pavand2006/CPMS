"""Deployment preparation tests: bundle verification, DB URL normalization, and Dockerfile checks."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, register_limiter
from src.db.session import Base, _resolve_database_url, get_db
from src.serving.main import _state, app

ROOT = Path(__file__).resolve().parents[1]


def test_verify_serving_bundle_script_passes_and_fails_closed(tmp_path):
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_serving_bundle.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "[OK] C-MAPSS" in res.stdout
    assert "[OK] AI4I" in res.stdout

    # Empty temp dir must fail closed
    bad = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_serving_bundle.py")],
        cwd=str(ROOT),
        env={**os.environ, "MODEL_DIR": str(tmp_path / "missing")},
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0


def test_resolve_database_url_normalizes_postgres_and_rejects_sqlite_in_prod(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@db:5432/cpms")
    assert _resolve_database_url() == "postgresql+psycopg2://u:p@db:5432/cpms?sslmode=require"

    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db.neon.tech:5432/cpms?sslmode=require")
    assert _resolve_database_url() == "postgresql+psycopg2://u:p@db.neon.tech:5432/cpms?sslmode=require"

    # Quoted, whitespace-padded, psql-prefixed, and %-encoded Neon URLs
    monkeypatch.setenv(
        "DATABASE_URL",
        '  "postgresql://neondb_owner:p%40ss%25word@ep-test.ap-southeast-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require"  ',
    )
    assert (
        _resolve_database_url()
        == "postgresql+psycopg2://neondb_owner:p%40ss%25word@ep-test.ap-southeast-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
    )

    monkeypatch.setenv("DATABASE_URL", "psql 'postgresql://u:p@ep-test.neon.tech/neondb'")
    assert _resolve_database_url() == "postgresql+psycopg2://u:p@ep-test.neon.tech/neondb?sslmode=require"

    alembic_env = (ROOT / "alembic/env.py").read_text(encoding="utf-8")
    assert "_resolve_database_url" in alembic_env
    assert "config.set_main_option" not in alembic_env

    monkeypatch.setenv("DATABASE_URL", "sqlite:///./pdm_local.db")
    try:
        _resolve_database_url()
        assert False, "Expected RuntimeError for SQLite in production"
    except RuntimeError:
        pass

    monkeypatch.delenv("DATABASE_URL", raising=False)
    try:
        _resolve_database_url()
        assert False, "Expected RuntimeError for missing DATABASE_URL in production"
    except RuntimeError:
        pass


def test_restricted_public_registration_toggle(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    _state.clear()
    login_limiter.clear()
    register_limiter.clear()
    try:
        with TestClient(app) as client:
            # First register normally
            r1 = client.post(
                "/auth/register",
                json={
                    "email": "demo_owner@example.com",
                    "full_name": "Demo Owner",
                    "password": "StrongPassword12345!",
                    "organization_name": "Demo Org",
                },
            )
            assert r1.status_code == 201

            # Disable public registration
            monkeypatch.setenv("CPMS_ALLOW_PUBLIC_REGISTRATION", "false")
            r2 = client.post(
                "/auth/register",
                json={
                    "email": "blocked@example.com",
                    "full_name": "Blocked User",
                    "password": "StrongPassword12345!",
                    "organization_name": "Blocked Org",
                },
            )
            assert r2.status_code == 403

            # Login still works
            r_login = client.post(
                "/auth/login",
                json={"email": "demo_owner@example.com", "password": "StrongPassword12345!"},
            )
            assert r_login.status_code == 200
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_dockerfile_and_dockerignore_package_only_trusted_bundles():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "requirements-runtime.txt" in dockerfile
    assert "OMP_NUM_THREADS=1" in dockerfile
    assert "USER cpms" in dockerfile
    assert "start_prod.py" in dockerfile

    render_yaml = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "plan: free" in render_yaml
    assert "healthCheckPath: /health" in render_yaml

    start_prod = (ROOT / "scripts/start_prod.py").read_text(encoding="utf-8")
    assert "member.issym()" in start_prod and "member.islnk()" in start_prod

    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in ["*.db", "data/", "models/", "models_ai4i/", "runtime_artifacts/backups/"]:
        assert pattern in dockerignore
