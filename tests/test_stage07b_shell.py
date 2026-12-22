"""Stage 07B regression tests: static asset serving, MIME types, traversal, CSP, and shell."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, register_limiter
from src.db.session import Base, get_db
from src.serving.main import _state, app


def _make_client_env():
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
    return engine


def test_static_assets_mime_types_and_path_traversal_rejection():
    engine = _make_client_env()
    try:
        with TestClient(app) as client:
            css_files = ["tokens.css", "base.css", "components.css", "layout.css", "responsive.css"]
            for name in css_files:
                r = client.get(f"/static/css/{name}")
                assert r.status_code == 200
                assert "text/css" in r.headers["content-type"]

            js_files = [
                "app.js",
                "api.js",
                "store.js",
                "router.js",
                "utils.js",
                "components/shell.js",
                "components/toast.js",
                "views/legacy_compat.js",
            ]
            for name in js_files:
                r = client.get(f"/static/js/{name}")
                assert r.status_code == 200
                assert "javascript" in r.headers["content-type"]
                assert "localStorage" not in r.text
                assert "sessionStorage" not in r.text
                assert "eval(" not in r.text

            for svg in ["logo.svg", "favicon.svg"]:
                r = client.get(f"/static/assets/{svg}")
                assert r.status_code == 200
                assert "image/svg+xml" in r.headers["content-type"]

            # Path traversal outside /static must fail
            for bad in [
                "/static/../login.html",
                "/static/../../src/serving/main.py",
                "/static/../../pdm_local.db",
            ]:
                assert client.get(bad).status_code in (400, 404)
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_authenticated_dashboard_shell_csp_and_landmarks():
    engine = _make_client_env()
    try:
        with TestClient(app) as client:
            # Unauthenticated /dashboard redirects
            assert client.get("/dashboard", follow_redirects=False).status_code == 302

            reg = client.post(
                "/auth/register",
                json={
                    "full_name": "Shell User",
                    "email": "shell@example.com",
                    "password": "very secure passphrase 123",
                    "organization_name": "Shell Org",
                },
            )
            assert reg.status_code == 201

            dash = client.get("/dashboard")
            assert dash.status_code == 200
            assert "no-store" in dash.headers["cache-control"]
            csp = dash.headers["content-security-policy"]
            assert "script-src 'self'" in csp
            assert "'unsafe-eval'" not in csp
            assert "frame-ancestors 'none'" in csp

            html = dash.text
            assert 'class="skip-link"' in html
            assert 'id="appSidebar"' in html
            assert 'id="appContent"' in html
            assert 'id="toastRegion"' in html
            assert '<script type="module" src="/static/js/app.js"></script>' in html
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()
