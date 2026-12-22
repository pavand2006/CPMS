"""Authentication, session, CSRF, origin, rate-limit, and migration tests (Stage 06B)."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, register_limiter
from src.auth.security import (
    hash_password,
    hash_session_token,
    normalize_email,
    validate_password_policy,
    verify_password,
)
from src.db.models import AuthenticationSession, Organization, OrganizationMembership, SecurityAuditEvent, User
from src.db.session import Base, get_db
from src.serving.main import _state, app


@pytest.fixture(scope="function")
def db_session_factory():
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
    yield TestSession
    app.dependency_overrides.clear()
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def client(db_session_factory):
    _state.clear()
    login_limiter.clear()
    register_limiter.clear()
    with TestClient(app) as c:
        yield c
    _state.clear()
    login_limiter.clear()
    register_limiter.clear()


def _register(client: TestClient, *, email="alice@example.com", password="correct horse battery staple", full_name="Alice Engineer", org="Acme Plant"):
    return client.post(
        "/auth/register",
        json={
            "full_name": full_name,
            "email": email,
            "password": password,
            "organization_name": org,
        },
    )


def test_password_hashing_argon2id_and_policy():
    pw = "correct horse battery staple"
    hashed = hash_password(pw)
    assert hashed.startswith("$argon2id$")
    assert pw not in hashed
    assert verify_password(pw, hashed) is True
    assert verify_password("wrong password", hashed) is False
    with pytest.raises(ValueError):
        validate_password_policy("short123")
    with pytest.raises(ValueError):
        validate_password_policy("x" * 129)
    assert normalize_email("  Alice@Example.COM ") == "alice@example.com"


def test_registration_creates_independent_org_and_hashes_token(client, db_session_factory):
    resp = _register(client, email="  Alice@Example.COM ")
    assert resp.status_code == 201
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["email"] == "alice@example.com"
    assert body["current_role"] == "ADMIN"
    assert body["active_organization"]["name"] == "Acme Plant"
    assert "password_hash" not in body
    assert "cpms_session" in client.cookies

    db = db_session_factory()
    try:
        user = db.scalars(select(User)).first()
        assert user.password_hash.startswith("$argon2id$")
        assert user.password_hash != "correct horse battery staple"
        sess = db.scalars(select(AuthenticationSession)).first()
        raw_cookie = client.cookies.get("cpms_session")
        assert sess.token_hash == hash_session_token(raw_cookie)
        assert sess.token_hash != raw_cookie
        ev = db.scalars(select(SecurityAuditEvent)).first()
        assert ev.event_type == "user_registered"
    finally:
        db.close()

    # Duplicate email rejected (409)
    resp_dup = _register(client, email="alice@example.com", org="Other Plant")
    assert resp_dup.status_code == 409


def test_registration_rejects_privileged_fields_and_invalid_inputs(client):
    resp = client.post(
        "/auth/register",
        json={
            "full_name": "Bob",
            "email": "bob@example.com",
            "password": "valid long passphrase 12345",
            "organization_name": "Bob Corp",
            "role": "ADMIN",
            "organization_id": 1,
            "is_admin": True,
        },
    )
    assert resp.status_code == 422

    bad_email = _register(client, email="not-an-email")
    assert bad_email.status_code == 422

    short_pw = _register(client, email="bob2@example.com", password="too-short")
    assert short_pw.status_code == 422


def test_login_logout_session_expiry_and_remember_me(client, db_session_factory):
    _register(client, email="user@example.com", password="valid passphrase for login")
    csrf = client.get("/auth/me").json()["csrf_token"]
    assert client.post("/auth/logout", headers={"X-CSRF-Token": csrf}).status_code == 200
    assert client.get("/auth/me").status_code == 401

    # Invalid password -> generic 401
    bad = client.post("/auth/login", json={"email": "user@example.com", "password": "wrong"})
    assert bad.status_code == 401
    assert bad.json()["detail"] == "Invalid email or password."

    # Remember-me login -> 7 day expiration
    ok = client.post(
        "/auth/login",
        json={"email": "user@example.com", "password": "valid passphrase for login", "remember_me": True},
    )
    assert ok.status_code == 200
    db = db_session_factory()
    try:
        sess = db.scalars(
            select(AuthenticationSession).where(AuthenticationSession.revoked_at.is_(None))
        ).first()
        delta = sess.expires_at - sess.created_at
        assert delta >= timedelta(days=6, hours=23)
        # Force expiration
        sess.expires_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=10)
        db.commit()
    finally:
        db.close()

    assert client.get("/auth/me").status_code == 401


def test_inactive_account_and_tampered_cookie_rejected(client, db_session_factory):
    _register(client, email="inactive@example.com", password="valid passphrase for inactive")
    db = db_session_factory()
    try:
        u = db.scalars(select(User).where(User.email == "inactive@example.com")).first()
        u.is_active = False
        db.commit()
    finally:
        db.close()

    assert client.get("/auth/me").status_code == 401
    assert client.post(
        "/auth/login",
        json={"email": "inactive@example.com", "password": "valid passphrase for inactive"},
    ).status_code == 401

    client.cookies.set("cpms_session", "tampered-invalid-token")
    assert client.get("/auth/me").status_code == 401


def test_csrf_and_cross_origin_protection(client):
    _register(client, email="u1@example.com", password="first user passphrase 123")
    csrf1 = client.get("/auth/me").json()["csrf_token"]

    # Missing or wrong CSRF on logout
    assert client.post("/auth/logout").status_code == 403
    assert client.post("/auth/logout", headers={"X-CSRF-Token": "wrong"}).status_code == 403

    # Cross-session CSRF token rejected
    c2 = TestClient(app)
    with c2:
        _register(c2, email="u2@example.com", password="second user passphrase 123", org="Org 2")
        assert c2.post("/auth/logout", headers={"X-CSRF-Token": csrf1}).status_code == 403

        # Cross-origin login/register rejected
        cross = c2.post(
            "/auth/login",
            json={"email": "u2@example.com", "password": "second user passphrase 123"},
            headers={"Origin": "https://evil.example"},
        )
        assert cross.status_code == 403

        cross_reg = c2.post(
            "/auth/register",
            json={
                "full_name": "Evil",
                "email": "evil@example.com",
                "password": "evil user passphrase 1234",
                "organization_name": "Evil Org",
            },
            headers={"Origin": "https://evil.example"},
        )
        assert cross_reg.status_code == 403


def test_login_rate_limiting(client):
    _register(client, email="rl@example.com", password="rate limit passphrase 123")
    for _ in range(5):
        r = client.post("/auth/login", json={"email": "rl@example.com", "password": "wrong-password"})
        assert r.status_code == 401
    blocked = client.post("/auth/login", json={"email": "rl@example.com", "password": "wrong-password"})
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers


def test_route_protection_health_and_legacy_fail_closed(client):
    # Public health is minimal
    h = client.get("/health")
    assert h.status_code == 200
    assert set(h.json().keys()) == {"status", "models_loaded", "ai4i_models_loaded"}

    # Unauthenticated dashboard redirects to /login
    dash = client.get("/dashboard", follow_redirects=False)
    assert dash.status_code == 302
    assert dash.headers["location"] == "/login"
    assert client.get("/login").status_code == 200
    assert client.get("/register").status_code == 200

    # Unauthenticated API routes return 401
    for ep in ["/models/info", "/machines", "/machines/db", "/history", "/auth/me"]:
        assert client.get(ep).status_code == 401

    # Authenticated user gets /models/info (200 or 503 if no models), but legacy operational routes fail closed (503)
    _register(client, email="ops@example.com", password="ops user passphrase 12345")
    csrf = client.get("/auth/me").json()["csrf_token"]
    for ep in ["/machines", "/machines/db", "/history", "/history/M-1024", "/machines/db/M-1024"]:
        assert client.get(ep).status_code == 503
    assert client.post("/predict", json={"machine_id": "M1", "features": {}}, headers={"X-CSRF-Token": csrf}).status_code == 503
    assert client.post(
        "/predict/ai4i",
        json={
            "machine_id": "M1",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rotational_speed_rpm": 1500.0,
            "torque_nm": 40.0,
            "tool_wear_min": 10.0,
            "type": "M",
        },
        headers={"X-CSRF-Token": csrf},
    ).status_code == 503
