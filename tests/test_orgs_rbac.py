"""Tests for multi-organization isolation, RBAC, org switching, and invitations."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, register_limiter
from src.auth.security import generate_session_token, hash_session_token
from src.db import crud
from src.db.models import (
    Invitation,
    Organization,
    OrganizationMembership,
    User,
)
from src.db.session import Base, get_db
from src.models.artifacts import resolve_model_dir
from src.orgs.routes import accept_invitation_service
from src.serving.main import _state, app

ACTIVE_MODEL_DIR_AI4I = resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")
AI4I_MODELS_TRAINED = (ACTIVE_MODEL_DIR_AI4I / "failure_classifier.joblib").exists()


@pytest.fixture(scope="function")
def db_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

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


def _make_client() -> TestClient:
    return TestClient(app)


def _register(client: TestClient, *, email: str, org_name: str, full_name: str = "User") -> dict:
    resp = client.post(
        "/auth/register",
        json={
            "full_name": full_name,
            "email": email,
            "password": "very secure passphrase 123",
            "organization_name": org_name,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _login(client: TestClient, *, email: str) -> dict:
    resp = client.post(
        "/auth/login",
        json={"email": email, "password": "very secure passphrase 123"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture(autouse=True)
def _reset_app_state(db_session_factory):
    _state.clear()
    login_limiter.clear()
    register_limiter.clear()
    yield
    _state.clear()


def test_cross_organization_isolation_and_same_machine_id_allowed(db_session_factory):
    with _make_client() as client_a, _make_client() as client_b:
        a = _register(client_a, email="admin_a@example.com", org_name="Org Alpha")
        b = _register(client_b, email="admin_b@example.com", org_name="Org Beta")

        # Both orgs can register identical machine_id "M-SHARED-01"
        r1 = client_a.post(
            "/machines",
            json={"machine_id": "M-SHARED-01", "dataset": "ai4i", "name": "Alpha Mill"},
            headers={"X-CSRF-Token": a["csrf_token"]},
        )
        r2 = client_b.post(
            "/machines",
            json={"machine_id": "M-SHARED-01", "dataset": "cmapss", "name": "Beta Turbine"},
            headers={"X-CSRF-Token": b["csrf_token"]},
        )
        assert r1.status_code == 201
        assert r2.status_code == 201
        assert r1.json()["organization_id"] != r2.json()["organization_id"]

        # Org A sees only its machine, Org B sees only its machine
        assert client_a.get("/machines/db/M-SHARED-01").json()["name"] == "Alpha Mill"
        assert client_b.get("/machines/db/M-SHARED-01").json()["name"] == "Beta Turbine"

        # Org A registers M-ONLY-A; Org B gets 404 on M-ONLY-A
        client_a.post(
            "/machines",
            json={"machine_id": "M-ONLY-A", "dataset": "ai4i"},
            headers={"X-CSRF-Token": a["csrf_token"]},
        )
        assert client_b.get("/machines/db/M-ONLY-A").status_code == 404
        assert client_b.get("/history/M-ONLY-A").status_code == 404

        # Org B cannot predict against Org A's machine
        ai4i_payload = {
            "machine_id": "M-ONLY-A",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rotational_speed_rpm": 1450.0,
            "torque_nm": 45.0,
            "tool_wear_min": 10.0,
            "type": "M",
        }
        assert client_b.post(
            "/predict/ai4i",
            json=ai4i_payload,
            headers={"X-CSRF-Token": b["csrf_token"]},
        ).status_code in (404, 503)


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models required")
def test_prediction_requires_registered_active_matching_machine(db_session_factory):
    with _make_client() as client:
        reg = _register(client, email="eng@example.com", org_name="Validation Org")
        csrf = reg["csrf_token"]
        org_id = reg["active_organization"]["id"]

        ai4i_body = {
            "machine_id": "M-UNREG",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rotational_speed_rpm": 1450.0,
            "torque_nm": 45.0,
            "tool_wear_min": 10.0,
            "type": "M",
        }
        # Unregistered machine -> 404
        assert client.post("/predict/ai4i", json=ai4i_body, headers={"X-CSRF-Token": csrf}).status_code == 404

        # Dataset mismatch (cmapss machine receiving /predict/ai4i) -> 422
        client.post(
            "/machines",
            json={"machine_id": "M-CM-ONLY", "dataset": "cmapss"},
            headers={"X-CSRF-Token": csrf},
        )
        assert client.post(
            "/predict/ai4i",
            json={**ai4i_body, "machine_id": "M-CM-ONLY"},
            headers={"X-CSRF-Token": csrf},
        ).status_code == 422

        # Archived machine -> 409
        client.post(
            "/machines",
            json={"machine_id": "M-ARCH", "dataset": "ai4i"},
            headers={"X-CSRF-Token": csrf},
        )
        db = db_session_factory()
        try:
            m = crud.get_machine_by_id(db, organization_id=org_id, machine_id="M-ARCH")
            m.is_archived = True
            db.commit()
        finally:
            db.close()

        assert client.post(
            "/predict/ai4i",
            json={**ai4i_body, "machine_id": "M-ARCH"},
            headers={"X-CSRF-Token": csrf},
        ).status_code == 409


def test_rbac_roles_and_last_admin_protection(db_session_factory):
    with _make_client() as admin_c, _make_client() as eng_c, _make_client() as viewer_c:
        admin = _register(admin_c, email="boss@example.com", org_name="RBAC Org")
        eng = _register(eng_c, email="eng@example.com", org_name="Eng Personal Org")
        viewer = _register(viewer_c, email="viewer@example.com", org_name="Viewer Personal Org")
        org_id = admin["active_organization"]["id"]

        # Add eng (ENGINEER) and viewer (VIEWER) to RBAC Org via DB memberships
        db = db_session_factory()
        try:
            db.add(OrganizationMembership(user_id=eng["user_id"], organization_id=org_id, role="ENGINEER", is_active=True))
            db.add(OrganizationMembership(user_id=viewer["user_id"], organization_id=org_id, role="VIEWER", is_active=True))
            db.commit()
        finally:
            db.close()

        # Re-login / switch both into RBAC Org
        eng_me = _login(eng_c, email="eng@example.com")
        eng_sw = eng_c.post("/auth/switch-org", json={"organization_id": org_id}, headers={"X-CSRF-Token": eng_me["csrf_token"]})
        assert eng_sw.status_code == 200
        eng_csrf = eng_sw.json()["csrf_token"]

        v_me = _login(viewer_c, email="viewer@example.com")
        v_sw = viewer_c.post("/auth/switch-org", json={"organization_id": org_id}, headers={"X-CSRF-Token": v_me["csrf_token"]})
        assert v_sw.status_code == 200
        v_csrf = v_sw.json()["csrf_token"]

        # VIEWER can read operational routes, cannot write or access admin routes
        assert viewer_c.get("/machines").status_code == 200
        assert viewer_c.get("/history").status_code == 200
        assert viewer_c.post("/machines", json={"machine_id": "M-V", "dataset": "ai4i"}, headers={"X-CSRF-Token": v_csrf}).status_code == 403
        assert viewer_c.get("/orgs/members").status_code == 403
        assert viewer_c.get("/audit-events").status_code == 403

        # ENGINEER can register machines, cannot access admin routes
        assert eng_c.post("/machines", json={"machine_id": "M-E", "dataset": "ai4i"}, headers={"X-CSRF-Token": eng_csrf}).status_code == 201
        assert eng_c.get("/orgs/members").status_code == 403
        assert eng_c.get("/audit-events").status_code == 403

        # ADMIN can list members and audit events
        assert admin_c.get("/orgs/members").json()["total"] == 3
        assert admin_c.get("/audit-events").json()["total"] >= 1

        # Last ADMIN cannot be demoted or removed
        assert admin_c.patch(
            f"/orgs/members/{admin['user_id']}",
            json={"role": "ENGINEER"},
            headers={"X-CSRF-Token": admin["csrf_token"]},
        ).status_code == 409
        assert admin_c.delete(
            f"/orgs/members/{admin['user_id']}",
            headers={"X-CSRF-Token": admin["csrf_token"]},
        ).status_code == 409

        # Removing ENGINEER revokes their active session in RBAC Org
        rem = admin_c.delete(
            f"/orgs/members/{eng['user_id']}",
            headers={"X-CSRF-Token": admin["csrf_token"]},
        )
        assert rem.status_code == 200
        assert eng_c.get("/machines").status_code == 401


def test_invitation_lifecycle_fail_closed_and_internal_acceptance(db_session_factory):
    with _make_client() as admin_c, _make_client() as invitee_c:
        admin = _register(admin_c, email="inv_admin@example.com", org_name="Invite Org")
        invitee = _register(invitee_c, email="invitee@example.com", org_name="Invitee Org")
        csrf = admin["csrf_token"]

        # Public invitation cannot grant ADMIN role
        bad_role = admin_c.post(
            "/orgs/invitations",
            json={"email": "invitee@example.com", "role": "ADMIN"},
            headers={"X-CSRF-Token": csrf},
        )
        assert bad_role.status_code == 422

        # Create ENGINEER invitation (no raw token or hash exposed)
        inv_resp = admin_c.post(
            "/orgs/invitations",
            json={"email": "invitee@example.com", "role": "ENGINEER"},
            headers={"X-CSRF-Token": csrf},
        )
        assert inv_resp.status_code == 201
        inv_body = inv_resp.json()
        assert "token" not in inv_body
        assert "token_hash" not in inv_body
        assert inv_body["status"] == "PENDING"

        # Duplicate pending invitation rejected
        dup = admin_c.post(
            "/orgs/invitations",
            json={"email": "invitee@example.com", "role": "VIEWER"},
            headers={"X-CSRF-Token": csrf},
        )
        assert dup.status_code == 409

        # Public accept endpoint fails closed with 503
        assert invitee_c.post(
            "/orgs/invitations/accept",
            json={"token": "a" * 32},
            headers={"X-CSRF-Token": invitee["csrf_token"]},
        ).status_code == 503

        # Internal accept_invitation_service enforces verified email and single-use atomicity
        db = db_session_factory()
        try:
            raw_tok = generate_session_token()
            inv_obj = db.query(Invitation).filter(Invitation.id == inv_body["id"]).first()
            inv_obj.token_hash = hash_session_token(raw_tok)
            db.commit()

            inv_user = db.query(User).filter(User.id == invitee["user_id"]).first()
            with pytest.raises(HTTPException) as exc_unverified:
                accept_invitation_service(db, raw_token=raw_tok, user=inv_user, email_verified=False)
            assert exc_unverified.value.status_code == 403

            membership = accept_invitation_service(db, raw_token=raw_tok, user=inv_user, email_verified=True)
            assert membership.role == "ENGINEER"
            assert membership.organization_id == admin["active_organization"]["id"]

            # Second acceptance of same token fails
            with pytest.raises(HTTPException) as exc_reused:
                accept_invitation_service(db, raw_token=raw_tok, user=inv_user, email_verified=True)
            assert exc_reused.value.status_code == 409
        finally:
            db.close()


def test_legacy_inactive_organization_isolated_from_registered_users(db_session_factory):
    db = db_session_factory()
    try:
        legacy_org = Organization(
            name="Legacy Demo Organization",
            slug="legacy-demo-internal",
            is_active=False,
        )
        db.add(legacy_org)
        db.commit()
        db.refresh(legacy_org)
        crud.create_machine(db, organization_id=legacy_org.id, machine_id="M-LEGACY-1", dataset="ai4i")
        db.commit()
        legacy_org_id = legacy_org.id
    finally:
        db.close()

    with _make_client() as client:
        reg = _register(client, email="newuser@example.com", org_name="Fresh Org")
        assert client.get("/machines").json()["total"] == 0
        assert client.get("/machines/db/M-LEGACY-1").status_code == 404
        sw = client.post(
            "/auth/switch-org",
            json={"organization_id": legacy_org_id},
            headers={"X-CSRF-Token": reg["csrf_token"]},
        )
        assert sw.status_code == 404
