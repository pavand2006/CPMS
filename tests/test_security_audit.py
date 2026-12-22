"""Stage 06E security hardening, CSP/headers, rate-limit, and barrier-concurrency tests."""
from __future__ import annotations

import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import (
    PREDICT_MAX_PER_USER,
    login_limiter,
    mutation_limiter,
    predict_limiter,
    register_limiter,
)
from src.db import crud
from src.db.models import Organization, OrganizationMembership, User
from src.db.session import Base, get_db
from src.serving.main import _persist_prediction, _recommended_action, _state, app


def _make_memory_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    return engine, TestSession


def _reset_limiters():
    _state.clear()
    login_limiter.clear()
    register_limiter.clear()
    predict_limiter.clear()
    mutation_limiter.clear()


def test_security_headers_csp_nonce_and_no_store():
    engine, _ = _make_memory_session_factory()
    _reset_limiters()
    try:
        with TestClient(app) as client:
            # Login page gets CSP nonce + security headers + no-store
            login_resp = client.get("/login")
            assert login_resp.status_code == 200
            assert login_resp.headers["x-content-type-options"] == "nosniff"
            assert login_resp.headers["x-frame-options"] == "DENY"
            assert "strict-origin-when-cross-origin" in login_resp.headers["referrer-policy"]
            assert "camera=()" in login_resp.headers["permissions-policy"]
            csp = login_resp.headers["content-security-policy"]
            assert "frame-ancestors 'none'" in csp
            m = re.search(r"'nonce-([^']+)'", csp)
            assert m is not None
            assert f'<script nonce="{m.group(1)}">' in login_resp.text

            # Second request gets a different nonce
            login_resp2 = client.get("/login")
            m2 = re.search(r"'nonce-([^']+)'", login_resp2.headers["content-security-policy"])
            assert m2 is not None and m2.group(1) != m.group(1)

            # JSON API gets restrictive CSP + no-store on operational routes
            reg = client.post(
                "/auth/register",
                json={
                    "full_name": "Sec User",
                    "email": "sec@example.com",
                    "password": "very secure passphrase 123",
                    "organization_name": "Sec Org",
                },
            )
            assert reg.status_code == 201
            m_resp = client.get("/machines")
            assert m_resp.status_code == 200
            assert "no-store" in m_resp.headers["cache-control"]
            assert "default-src 'none'" in m_resp.headers["content-security-policy"]
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_nan_inf_and_feature_bounds_rejected():
    engine, _ = _make_memory_session_factory()
    _reset_limiters()
    try:
        with TestClient(app) as client:
            reg = client.post(
                "/auth/register",
                json={
                    "full_name": "Val User",
                    "email": "val@example.com",
                    "password": "very secure passphrase 123",
                    "organization_name": "Val Org",
                },
            )
            csrf = reg.json()["csrf_token"]
            client.post("/machines", json={"machine_id": "M-VAL-1", "dataset": "ai4i"}, headers={"X-CSRF-Token": csrf})
            client.post("/machines", json={"machine_id": "M-VAL-2", "dataset": "cmapss"}, headers={"X-CSRF-Token": csrf})

            # NaN / Inf string in JSON rejected (422)
            bad_ai4i = client.post(
                "/predict/ai4i",
                content='{"machine_id":"M-VAL-1","air_temp_k":NaN,"process_temp_k":310,"rotational_speed_rpm":1450,"torque_nm":45,"tool_wear_min":10,"type":"M"}',
                headers={"X-CSRF-Token": csrf, "Content-Type": "application/json"},
            )
            assert bad_ai4i.status_code == 422

            # >128 feature keys rejected (422)
            oversized = {f"f_{i}": 1.0 for i in range(130)}
            bad_cm = client.post(
                "/predict",
                json={"machine_id": "M-VAL-2", "features": oversized},
                headers={"X-CSRF-Token": csrf},
            )
            assert bad_cm.status_code == 422
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_xff_spoofing_does_not_bypass_rate_limit_and_predict_limiter_enforced():
    engine, _ = _make_memory_session_factory()
    _reset_limiters()
    try:
        with TestClient(app) as client:
            reg = client.post(
                "/auth/register",
                json={
                    "full_name": "Rate User",
                    "email": "rate@example.com",
                    "password": "very secure passphrase 123",
                    "organization_name": "Rate Org",
                },
            )
            csrf = reg.json()["csrf_token"]

            # Spoofing X-Forwarded-For must NOT bypass login IP+email rate limit
            for idx in range(5):
                r = client.post(
                    "/auth/login",
                    json={"email": "rate@example.com", "password": "wrong password 123456"},
                    headers={"X-Forwarded-For": f"10.0.0.{idx + 1}"},
                )
                assert r.status_code == 401
            blocked = client.post(
                "/auth/login",
                json={"email": "rate@example.com", "password": "wrong password 123456"},
                headers={"X-Forwarded-For": "203.0.113.99"},
            )
            assert blocked.status_code == 429

            # Predict rate limit returns 429 with Retry-After after PREDICT_MAX_PER_USER requests
            uid = reg.json()["user_id"]
            for _ in range(PREDICT_MAX_PER_USER):
                predict_limiter.record(f"predict:u{uid}", window_seconds=60)
            p_blocked = client.post(
                "/predict/ai4i",
                json={
                    "machine_id": "M-ANY",
                    "air_temp_k": 300.0,
                    "process_temp_k": 310.0,
                    "rotational_speed_rpm": 1450.0,
                    "torque_nm": 45.0,
                    "tool_wear_min": 10.0,
                    "type": "M",
                },
                headers={"X-CSRF-Token": csrf},
            )
            assert p_blocked.status_code == 429
            assert "retry-after" in p_blocked.headers
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_barrier_coordinated_archive_vs_prediction_and_last_admin(tmp_path):
    db_file = tmp_path / "barrier_conc.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()

    Base.metadata.create_all(engine)
    SessionFactory = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    db0 = SessionFactory()
    org = Organization(name="Barrier Org", slug="barrier-org", is_active=True)
    db0.add(org)
    db0.flush()
    u1 = User(email="a1@example.com", full_name="A1", password_hash="h", is_active=True)
    u2 = User(email="a2@example.com", full_name="A2", password_hash="h", is_active=True)
    db0.add_all([u1, u2])
    db0.flush()
    db0.add_all([
        OrganizationMembership(user_id=u1.id, organization_id=org.id, role="ADMIN", is_active=True),
        OrganizationMembership(user_id=u2.id, organization_id=org.id, role="ADMIN", is_active=True),
    ])
    m = crud.create_machine(db0, organization_id=org.id, machine_id="M-BAR-1", dataset="ai4i")
    db0.commit()
    org_id, u1_id, u2_id, m_id = org.id, u1.id, u2.id, m.id
    db0.close()

    # 1. Barrier-coordinated archive vs _persist_prediction
    barrier = threading.Barrier(2)

    def _archive_worker():
        s = SessionFactory()
        try:
            barrier.wait(timeout=5)
            crud.begin_immediate_write_tx(s)
            mach = crud.get_machine_by_id(s, organization_id=org_id, machine_id="M-BAR-1")
            crud.archive_machine(s, mach, archived_by_user_id=u1_id)
            s.commit()
            return "archived"
        finally:
            s.close()

    def _predict_worker():
        s = SessionFactory()
        try:
            mach = crud.get_machine_by_id(s, organization_id=org_id, machine_id="M-BAR-1")
            barrier.wait(timeout=5)
            _persist_prediction(
                s,
                organization_id=org_id,
                machine=mach,
                dataset="ai4i",
                failure_probability=0.2,
                predicted_failure=False,
                classification_threshold=0.7,
                health_status="HEALTHY",
                is_anomaly=False,
                anomaly_score=0.1,
                estimated_rul_cycles=150.0,
                recommended_action="Check",
                model_name="lgbm",
                model_version="v1",
                shap_factors=[],
                input_features={},
                submitted_by_user_id=u1_id,
            )
            return "predicted"
        except HTTPException as exc:
            return f"rejected_{exc.status_code}"
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_arch = pool.submit(_archive_worker)
        f_pred = pool.submit(_predict_worker)
        res_arch = f_arch.result(timeout=10)
        res_pred = f_pred.result(timeout=10)

    assert res_arch == "archived"
    assert res_pred in {"predicted", "rejected_409"}

    # 2. Barrier-coordinated concurrent last-admin demotion: at least 1 ADMIN must survive
    barrier2 = threading.Barrier(2)

    def _demote(target_uid: int):
        s = SessionFactory()
        try:
            barrier2.wait(timeout=5)
            crud.begin_immediate_write_tx(s)
            mem = (
                s.query(OrganizationMembership)
                .filter(
                    OrganizationMembership.organization_id == org_id,
                    OrganizationMembership.user_id == target_uid,
                )
                .first()
            )
            admin_cnt = (
                s.query(OrganizationMembership)
                .filter(
                    OrganizationMembership.organization_id == org_id,
                    OrganizationMembership.role == "ADMIN",
                    OrganizationMembership.is_active.is_(True),
                )
                .count()
            )
            if admin_cnt <= 1:
                s.rollback()
                return "blocked"
            mem.role = "ENGINEER"
            s.commit()
            return "demoted"
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        d1 = pool.submit(_demote, u1_id)
        d2 = pool.submit(_demote, u2_id)
        outcomes = sorted([d1.result(timeout=10), d2.result(timeout=10)])
    assert outcomes == ["blocked", "demoted"]

    db_chk = SessionFactory()
    remaining_admins = (
        db_chk.query(OrganizationMembership)
        .filter(
            OrganizationMembership.organization_id == org_id,
            OrganizationMembership.role == "ADMIN",
            OrganizationMembership.is_active.is_(True),
        )
        .count()
    )
    assert remaining_admins == 1
    db_chk.close()
    engine.dispose()


def test_prediction_messaging_and_dashboard_guidance():
    low_msg = _recommended_action("HEALTHY", False)
    assert "No action needed" not in low_msg
    assert "scheduled inspections" in low_msg

    utils_js = (Path(__file__).resolve().parents[1] / "dashboard" / "static" / "js" / "utils.js").read_text(encoding="utf-8")
    compat_js = (Path(__file__).resolve().parents[1] / "dashboard" / "static" / "js" / "views" / "legacy_compat.js").read_text(encoding="utf-8")
    assert "formatRiskPct" in utils_js
    assert "<0.01%" in utils_js
    assert "not yet evaluated" in compat_js
    assert "non-causal attributions" in compat_js
    assert "all stored units are within normal thresholds" not in compat_js
