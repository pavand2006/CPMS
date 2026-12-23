"""Stage 07E.2 regression tests: Dedicated Prediction History Workspace & Record Inspector."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, mutation_limiter, predict_limiter, register_limiter
from src.db.models import Machine, OrganizationMembership, PredictionRecord, User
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
    predict_limiter.clear()
    mutation_limiter.clear()
    return engine, TestSession


def _register(client: TestClient, email: str, org_name: str):
    r = client.post(
        "/auth/register",
        json={
            "email": email,
            "full_name": email.split("@")[0] + " User",
            "password": "StrongPassword12345!",
            "organization_name": org_name,
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


def test_stage07e2_assets_csp_and_module_invariants():
    engine, _ = _make_client_env()
    try:
        with TestClient(app) as client:
            css = client.get("/static/css/history.css")
            assert css.status_code == 200
            assert "text/css" in css.headers["content-type"]

            hist_js_resp = client.get("/static/js/views/history.js")
            assert hist_js_resp.status_code == 200
            assert "javascript" in hist_js_resp.headers["content-type"]
            hist_js = hist_js_resp.text
            assert "localStorage" not in hist_js
            assert "sessionStorage" not in hist_js
            assert "eval(" not in hist_js
            assert "renderPagination" in hist_js
            assert "openDialog" in hist_js
            assert "renderShapAttribution" in hist_js
            assert "currentOrgToken()" in hist_js
            assert "Low Risk" in hist_js
            assert "Unvalidated heuristic estimate" in hist_js
            assert "Not stored" in hist_js
            assert "classification_threshold" in hist_js

            app_js = client.get("/static/js/app.js").text
            assert "mountHistoryView" in app_js

            _register(client, "ui07e2@example.com", "UI07E2Org")
            dash = client.get("/dashboard")
            assert dash.status_code == 200
            assert "/static/css/history.css" in dash.text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_stage07e2_large_history_filtering_pagination_isolation_and_inspector():
    engine, TestSession = _make_client_env()
    try:
        with TestClient(app) as client:
            assert client.get("/history").status_code == 401
            assert client.get("/history/records/1").status_code == 401

            _register(client, "admin_a@example.com", "HistOrgA")
            org_a_id = client.get("/orgs/current").json()["id"]

            reg_b = _register(client, "user_b@example.com", "HistOrgB")
            org_b_id = client.get("/orgs/current").json()["id"]
            csrf_b = reg_b["csrf_token"]
            hdr_b = {"X-CSRF-Token": csrf_b}

            # Re-login as admin_a
            client.post("/auth/logout", headers=hdr_b)
            login_a = client.post(
                "/auth/login",
                json={"email": "admin_a@example.com", "password": "StrongPassword12345!"},
            )
            assert login_a.status_code == 200

            db = TestSession()
            try:
                now = datetime(2026, 12, 22, 12, 0, 0)
                m_act = Machine(
                    organization_id=org_a_id,
                    machine_id="H-ACT-01",
                    name="Active Turbine",
                    dataset="cmapss",
                    is_archived=False,
                    prediction_count=150,
                )
                m_arch = Machine(
                    organization_id=org_a_id,
                    machine_id="H-ARCH-01",
                    name="Archived Mill",
                    dataset="ai4i",
                    is_archived=True,
                    prediction_count=65,
                )
                m_b = Machine(
                    organization_id=org_b_id,
                    machine_id="H-BETA-01",
                    name="Beta Asset",
                    dataset="ai4i",
                    is_archived=False,
                    prediction_count=5,
                )
                db.add_all([m_act, m_arch, m_b])
                db.flush()

                recs = []
                # 150 records for H-ACT-01 (include identical timestamps on first 5)
                for i in range(150):
                    ts = now if i < 5 else now - timedelta(days=1 if i < 100 else 5, minutes=i)
                    recs.append(
                        PredictionRecord(
                            organization_id=org_a_id,
                            machine_fk=m_act.id,
                            machine_id="H-ACT-01",
                            dataset="cmapss",
                            failure_probability=0.85 if i % 10 == 0 else 0.05,
                            health_status="HIGH RISK" if i % 10 == 0 else "HEALTHY",
                            is_anomaly=(i % 7 == 0),
                            anomaly_score=0.42 if i % 7 == 0 else 0.05,
                            estimated_rul_cycles=45.0,
                            recommended_action="Inspect",
                            model_name="XGBClassifier" if i > 0 else None,
                            shap_factors=(
                                None
                                if i == 0
                                else [
                                    {
                                        "feature": "sensor_2",
                                        "shap_value": 0.25,
                                        "method": "fallback_feature_importance"
                                        if i == 1
                                        else "shap_tree_explainer",
                                    }
                                ]
                            ),
                            input_features=None if i == 0 else {"sensor_2": 642.5},
                            predicted_at=ts,
                        )
                    )
                # 65 records for archived H-ARCH-01 (total Org A = 215 > 200)
                for i in range(65):
                    recs.append(
                        PredictionRecord(
                            organization_id=org_a_id,
                            machine_fk=m_arch.id,
                            machine_id="H-ARCH-01",
                            dataset="ai4i",
                            failure_probability=0.45 if i % 5 == 0 else 0.01,
                            health_status="MODERATE RISK" if i % 5 == 0 else "HEALTHY",
                            is_anomaly=(i % 13 == 0),
                            anomaly_score=0.11,
                            estimated_rul_cycles=61.0,
                            recommended_action="Monitor",
                            model_name="LGBMClassifier",
                            shap_factors=[{"feature": "torque_nm", "shap_value": 1.1, "method": "shap_tree_explainer"}],
                            input_features={"torque_nm": 48.5},
                            predicted_at=now - timedelta(days=2, minutes=i),
                        )
                    )
                # 5 records for Org B
                for i in range(5):
                    recs.append(
                        PredictionRecord(
                            organization_id=org_b_id,
                            machine_fk=m_b.id,
                            machine_id="H-BETA-01",
                            dataset="ai4i",
                            failure_probability=0.90,
                            health_status="HIGH RISK",
                            is_anomaly=True,
                            anomaly_score=0.91,
                            estimated_rul_cycles=10.0,
                            recommended_action="Urgent",
                            model_name="LGBMClassifier",
                            shap_factors=[],
                            input_features={},
                            predicted_at=now,
                        )
                    )
                db.add_all(recs)
                db.commit()
                missing_meta_id = recs[0].id
                fallback_id = recs[1].id
                org_b_rec_id = recs[-1].id
                total_before = db.query(PredictionRecord).count()
            finally:
                db.close()

            # Page 1 (25 of 215) & summary accuracy
            p1 = client.get("/history?page=1&page_size=25")
            assert p1.status_code == 200
            d1 = p1.json()
            assert d1["total"] == 215
            assert len(d1["items"]) == 25
            assert d1["summary"]["total_records"] == 215
            assert d1["summary"]["distinct_machines"] == 2

            # Identical timestamp deterministic secondary tie-breaking (id DESC)
            same_ts_ids = [x["id"] for x in d1["items"][:5]]
            assert same_ts_ids == sorted(same_ts_ids, reverse=True)

            # Sort asc
            p_asc = client.get("/history?sort_order=asc&page=1&page_size=5").json()
            assert p_asc["items"][0]["predicted_at"] <= p_asc["items"][1]["predicted_at"]

            # Archived machine history accessible & labelled
            arch_hist = client.get("/history?search=Archived%20Mill&page_size=25").json()
            assert arch_hist["total"] == 65
            assert arch_hist["items"][0]["machine_is_archived"] is True
            assert client.get("/history/H-ARCH-01").json()["total"] == 65

            # Date filter & anomaly filter before pagination
            d_filt = client.get("/history?dataset=cmapss&is_anomaly=true&date_from=2026-12-21&date_to=2026-12-22").json()
            assert d_filt["total"] > 0 and d_filt["total"] < 150
            assert d_filt["summary"]["total_records"] == d_filt["total"]

            # Validation errors
            assert client.get("/history?date_from=2026-12-23&date_to=2026-12-20").status_code == 422
            assert client.get("/history?page=0").status_code == 422
            assert client.get("/history?page_size=201").status_code == 422
            assert client.get("/history?sort_order=invalid").status_code == 422

            # Individual record inspector: missing metadata vs fallback vs cross-org 404
            det_missing = client.get(f"/history/records/{missing_meta_id}").json()
            assert det_missing["model_name"] is None
            assert det_missing["shap_factors"] is None
            assert det_missing["input_features"] is None

            det_fb = client.get(f"/history/records/{fallback_id}").json()
            assert det_fb["explanation_method"] == "fallback_feature_importance"
            assert det_fb["input_features"] == {"sensor_2": 642.5}

            assert client.get(f"/history/records/{org_b_rec_id}").status_code == 404

            # Read-only check
            db = TestSession()
            try:
                assert db.query(PredictionRecord).count() == total_before
                # Give user_b VIEWER role in OrgA and verify read access
                ub = db.query(User).filter(User.email == "user_b@example.com").first()
                db.add(
                    OrganizationMembership(
                        user_id=ub.id,
                        organization_id=org_a_id,
                        role="VIEWER",
                        created_at=datetime.now(timezone.utc),
                    )
                )
                db.commit()
            finally:
                db.close()

            lb = client.post("/auth/login", json={"email": "user_b@example.com", "password": "StrongPassword12345!"})
            assert lb.status_code == 200
            csrf_b2 = lb.json()["csrf_token"]
            assert client.post("/auth/switch-org", json={"organization_id": org_a_id}, headers={"X-CSRF-Token": csrf_b2}).status_code == 200
            assert client.get("/history?page=1&page_size=25").status_code == 200
            assert client.get(f"/history/records/{fallback_id}").status_code == 200
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
