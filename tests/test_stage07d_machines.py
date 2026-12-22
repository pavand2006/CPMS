"""Stage 07D regression tests: Machine Inventory, Machine Details, and GET /fleet/attention."""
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


def _register_user(client: TestClient, email: str, org_name: str, password: str = "StrongPass12345!"):
    r = client.post(
        "/auth/register",
        json={
            "email": email,
            "full_name": email.split("@")[0],
            "password": password,
            "organization_name": org_name,
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


def test_stage07d_assets_csp_and_module_invariants():
    engine, _ = _make_client_env()
    try:
        with TestClient(app) as client:
            css_resp = client.get("/static/css/machines.css")
            assert css_resp.status_code == 200
            assert "text/css" in css_resp.headers["content-type"]

            for js_path in [
                "/static/js/views/machines.js",
                "/static/js/views/machine_detail.js",
                "/static/js/components/dialog.js",
                "/static/js/components/machine_form.js",
                "/static/js/components/pagination.js",
                "/static/js/app.js",
                "/static/js/store.js",
            ]:
                r = client.get(js_path)
                assert r.status_code == 200, js_path
                assert "javascript" in r.headers["content-type"]
                assert "localStorage" not in r.text
                assert "sessionStorage" not in r.text
                assert "eval(" not in r.text

            app_js = client.get("/static/js/app.js").text
            assert "mountMachinesView" in app_js
            assert "mountMachineDetailView" in app_js
            assert "closeActiveDialog()" in app_js

            ov_js = client.get("/static/js/views/overview.js").text
            assert "/fleet/attention" in ov_js

            _register_user(client, "admin07d@example.com", "Org07D")
            dash = client.get("/dashboard")
            assert dash.status_code == 200
            assert "/static/css/machines.css" in dash.text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_fleet_attention_requires_auth_and_validates_limit():
    engine, _ = _make_client_env()
    try:
        with TestClient(app) as client:
            assert client.get("/fleet/attention").status_code == 401

            _register_user(client, "limit@example.com", "LimitOrg")
            assert client.get("/fleet/attention?limit=0").status_code == 422
            assert client.get("/fleet/attention?limit=51").status_code == 422
            ok = client.get("/fleet/attention?limit=10")
            assert ok.status_code == 200
            data = ok.json()
            assert data["total_eligible"] == 0
            assert data["limit"] == 10
            assert data["machines"] == []
            assert "ranking_policy" in data
            assert isinstance(data["organization_id"], int)
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_fleet_attention_completeness_ordering_isolation_and_roles():
    engine, TestSession = _make_client_env()
    try:
        with TestClient(app) as client:
            reg_a = _register_user(client, "orga@example.com", "OrgAlpha")
            org_a_id = client.get("/orgs/current").json()["id"]

            # Seed >200 evaluated active machines & >50 anomalous machines in OrgAlpha,
            # plus archived & unevaluated machines, plus machines in OrgBeta.
            db = TestSession()
            try:
                now = datetime.now(timezone.utc)
                machines_to_add = []
                # 2 HIGH RISK active
                for i in range(2):
                    machines_to_add.append(
                        Machine(
                            machine_id=f"A-HIGH-{i:03d}",
                            organization_id=org_a_id,
                            name=f"High {i}",
                            dataset="CMAPSS" if i == 0 else "AI4I",
                            is_archived=False, prediction_count=1,
                            latest_health_status="HIGH RISK",
                            latest_failure_probability=0.92 - i * 0.01,
                            latest_is_anomaly=(i == 0),
                            latest_prediction_at=now - timedelta(minutes=i),
                        )
                    )
                # 3 MODERATE RISK active
                for i in range(3):
                    machines_to_add.append(
                        Machine(
                            machine_id=f"A-MOD-{i:03d}",
                            organization_id=org_a_id,
                            name=f"Mod {i}",
                            dataset="AI4I",
                            is_archived=False, prediction_count=1,
                            latest_health_status="MODERATE RISK",
                            latest_failure_probability=0.45,
                            latest_is_anomaly=(i == 0),
                            latest_prediction_at=now - timedelta(minutes=10 + i),
                        )
                    )
                # 55 HEALTHY but ANOMALOUS active (>50 anomalous total)
                for i in range(55):
                    machines_to_add.append(
                        Machine(
                            machine_id=f"A-ANOM-{i:03d}",
                            organization_id=org_a_id,
                            name=f"Anom {i}",
                            dataset="CMAPSS" if i % 2 == 0 else "AI4I",
                            is_archived=False, prediction_count=1,
                            latest_health_status="HEALTHY",
                            latest_failure_probability=0.05,
                            latest_is_anomaly=True,
                            latest_prediction_at=now - timedelta(minutes=20 + i),
                        )
                    )
                # 150 HEALTHY non-anomalous active (total evaluated active = 210 > 200)
                for i in range(150):
                    machines_to_add.append(
                        Machine(
                            machine_id=f"A-OK-{i:03d}",
                            organization_id=org_a_id,
                            name=f"Ok {i}",
                            dataset="CMAPSS",
                            is_archived=False, prediction_count=1,
                            latest_health_status="HEALTHY",
                            latest_failure_probability=0.02,
                            latest_is_anomaly=False,
                            latest_prediction_at=now - timedelta(minutes=100 + i),
                        )
                    )
                # 5 archived HIGH RISK (must be excluded)
                for i in range(5):
                    machines_to_add.append(
                        Machine(
                            machine_id=f"A-ARCH-{i:03d}",
                            organization_id=org_a_id,
                            name=f"Arch {i}",
                            dataset="AI4I",
                            is_archived=True, prediction_count=1,
                            latest_health_status="HIGH RISK",
                            latest_failure_probability=0.99,
                            latest_is_anomaly=True,
                            latest_prediction_at=now,
                        )
                    )
                # 5 unevaluated active (must be excluded)
                for i in range(5):
                    machines_to_add.append(
                        Machine(
                            machine_id=f"A-UNEVAL-{i:03d}",
                            organization_id=org_a_id,
                            name=f"Uneval {i}",
                            dataset="CMAPSS",
                            is_archived=False, prediction_count=1,
                            latest_health_status="NOT_EVALUATED",
                            latest_failure_probability=None,
                            latest_is_anomaly=False,
                            latest_prediction_at=None,
                        )
                    )

                db.add_all(machines_to_add)
                db.commit()
                pred_count_before = db.query(PredictionRecord).count()
            finally:
                db.close()

            # Check limit=10: total=60 (2 HIGH + 3 MOD + 55 ANOM)
            r10 = client.get("/fleet/attention?limit=10")
            assert r10.status_code == 200
            d10 = r10.json()
            assert d10["total_eligible"] == 60
            assert d10["limit"] == 10
            assert len(d10["machines"]) == 10
            assert [m["latest_health_status"] for m in d10["machines"][:2]] == ["HIGH RISK", "HIGH RISK"]
            assert [m["latest_health_status"] for m in d10["machines"][2:5]] == [
                "MODERATE RISK",
                "MODERATE RISK",
                "MODERATE RISK",
            ]
            assert all(m["latest_health_status"] == "HEALTHY" and m["latest_is_anomaly"] is True for m in d10["machines"][5:])

            # Check limit=50 returns 50 of 60
            r50 = client.get("/fleet/attention?limit=50")
            assert r50.status_code == 200
            assert r50.json()["total_eligible"] == 60
            assert len(r50.json()["machines"]) == 50

            # Verify read-only (no predictions created)
            db = TestSession()
            try:
                assert db.query(PredictionRecord).count() == pred_count_before
            finally:
                db.close()

            # OrgB isolation + VIEWER role check
            reg_b = _register_user(client, "orgb@example.com", "OrgBeta")
            org_b_id = client.get("/orgs/current").json()["id"]
            db = TestSession()
            try:
                db.add(
                    Machine(
                        machine_id="B-HIGH-001",
                        organization_id=org_b_id,
                        name="Beta High",
                        dataset="AI4I",
                        is_archived=False, prediction_count=1,
                        latest_health_status="HIGH RISK",
                        latest_failure_probability=0.95,
                        latest_is_anomaly=True,
                        latest_prediction_at=datetime.now(timezone.utc),
                    )
                )
                # Also give orgb VIEWER membership in OrgAlpha
                user_b = db.query(User).filter(User.email == "orgb@example.com").first()
                db.add(
                    OrganizationMembership(
                        user_id=user_b.id,
                        organization_id=org_a_id,
                        role="VIEWER",
                    )
                )
                db.commit()
            finally:
                db.close()

            rb = client.get("/fleet/attention?limit=10")
            assert rb.status_code == 200
            assert rb.json()["total_eligible"] == 1
            assert rb.json()["machines"][0]["machine_id"] == "B-HIGH-001"

            # Switch orgb to OrgAlpha (VIEWER) -> can read OrgAlpha's 60 attention machines
            csrf = reg_b["csrf_token"]
            sw = client.post(
                "/auth/switch-org",
                json={"organization_id": org_a_id},
                headers={"X-CSRF-Token": csrf},
            )
            assert sw.status_code == 200
            r_viewer = client.get("/fleet/attention?limit=10")
            assert r_viewer.status_code == 200
            assert r_viewer.json()["total_eligible"] == 60
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_stage07d_metadata_consistency_and_rul_wording():
    engine, TestSession = _make_client_env()
    try:
        with TestClient(app) as client:
            compat_js = client.get("/static/js/views/legacy_compat.js").text
            assert "latest_classification_threshold" in compat_js
            assert "latest_predicted_failure" in compat_js
            assert '"Unavailable"' in compat_js
            assert ': "50%"' not in compat_js
            assert "fallback_feature_importance" in compat_js

            detail_js = client.get("/static/js/views/machine_detail.js").text
            assert "Manufacturer (Editable)" in detail_js
            assert "Model Number (Editable)" in detail_js
            assert "Updated At" in detail_js
            assert "Latest Stored Prediction" in detail_js
            assert "Archived At" in detail_js
            assert "Unvalidated heuristic estimate" in detail_js
            assert "Last Seen At" not in detail_js
            assert "units (heuristic)" not in detail_js

            reg = _register_user(client, "meta07d1@example.com", "MetaOrg")
            org_id = client.get("/orgs/current").json()["id"]
            csrf = reg["csrf_token"]

            # Register machine with manufacturer & model_number, and seed a historical record with missing threshold
            r_create = client.post(
                "/machines",
                json={
                    "machine_id": "META-HIST-01",
                    "dataset": "ai4i",
                    "name": "Legacy CNC",
                    "manufacturer": "Siemens",
                    "model_number": "CNC-2026",
                },
                headers={"X-CSRF-Token": csrf},
            )
            assert r_create.status_code == 201

            db = TestSession()
            try:
                m = db.query(Machine).filter(
                    Machine.organization_id == org_id,
                    Machine.machine_id == "META-HIST-01",
                ).first()
                m.prediction_count = 1
                m.latest_failure_probability = 0.0001
                m.latest_health_status = "HEALTHY"
                m.latest_is_anomaly = False
                m.latest_rul_cycles = 61.0
                m.latest_classification_threshold = None
                m.latest_predicted_failure = None
                m.latest_model_version = None
                m.latest_prediction_at = datetime.now(timezone.utc)
                db.add(
                    PredictionRecord(
                        organization_id=org_id,
                        machine_fk=m.id,
                        machine_id="META-HIST-01",
                        dataset="ai4i",
                        failure_probability=0.0001,
                        health_status="HEALTHY",
                        is_anomaly=False,
                        anomaly_score=0.0896,
                        estimated_rul_cycles=61.0,
                        recommended_action="Continue normal operation.",
                        model_name="LGBMClassifier",
                        shap_factors=[{"feature": "torque_nm", "shap_value": 1.197, "method": "shap_tree_explainer"}],
                        input_features={"torque_nm": 48.5},
                    )
                )
                db.commit()
            finally:
                db.close()

            detail = client.get("/machines/META-HIST-01").json()
            assert detail["manufacturer"] == "Siemens"
            assert detail["model_number"] == "CNC-2026"
            assert detail["latest_classification_threshold"] is None
            assert detail["latest_predicted_failure"] is None
            assert detail["latest_prediction"]["anomaly_score"] == 0.0896
            assert detail["latest_prediction"]["shap_factors"][0]["feature"] == "torque_nm"
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
