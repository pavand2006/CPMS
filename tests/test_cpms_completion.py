"""Consolidated completion tests: prediction provenance, NULL history preservation, and new views."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, mutation_limiter, predict_limiter, register_limiter
from src.db.models import Machine, PredictionRecord
from src.db.session import Base, get_db
from src.models.artifacts import resolve_model_dir
from src.serving.main import _state, app

MODELS_READY = (
    (resolve_model_dir("models", "MODEL_DIR") / "failure_classifier.joblib").exists()
    and (resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I") / "failure_classifier.joblib").exists()
)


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


def test_completion_assets_csp_and_dedicated_routing():
    engine, _ = _make_client_env()
    try:
        with TestClient(app) as client:
            css = client.get("/static/css/analytics.css")
            assert css.status_code == 200 and "text/css" in css.headers["content-type"]

            for path in [
                "/static/js/views/analytics.js",
                "/static/js/views/organization.js",
                "/static/js/views/account.js",
                "/static/js/views/monitoring.js",
                "/static/js/views/operations.js",
                "/static/js/app.js",
                "/static/js/router.js",
                "/static/js/components/shell.js",
            ]:
                r = client.get(path)
                assert r.status_code == 200, path
                assert "javascript" in r.headers["content-type"]
                assert "localStorage" not in r.text
                assert "sessionStorage" not in r.text
                assert "eval(" not in r.text

            app_js = client.get("/static/js/app.js").text
            for fn in [
                "mountAnalyticsView",
                "mountOrganizationView",
                "mountAccountView",
                "mountMonitoringView",
                "mountAlertsView",
                "mountMaintenanceView",
            ]:
                assert fn in app_js

            _register(client, "comp_ui@example.com", "CompUIOrg")
            dash = client.get("/dashboard")
            assert dash.status_code == 200
            assert "/static/css/analytics.css" in dash.text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_prediction_provenance_persistence_and_legacy_null_preservation():
    if not MODELS_READY:
        return
    engine, TestSession = _make_client_env()
    try:
        with TestClient(app) as client:
            reg = _register(client, "prov@example.com", "ProvOrg")
            hdr = {"X-CSRF-Token": reg["csrf_token"]}
            org_id = client.get("/orgs/current").json()["id"]

            assert client.post(
                "/machines",
                json={"machine_id": "PROV-AI4I", "dataset": "ai4i", "name": "Mill"},
                headers=hdr,
            ).status_code == 201
            assert client.post(
                "/machines",
                json={"machine_id": "PROV-CMAPSS", "dataset": "cmapss", "name": "Engine"},
                headers=hdr,
            ).status_code == 201

            # Seed one legacy PredictionRecord with NULL provenance
            db = TestSession()
            try:
                m = db.query(Machine).filter(Machine.machine_id == "PROV-AI4I").first()
                legacy = PredictionRecord(
                    organization_id=org_id,
                    machine_fk=m.id,
                    machine_id="PROV-AI4I",
                    dataset="ai4i",
                    failure_probability=0.02,
                    health_status="HEALTHY",
                    is_anomaly=False,
                    anomaly_score=0.05,
                    estimated_rul_cycles=120.0,
                    recommended_action="Legacy",
                    model_name="LGBMClassifier",
                    classification_threshold=None,
                    predicted_failure=None,
                    model_version=None,
                    predicted_at=datetime(2026, 12, 1, 0, 0, 0),
                )
                db.add(legacy)
                db.commit()
                legacy_id = legacy.id
            finally:
                db.close()

            # Run new AI4I & C-MAPSS predictions
            r_ai = client.post(
                "/predict/ai4i",
                json={
                    "machine_id": "PROV-AI4I",
                    "air_temp_k": 300.0,
                    "process_temp_k": 310.0,
                    "rotational_speed_rpm": 1500.0,
                    "torque_nm": 42.0,
                    "tool_wear_min": 100.0,
                    "type": "M",
                },
                headers=hdr,
            )
            assert r_ai.status_code == 200
            ai_body = r_ai.json()

            cm_feats = client.get("/models/info").json()["cmapss"]["feature_names"]
            r_cm = client.post(
                "/predict",
                json={"machine_id": "PROV-CMAPSS", "features": {f: 1.0 for f in cm_feats}},
                headers=hdr,
            )
            assert r_cm.status_code == 200
            cm_body = r_cm.json()

            # Verify new records persisted provenance, while legacy record remains NULL
            det_legacy = client.get(f"/history/records/{legacy_id}").json()
            assert det_legacy["classification_threshold"] is None
            assert det_legacy["predicted_failure"] is None
            assert det_legacy["model_version"] is None

            det_ai = client.get(f"/history/records/{ai_body['prediction_id']}").json()
            assert det_ai["classification_threshold"] == 0.7
            assert det_ai["predicted_failure"] == ai_body["predicted_failure"]
            assert det_ai["model_version"] == ai_body["model_version"]

            det_cm = client.get(f"/history/records/{cm_body['prediction_id']}").json()
            assert det_cm["classification_threshold"] == 0.5
            assert det_cm["predicted_failure"] == cm_body["predicted_failure"]
            assert det_cm["model_version"] == cm_body["model_version"]

            # Verify model_version and predicted_failure filters
            h_ver = client.get(f"/history?model_version={ai_body['model_version']}").json()
            assert h_ver["total"] == 1 and h_ver["items"][0]["id"] == ai_body["prediction_id"]
            h_pf = client.get(f"/history?predicted_failure={'true' if ai_body['predicted_failure'] else 'false'}").json()
            assert h_pf["total"] >= 1
            assert all(x["id"] != legacy_id for x in h_pf["items"])
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
