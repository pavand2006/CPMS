"""Stage 07E.1 regression tests: Dedicated Manual Prediction Workspace & SHAP chart."""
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
from src.db.models import OrganizationMembership, PredictionRecord, User
from src.db.session import Base, get_db
from src.models.artifacts import resolve_model_dir
from src.serving.main import _state, app

ACTIVE_MODEL_DIR = resolve_model_dir("models", "MODEL_DIR")
ACTIVE_MODEL_DIR_AI4I = resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")
MODELS_READY = (
    (ACTIVE_MODEL_DIR / "failure_classifier.joblib").exists()
    and (ACTIVE_MODEL_DIR_AI4I / "failure_classifier.joblib").exists()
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
            "full_name": email.split("@")[0],
            "password": "StrongPassword12345!",
            "organization_name": org_name,
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


def test_stage07e1_assets_csp_and_module_invariants():
    engine, _ = _make_client_env()
    try:
        with TestClient(app) as client:
            css = client.get("/static/css/predictions.css")
            assert css.status_code == 200
            assert "text/css" in css.headers["content-type"]

            for path in [
                "/static/js/views/predictions.js",
                "/static/js/components/shap_chart.js",
            ]:
                r = client.get(path)
                assert r.status_code == 200, path
                assert "javascript" in r.headers["content-type"]
                assert "localStorage" not in r.text
                assert "sessionStorage" not in r.text
                assert "eval(" not in r.text

            app_js = client.get("/static/js/app.js").text
            assert "mountPredictionsView" in app_js

            pred_js = client.get("/static/js/views/predictions.js").text
            assert "fetchAllActiveMachines" in pred_js
            assert "Unvalidated heuristic estimate" in pred_js
            assert "do not automatically retry" in pred_js
            assert "currentOrgToken()" in pred_js

            shap_js = client.get("/static/js/components/shap_chart.js").text
            assert "shap_tree_explainer" in shap_js
            assert "fallback_feature_importance" in shap_js
            assert "shap-zero-line" in shap_js
            assert "View Table Alternative" in shap_js

            _register(client, "ui07e1@example.com", "UI07E1Org")
            dash = client.get("/dashboard")
            assert dash.status_code == 200
            assert "/static/css/predictions.css" in dash.text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_stage07e1_inference_contracts_thresholds_shap_and_rbac():
    if not MODELS_READY:
        return
    engine, TestSession = _make_client_env()
    try:
        with TestClient(app) as client:
            reg_a = _register(client, "admin_a@example.com", "OrgA07E1")
            csrf_a = reg_a["csrf_token"]
            hdr_a = {"X-CSRF-Token": csrf_a}
            org_a_id = client.get("/orgs/current").json()["id"]

            info = client.get("/models/info")
            assert info.status_code == 200
            info_json = info.json()
            assert info_json["cmapss"]["classification_threshold"] == 0.5
            assert info_json["ai4i"]["classification_threshold"] == 0.7
            cmapss_features = info_json["cmapss"]["feature_names"]
            assert info_json["cmapss"]["feature_count"] == 108
            assert len(cmapss_features) == 108

            # Register AI4I and C-MAPSS machines
            assert client.post(
                "/machines",
                json={"machine_id": "E1-AI4I", "dataset": "ai4i", "name": "Mill 1"},
                headers=hdr_a,
            ).status_code == 201
            assert client.post(
                "/machines",
                json={"machine_id": "E1-CMAPSS", "dataset": "cmapss", "name": "Engine 1"},
                headers=hdr_a,
            ).status_code == 201

            # Valid AI4I inference
            ai4i_res = client.post(
                "/predict/ai4i",
                json={
                    "machine_id": "E1-AI4I",
                    "air_temp_k": 300.0,
                    "process_temp_k": 310.0,
                    "rotational_speed_rpm": 1500.0,
                    "torque_nm": 42.0,
                    "tool_wear_min": 100.0,
                    "type": "M",
                },
                headers=hdr_a,
            )
            assert ai4i_res.status_code == 200, ai4i_res.text
            ai4i_body = ai4i_res.json()
            assert ai4i_body["classification_threshold"] == 0.7
            assert "heuristic" in ai4i_body["rul_method"].lower()
            assert ai4i_body["explanation_method"] in {"shap_tree_explainer", "fallback_feature_importance"}
            assert ai4i_body["prediction_id"] is not None

            # Invalid AI4I (missing type)
            assert client.post(
                "/predict/ai4i",
                json={
                    "machine_id": "E1-AI4I",
                    "air_temp_k": 300.0,
                    "process_temp_k": 310.0,
                    "rotational_speed_rpm": 1500.0,
                    "torque_nm": 42.0,
                    "tool_wear_min": 100.0,
                },
                headers=hdr_a,
            ).status_code == 422

            # Valid C-MAPSS inference
            cm_res = client.post(
                "/predict",
                json={
                    "machine_id": "E1-CMAPSS",
                    "features": {f: 1.0 for f in cmapss_features},
                },
                headers=hdr_a,
            )
            assert cm_res.status_code == 200, cm_res.text
            cm_body = cm_res.json()
            assert cm_body["classification_threshold"] == 0.5
            assert cm_body["rul_method"] == "trained_xgb_regressor"
            assert cm_body["rul_unit"] == "cycles"

            # Invalid C-MAPSS (missing feature) -> 422
            bad_feats = {f: 1.0 for f in cmapss_features[:-1]}
            assert client.post(
                "/predict",
                json={"machine_id": "E1-CMAPSS", "features": bad_feats},
                headers=hdr_a,
            ).status_code == 422

            # Dataset mismatch -> 422
            assert client.post(
                "/predict",
                json={"machine_id": "E1-AI4I", "features": {f: 1.0 for f in cmapss_features}},
                headers=hdr_a,
            ).status_code == 422

            # Missing CSRF -> 403
            assert client.post(
                "/predict/ai4i",
                json={
                    "machine_id": "E1-AI4I",
                    "air_temp_k": 300.0,
                    "process_temp_k": 310.0,
                    "rotational_speed_rpm": 1500.0,
                    "torque_nm": 42.0,
                    "tool_wear_min": 100.0,
                    "type": "M",
                },
            ).status_code == 403

            # Archive blocks prediction -> 409
            assert client.post("/machines/E1-AI4I/archive", headers=hdr_a).status_code == 200
            assert client.post(
                "/predict/ai4i",
                json={
                    "machine_id": "E1-AI4I",
                    "air_temp_k": 300.0,
                    "process_temp_k": 310.0,
                    "rotational_speed_rpm": 1500.0,
                    "torque_nm": 42.0,
                    "tool_wear_min": 100.0,
                    "type": "M",
                },
                headers=hdr_a,
            ).status_code == 409
            assert client.post("/machines/E1-AI4I/restore", headers=hdr_a).status_code == 200

            # Read-only GETs do not create predictions
            db = TestSession()
            try:
                before_cnt = db.query(PredictionRecord).count()
                assert client.get("/machines?status=active").status_code == 200
                assert client.get("/history/E1-AI4I").status_code == 200
                assert db.query(PredictionRecord).count() == before_cnt
            finally:
                db.close()

            # Cross-org & VIEWER/ENGINEER RBAC
            reg_b = _register(client, "user_b@example.com", "OrgB07E1")
            csrf_b = reg_b["csrf_token"]
            hdr_b = {"X-CSRF-Token": csrf_b}
            assert client.post(
                "/predict/ai4i",
                json={
                    "machine_id": "E1-AI4I",
                    "air_temp_k": 300.0,
                    "process_temp_k": 310.0,
                    "rotational_speed_rpm": 1500.0,
                    "torque_nm": 42.0,
                    "tool_wear_min": 100.0,
                    "type": "M",
                },
                headers=hdr_b,
            ).status_code == 404

            db = TestSession()
            try:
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

            assert client.post("/auth/switch-org", json={"organization_id": org_a_id}, headers=hdr_b).status_code == 200
            assert client.post(
                "/predict/ai4i",
                json={
                    "machine_id": "E1-AI4I",
                    "air_temp_k": 300.0,
                    "process_temp_k": 310.0,
                    "rotational_speed_rpm": 1500.0,
                    "torque_nm": 42.0,
                    "tool_wear_min": 100.0,
                    "type": "M",
                },
                headers=hdr_b,
            ).status_code == 403
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
