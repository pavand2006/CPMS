"""Integration tests for the FastAPI serving layer and ML inference/persistence.

Respects MODEL_DIR and MODEL_DIR_AI4I environment variables so tests never
need to load unverified original artifacts when runtime_artifacts/ is set.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, register_limiter
from src.db import crud
from src.db.session import Base, get_db
from src.models.artifacts import resolve_model_dir
from src.serving.demo_fleet import seed_demo_fleet
from src.serving.main import (
    AI4IReading,
    SensorReading,
    _state,
    app,
    load_models_into_state,
    run_ai4i_inference_and_persist,
    run_cmapss_inference_and_persist,
)

ACTIVE_MODEL_DIR = resolve_model_dir("models", "MODEL_DIR")
ACTIVE_MODEL_DIR_AI4I = resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")

MODELS_TRAINED = (ACTIVE_MODEL_DIR / "failure_classifier.joblib").exists()
AI4I_MODELS_TRAINED = (ACTIVE_MODEL_DIR_AI4I / "failure_classifier.joblib").exists()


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


@pytest.fixture
def auth_client(client):
    reg = client.post(
        "/auth/register",
        json={
            "full_name": "Test Engineer",
            "email": "tester@example.com",
            "password": "secure test passphrase 123",
            "organization_name": "Test Org",
        },
    )
    assert reg.status_code == 201
    return client, reg.json()["csrf_token"]


# ---------------------------------------------------------------------------
# Basic / contract & auth boundary tests
# ---------------------------------------------------------------------------
def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "models_loaded" in body
    assert "ai4i_models_loaded" in body


def test_unauthenticated_api_endpoints_return_401(client):
    for ep in ["/models/info", "/machines", "/machines/db", "/history", "/history/M-1024", "/machines/db/M-1024"]:
        assert client.get(ep).status_code == 401


def test_missing_models_readiness_with_empty_dirs(auth_client, monkeypatch, tmp_path):
    client, _csrf = auth_client
    empty_cm = tmp_path / "empty_cm"
    empty_ai = tmp_path / "empty_ai"
    empty_cm.mkdir()
    empty_ai.mkdir()
    monkeypatch.setenv("MODEL_DIR", str(empty_cm))
    monkeypatch.setenv("MODEL_DIR_AI4I", str(empty_ai))

    load_models_into_state()

    h = client.get("/health").json()
    assert h["models_loaded"] is False
    assert h["ai4i_models_loaded"] is False
    assert client.get("/models/info").status_code == 503


# ---------------------------------------------------------------------------
# Model-dependent tests (verified via authenticated API + internal inference layer)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_predict_requires_all_features(client, db_session_factory):
    db = db_session_factory()
    try:
        with pytest.raises(HTTPException) as exc:
            run_cmapss_inference_and_persist(SensorReading(machine_id="M-TEST", features={}), db)
        assert exc.value.status_code == 422
    finally:
        db.close()


@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_predict_cmapss_response_shape(client, db_session_factory):
    features = {f: 1.0 for f in _state["clf_features"]}
    db = db_session_factory()
    try:
        body = run_cmapss_inference_and_persist(
            SensorReading(machine_id="CMAPSS-TEST", features=features), db
        ).model_dump()
    finally:
        db.close()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["health_status"] in {"HIGH RISK", "MODERATE RISK", "HEALTHY"}
    assert "estimated_rul_cycles" in body
    assert body["rul_method"] == "trained_xgb_regressor"
    assert body["rul_unit"] == "cycles"
    assert "top_contributing_factors" in body
    assert body["model_name"] is not None
    assert body["prediction_id"] is not None


@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_models_info(auth_client):
    client, _ = auth_client
    resp = client.get("/models/info")
    assert resp.status_code == 200
    body = resp.json()
    assert "failure_classifier" in body["cmapss"]
    assert len(body["cmapss"]["classifier_leaderboard"]) >= 3


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_predict_ai4i_response_shape_and_persistence(client, db_session_factory):
    db = db_session_factory()
    try:
        body = run_ai4i_inference_and_persist(
            AI4IReading(
                machine_id="TEST-1",
                air_temp_k=298.1,
                process_temp_k=308.6,
                rotational_speed_rpm=1551,
                torque_nm=42.8,
                tool_wear_min=0,
                type="M",
            ),
            db,
        ).model_dump()
        records, total = crud.get_prediction_history(db, machine_id="TEST-1")
        machine = crud.get_machine_by_id(db, "TEST-1")
    finally:
        db.close()

    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["health_status"] in {"HIGH RISK", "MODERATE RISK", "HEALTHY"}
    assert body["rul_method"] == "tool_wear_linear_heuristic"
    assert body["rul_unit"] == "unvalidated_heuristic_estimate"
    assert total == 1
    assert records[0].shap_factors is not None and len(records[0].shap_factors) > 0
    assert machine is not None and machine.prediction_count == 1


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_seed_demo_fleet_is_idempotent(client, db_session_factory):
    db = db_session_factory()
    try:
        first = seed_demo_fleet(db)
        second = seed_demo_fleet(db)
        _, total = crud.get_prediction_history(db)
    finally:
        db.close()

    assert first == {"created": 4, "skipped": 0}
    assert second == {"created": 0, "skipped": 4}
    assert total == 4


@pytest.mark.skipif(
    not (MODELS_TRAINED and AI4I_MODELS_TRAINED),
    reason="Both model families required",
)
def test_rul_methodology_distinction_and_timestamps(client, db_session_factory):
    features = {f: 1.0 for f in _state["clf_features"]}
    db = db_session_factory()
    try:
        cm = run_cmapss_inference_and_persist(
            SensorReading(machine_id="CM-RUL", features=features), db
        ).model_dump()
        ai = run_ai4i_inference_and_persist(
            AI4IReading(
                machine_id="AI-RUL",
                air_temp_k=300.0,
                process_temp_k=310.0,
                rotational_speed_rpm=1450.0,
                torque_nm=50.0,
                tool_wear_min=100.0,
                type="M",
            ),
            db,
        ).model_dump()
    finally:
        db.close()

    assert cm["rul_method"] == "trained_xgb_regressor"
    assert cm["rul_unit"] == "cycles"
    assert ai["rul_method"] == "tool_wear_linear_heuristic"
    assert ai["rul_unit"] == "unvalidated_heuristic_estimate"
    for ts in [cm["timestamp"], ai["timestamp"]]:
        assert ts.endswith("Z")
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        assert parsed.tzinfo is not None


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_threshold_separation_and_dashboard_xss_safety(auth_client, db_session_factory):
    client, _ = auth_client
    info = client.get("/models/info").json()
    assert "model_version" in info["ai4i"]
    assert "classification_threshold" in info["ai4i"]
    assert info["ai4i"]["artifact_integrity"]["verified"] is True
    assert "/Users/" not in str(info)

    db = db_session_factory()
    try:
        r_ok = run_ai4i_inference_and_persist(
            AI4IReading(
                machine_id="<img src=x onerror=alert(1)>",
                air_temp_k=298.1,
                process_temp_k=308.6,
                rotational_speed_rpm=1551.0,
                torque_nm=42.8,
                tool_wear_min=10.0,
                type="M",
            ),
            db,
        ).model_dump()
    finally:
        db.close()

    assert r_ok["classification_threshold"] == info["ai4i"]["classification_threshold"]
    assert r_ok["predicted_failure"] is (r_ok["failure_probability"] >= r_ok["classification_threshold"])
    assert r_ok["explanation_method"] in {"shap_tree_explainer", "fallback_feature_importance"}
    assert r_ok["model_version"] == info["ai4i"]["model_version"]

    dash_html = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "onclick=" not in dash_html
    assert "escapeHtml(" in dash_html
