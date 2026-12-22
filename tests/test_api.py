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
    _state,
    app,
    load_models_into_state,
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
    payload = reg.json()
    return client, payload["csrf_token"], payload["active_organization"]["id"]


def _register_machine(client: TestClient, csrf: str, machine_id: str, dataset: str) -> None:
    resp = client.post(
        "/machines",
        json={"machine_id": machine_id, "dataset": dataset},
        headers={"X-CSRF-Token": csrf},
    )
    assert resp.status_code == 201, resp.text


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
    client, csrf, _ = auth_client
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

    _register_machine(client, csrf, "M-MISS-CM", "cmapss")
    _register_machine(client, csrf, "M-MISS-AI", "ai4i")
    assert client.post(
        "/predict",
        json={"machine_id": "M-MISS-CM", "features": {}},
        headers={"X-CSRF-Token": csrf},
    ).status_code == 503
    assert client.post(
        "/predict/ai4i",
        json={
            "machine_id": "M-MISS-AI",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rotational_speed_rpm": 1500.0,
            "torque_nm": 40.0,
            "tool_wear_min": 10.0,
            "type": "M",
        },
        headers={"X-CSRF-Token": csrf},
    ).status_code == 503


# ---------------------------------------------------------------------------
# Restored Stage 05C HTTP API & read-only GET regression tests
# ---------------------------------------------------------------------------
def test_history_empty_initially(auth_client):
    client, _, _ = auth_client
    resp = client.get("/history")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 0
    assert body["items"] == []


def test_history_pagination_params(auth_client):
    client, _, _ = auth_client
    assert client.get("/history?page=0").status_code == 422
    assert client.get("/history?page_size=201").status_code == 422
    resp = client.get("/history?page=1&page_size=10")
    assert resp.status_code == 200


def test_history_filter_params(auth_client):
    client, _, _ = auth_client
    resp = client.get("/history?dataset=ai4i&health_status=HIGH%20RISK&is_anomaly=true&since_hours=24")
    assert resp.status_code == 200


def test_machines_db_empty_initially(auth_client):
    client, _, _ = auth_client
    resp = client.get("/machines/db")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 0
    assert body["items"] == []


def test_machines_empty_initially_and_read_only(auth_client):
    client, _, _ = auth_client
    for _ in range(3):
        resp = client.get("/machines")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 0
        assert body["machines"] == []
    assert client.get("/history").json()["total"] == 0


def test_machine_db_not_found(auth_client):
    client, _, _ = auth_client
    assert client.get("/machines/db/DOES-NOT-EXIST").status_code == 404
    assert client.get("/history/DOES-NOT-EXIST").status_code == 404


# ---------------------------------------------------------------------------
# Model-dependent HTTP API & ML regression tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_predict_requires_all_features(auth_client):
    client, csrf, _ = auth_client
    _register_machine(client, csrf, "M-TEST", "cmapss")
    resp = client.post(
        "/predict",
        json={"machine_id": "M-TEST", "features": {}},
        headers={"X-CSRF-Token": csrf},
    )
    assert resp.status_code == 422


@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_predict_cmapss_response_shape(auth_client):
    client, csrf, _ = auth_client
    _register_machine(client, csrf, "CMAPSS-TEST", "cmapss")
    features = {f: 1.0 for f in _state["clf_features"]}
    resp = client.post(
        "/predict",
        json={"machine_id": "CMAPSS-TEST", "features": features},
        headers={"X-CSRF-Token": csrf},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["health_status"] in {"HIGH RISK", "MODERATE RISK", "HEALTHY"}
    assert "estimated_rul_cycles" in body
    assert body["rul_method"] == "trained_xgb_regressor"
    assert body["rul_unit"] == "cycles"
    assert "top_contributing_factors" in body
    assert body["model_name"] is not None
    assert body["prediction_id"] is not None
    assert body["classification_threshold"] == pytest.approx(0.5)


@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_models_info(auth_client):
    client, _, _ = auth_client
    resp = client.get("/models/info")
    assert resp.status_code == 200
    body = resp.json()
    assert "failure_classifier" in body["cmapss"]
    assert len(body["cmapss"]["classifier_leaderboard"]) >= 3


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_predict_ai4i_response_shape_and_persistence(auth_client):
    client, csrf, _ = auth_client
    _register_machine(client, csrf, "TEST-1", "ai4i")
    resp = client.post(
        "/predict/ai4i",
        json={
            "machine_id": "TEST-1",
            "air_temp_k": 298.1,
            "process_temp_k": 308.6,
            "rotational_speed_rpm": 1551,
            "torque_nm": 42.8,
            "tool_wear_min": 0,
            "type": "M",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["health_status"] in {"HIGH RISK", "MODERATE RISK", "HEALTHY"}
    assert body["rul_method"] == "tool_wear_linear_heuristic"
    assert body["rul_unit"] == "unvalidated_heuristic_estimate"
    assert len(body["top_contributing_factors"]) > 0
    assert body["prediction_id"] is not None


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_predict_ai4i_persisted_in_history(auth_client):
    client, csrf, _ = auth_client
    _register_machine(client, csrf, "AI4I-HIST-1", "ai4i")
    pred_resp = client.post(
        "/predict/ai4i",
        json={
            "machine_id": "AI4I-HIST-1",
            "air_temp_k": 300.5,
            "process_temp_k": 310.2,
            "rotational_speed_rpm": 1450,
            "torque_nm": 55.0,
            "tool_wear_min": 160,
            "type": "M",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert pred_resp.status_code == 200

    hist = client.get("/history").json()
    assert hist["total"] == 1
    assert hist["items"][0]["machine_id"] == "AI4I-HIST-1"
    assert hist["items"][0]["dataset"] == "ai4i"
    assert len(hist["items"][0]["shap_factors"]) > 0


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_machines_read_only_after_prediction(auth_client):
    client, csrf, _ = auth_client
    _register_machine(client, csrf, "RO-1", "ai4i")
    client.post(
        "/predict/ai4i",
        json={
            "machine_id": "RO-1",
            "air_temp_k": 299.0,
            "process_temp_k": 309.0,
            "rotational_speed_rpm": 1500,
            "torque_nm": 45.0,
            "tool_wear_min": 25,
            "type": "L",
        },
        headers={"X-CSRF-Token": csrf},
    )
    before = client.get("/history").json()["total"]
    for _ in range(3):
        m_resp = client.get("/machines")
        assert m_resp.status_code == 200
        assert m_resp.json()["total"] == 1
    after = client.get("/history").json()["total"]
    assert before == after == 1


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_predict_ai4i_machine_appears_in_db(auth_client):
    client, csrf, _ = auth_client
    _register_machine(client, csrf, "DB-APPEAR-1", "ai4i")
    client.post(
        "/predict/ai4i",
        json={
            "machine_id": "DB-APPEAR-1",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rotational_speed_rpm": 1480,
            "torque_nm": 48.0,
            "tool_wear_min": 50,
            "type": "M",
        },
        headers={"X-CSRF-Token": csrf},
    )
    db_list = client.get("/machines/db").json()
    assert db_list["total"] == 1
    assert db_list["items"][0]["machine_id"] == "DB-APPEAR-1"
    assert db_list["items"][0]["prediction_count"] == 1

    one = client.get("/machines/db/DB-APPEAR-1")
    assert one.status_code == 200
    assert one.json()["machine_id"] == "DB-APPEAR-1"


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_history_machine_id_endpoint(auth_client):
    client, csrf, _ = auth_client
    _register_machine(client, csrf, "HM-1", "ai4i")
    _register_machine(client, csrf, "HM-2", "ai4i")
    for mid in ["HM-1", "HM-2"]:
        client.post(
            "/predict/ai4i",
            json={
                "machine_id": mid,
                "air_temp_k": 298.5,
                "process_temp_k": 308.5,
                "rotational_speed_rpm": 1520,
                "torque_nm": 40.0,
                "tool_wear_min": 20,
                "type": "M",
            },
            headers={"X-CSRF-Token": csrf},
        )
    hm1 = client.get("/history/HM-1").json()
    assert hm1["total"] == 1
    assert hm1["items"][0]["machine_id"] == "HM-1"


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_seed_demo_fleet_is_idempotent(auth_client, db_session_factory):
    _, _, org_id = auth_client
    db = db_session_factory()
    try:
        first = seed_demo_fleet(db, organization_id=org_id)
        second = seed_demo_fleet(db, organization_id=org_id)
        _, total = crud.get_prediction_history(db, organization_id=org_id)
    finally:
        db.close()

    assert first == {"created": 4, "skipped": 0}
    assert second == {"created": 0, "skipped": 4}
    assert total == 4


@pytest.mark.skipif(
    not (MODELS_TRAINED and AI4I_MODELS_TRAINED),
    reason="Both model families required",
)
def test_rul_methodology_distinction_and_timestamps(auth_client):
    client, csrf, _ = auth_client
    _register_machine(client, csrf, "CM-RUL", "cmapss")
    _register_machine(client, csrf, "AI-RUL", "ai4i")
    features = {f: 1.0 for f in _state["clf_features"]}
    cm = client.post(
        "/predict",
        json={"machine_id": "CM-RUL", "features": features},
        headers={"X-CSRF-Token": csrf},
    ).json()
    ai = client.post(
        "/predict/ai4i",
        json={
            "machine_id": "AI-RUL",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rotational_speed_rpm": 1450.0,
            "torque_nm": 50.0,
            "tool_wear_min": 100.0,
            "type": "M",
        },
        headers={"X-CSRF-Token": csrf},
    ).json()

    assert cm["rul_method"] == "trained_xgb_regressor"
    assert cm["rul_unit"] == "cycles"
    assert ai["rul_method"] == "tool_wear_linear_heuristic"
    assert ai["rul_unit"] == "unvalidated_heuristic_estimate"
    for ts in [cm["timestamp"], ai["timestamp"]]:
        assert ts.endswith("Z")
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        assert parsed.tzinfo is not None


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_threshold_separation_and_dashboard_xss_safety(auth_client):
    client, csrf, _ = auth_client
    info = client.get("/models/info").json()
    assert "model_version" in info["ai4i"]
    assert "classification_threshold" in info["ai4i"]
    assert info["ai4i"]["artifact_integrity"]["verified"] is True
    assert "/Users/" not in str(info)

    xss_id = "<img src=x onerror=alert(1)>"
    _register_machine(client, csrf, xss_id, "ai4i")
    r_ok = client.post(
        "/predict/ai4i",
        json={
            "machine_id": xss_id,
            "air_temp_k": 298.1,
            "process_temp_k": 308.6,
            "rotational_speed_rpm": 1551.0,
            "torque_nm": 42.8,
            "tool_wear_min": 10.0,
            "type": "M",
        },
        headers={"X-CSRF-Token": csrf},
    ).json()

    assert r_ok["classification_threshold"] == info["ai4i"]["classification_threshold"]
    assert r_ok["predicted_failure"] is (r_ok["failure_probability"] >= r_ok["classification_threshold"])
    assert r_ok["explanation_method"] in {"shap_tree_explainer", "fallback_feature_importance"}
    assert r_ok["model_version"] == info["ai4i"]["model_version"]

    dash_html = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text(encoding="utf-8")
    utils_js = (Path(__file__).resolve().parents[1] / "dashboard" / "static" / "js" / "utils.js").read_text(encoding="utf-8")
    assert "onclick=" not in dash_html
    assert "escapeHtml(" in utils_js


def test_dashboard_empty_fleet_and_not_evaluated_machine_contract(auth_client):
    client, csrf, _ = auth_client

    # Authenticated GET /machines on a fresh organization returns 200 with empty list
    m_empty = client.get("/machines")
    assert m_empty.status_code == 200
    assert m_empty.json() == {"total": 0, "page": 1, "page_size": 50, "machines": []}

    # Registering a machine with no predictions yet yields null health_status (not HEALTHY)
    reg = client.post(
        "/machines",
        json={"machine_id": "M-FIRST-01", "dataset": "ai4i", "name": "First Machine"},
        headers={"X-CSRF-Token": csrf},
    )
    assert reg.status_code == 201
    reg_body = reg.json()
    assert reg_body["prediction_count"] == 0
    assert reg_body["latest_health_status"] is None
    assert reg_body["latest_failure_probability"] is None

    m_after = client.get("/machines")
    assert m_after.status_code == 200
    assert m_after.json()["total"] == 1
    assert m_after.json()["machines"][0]["health_status"] is None

    # Authenticated GET /dashboard serves fresh HTML without stale caching
    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "no-store" in dash_resp.headers.get("cache-control", "")

    dash_html = dash_resp.text
    assert "/static/js/app.js" in dash_html
    compat_js = (Path(__file__).resolve().parents[1] / "dashboard" / "static" / "js" / "views" / "legacy_compat.js").read_text(encoding="utf-8")
    assert "Welcome to CPMS" in compat_js
    assert "Your organization has no registered machines yet." in compat_js
    assert "Not Evaluated" in compat_js
    assert "Access Denied (HTTP 403)" in (Path(__file__).resolve().parents[1] / "dashboard" / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "Server Error (HTTP " in (Path(__file__).resolve().parents[1] / "dashboard" / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "No machine records found in backend" not in compat_js
    assert "No Stored Machine Predictions Yet" not in compat_js
