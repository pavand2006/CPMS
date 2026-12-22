"""Integration tests for the FastAPI serving layer.

The database dependency is overridden with an in-memory SQLite session so
these tests run without any external Postgres server.

Respects MODEL_DIR and MODEL_DIR_AI4I environment variables so tests never
need to load unverified original artifacts when runtime_artifacts/ is set.

Run:
    pytest tests/test_api.py -v
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Set test DB URL before any app imports
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.db.session import Base, get_db
from src.models.artifacts import resolve_model_dir
from src.serving.demo_fleet import seed_demo_fleet
from src.serving.main import _state, app, load_models_into_state

ACTIVE_MODEL_DIR = resolve_model_dir("models", "MODEL_DIR")
ACTIVE_MODEL_DIR_AI4I = resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")

MODELS_TRAINED = (ACTIVE_MODEL_DIR / "failure_classifier.joblib").exists()
AI4I_MODELS_TRAINED = (ACTIVE_MODEL_DIR_AI4I / "failure_classifier.joblib").exists()


# ---------------------------------------------------------------------------
# DB override: use a fresh in-memory SQLite for every test
# ---------------------------------------------------------------------------
@pytest.fixture(scope="function")
def db_session_factory():
    """Create tables in a fresh in-memory SQLite engine and override `get_db`."""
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
    with TestClient(app) as c:
        yield c
    _state.clear()


# ---------------------------------------------------------------------------
# Basic / contract tests (no models needed)
# ---------------------------------------------------------------------------
def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "models_loaded" in body
    assert "ai4i_models_loaded" in body


def test_history_empty_initially(client):
    resp = client.get("/history")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 0
    assert body["items"] == []
    assert body["page"] == 1


def test_history_pagination_params(client):
    resp = client.get("/history?page=2&page_size=5")
    assert resp.status_code == 200
    body = resp.json()
    assert body["page"] == 2
    assert body["page_size"] == 5


def test_history_filter_params(client):
    """Verify filter params are accepted without error."""
    resp = client.get("/history?dataset=ai4i&health_status=HIGH+RISK&is_anomaly=true")
    assert resp.status_code == 200


def test_machines_db_empty_initially(client):
    resp = client.get("/machines/db")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 0
    assert body["items"] == []


def test_machines_empty_initially_and_read_only(client):
    """Repeated GET /machines on empty DB must stay empty and write nothing."""
    for _ in range(3):
        resp = client.get("/machines")
        assert resp.status_code == 200
        assert resp.json() == []
    assert client.get("/history").json()["total"] == 0


def test_machine_db_not_found(client):
    resp = client.get("/machines/db/NONEXISTENT")
    assert resp.status_code == 404


def test_missing_models_readiness_with_empty_dirs(client, monkeypatch, tmp_path):
    """Verify /health and 503 behavior when MODEL_DIR/MODEL_DIR_AI4I are empty."""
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
    assert client.post("/predict", json={"machine_id": "M1", "features": {}}).status_code == 503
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
    ).status_code == 503


# ---------------------------------------------------------------------------
# Model-dependent tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_predict_requires_all_features(client):
    resp = client.post("/predict", json={"machine_id": "M-TEST", "features": {}})
    assert resp.status_code == 422


@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_predict_cmapss_response_shape(client):
    features = {f: 1.0 for f in _state["clf_features"]}
    resp = client.post("/predict", json={"machine_id": "CMAPSS-TEST", "features": features})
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


@pytest.mark.skipif(not MODELS_TRAINED, reason="C-MAPSS models not found in configured MODEL_DIR")
def test_models_info(client):
    resp = client.get("/models/info")
    assert resp.status_code == 200
    body = resp.json()
    assert "failure_classifier" in body["cmapss"]
    assert len(body["cmapss"]["classifier_leaderboard"]) >= 3


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_predict_ai4i_response_shape(client):
    resp = client.post("/predict/ai4i", json={
        "machine_id": "TEST-1",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 0,
        "type": "M",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["health_status"] in {"HIGH RISK", "MODERATE RISK", "HEALTHY"}
    assert body["rul_method"] == "tool_wear_linear_heuristic"
    assert body["rul_unit"] == "unvalidated_heuristic_estimate"
    assert "model_name" in body
    assert "prediction_id" in body


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_predict_ai4i_persisted_in_history(client):
    """After a prediction, history should contain exactly one record."""
    client.post("/predict/ai4i", json={
        "machine_id": "PERSIST-TEST",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 50,
        "type": "M",
    })
    resp = client.get("/history?machine_id=PERSIST-TEST")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    item = body["items"][0]
    assert item["machine_id"] == "PERSIST-TEST"
    assert item["dataset"] == "ai4i"
    assert item["rul_method"] == "tool_wear_linear_heuristic"
    assert item["rul_unit"] == "unvalidated_heuristic_estimate"
    assert item["shap_factors"] is not None
    assert len(item["shap_factors"]) > 0


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_machines_read_only_after_prediction(client):
    """Repeated GET /machines must not create new prediction records."""
    client.post("/predict/ai4i", json={
        "machine_id": "RO-TEST-1",
        "air_temp_k": 299.0,
        "process_temp_k": 309.0,
        "rotational_speed_rpm": 1480,
        "torque_nm": 45.0,
        "tool_wear_min": 60,
        "type": "M",
    })
    assert client.get("/history").json()["total"] == 1

    for _ in range(3):
        m_resp = client.get("/machines")
        assert m_resp.status_code == 200
        machines = m_resp.json()
        assert len(machines) == 1
        assert machines[0]["machine_id"] == "RO-TEST-1"
        assert machines[0]["is_sample"] is False

    assert client.get("/history").json()["total"] == 1


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_seed_demo_fleet_is_idempotent(client, db_session_factory):
    """Seeding twice creates 4 sample machines once and skips on repeat."""
    db = db_session_factory()
    try:
        first = seed_demo_fleet(db)
        second = seed_demo_fleet(db)
    finally:
        db.close()

    assert first == {"created": 4, "skipped": 0}
    assert second == {"created": 0, "skipped": 4}
    assert client.get("/history").json()["total"] == 4

    machines = client.get("/machines").json()
    assert len(machines) == 4
    assert all(m["is_sample"] is True for m in machines)


@pytest.mark.skipif(
    not (MODELS_TRAINED and AI4I_MODELS_TRAINED),
    reason="Both model families required",
)
def test_rul_methodology_distinction(client):
    features = {f: 1.0 for f in _state["clf_features"]}
    cm = client.post("/predict", json={"machine_id": "CM-RUL", "features": features}).json()
    ai = client.post("/predict/ai4i", json={
        "machine_id": "AI-RUL",
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,
        "rotational_speed_rpm": 1450.0,
        "torque_nm": 50.0,
        "tool_wear_min": 100.0,
        "type": "M",
    }).json()

    assert cm["rul_method"] == "trained_xgb_regressor"
    assert cm["rul_unit"] == "cycles"
    assert ai["rul_method"] == "tool_wear_linear_heuristic"
    assert ai["rul_unit"] == "unvalidated_heuristic_estimate"


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_timestamp_utc_z_consistency(client):
    pred = client.post("/predict/ai4i", json={
        "machine_id": "TS-CHECK",
        "air_temp_k": 298.5,
        "process_temp_k": 308.5,
        "rotational_speed_rpm": 1500.0,
        "torque_nm": 40.0,
        "tool_wear_min": 20.0,
        "type": "L",
    }).json()
    hist_item = client.get("/history/TS-CHECK").json()["items"][0]
    mach = client.get("/machines/db/TS-CHECK").json()

    for ts in [pred["timestamp"], hist_item["predicted_at"], mach["first_seen_at"], mach["last_seen_at"]]:
        assert ts.endswith("Z")
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        assert parsed.tzinfo is not None


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_html_like_machine_id_handled_safely_and_dashboard_escaped(client):
    xss_id = "<img src=x onerror=alert(1)>"
    resp = client.post("/predict/ai4i", json={
        "machine_id": xss_id,
        "air_temp_k": 299.0,
        "process_temp_k": 309.0,
        "rotational_speed_rpm": 1450.0,
        "torque_nm": 45.0,
        "tool_wear_min": 50.0,
        "type": "M",
    })
    assert resp.status_code == 200
    assert resp.json()["machine_id"] == xss_id
    assert client.get("/machines").json()[0]["machine_id"] == xss_id

    dash_html = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "onclick=" not in dash_html
    assert "escapeHtml(" in dash_html


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_threshold_separation_from_risk_tiers_and_metadata(client):
    """Verify binary `predicted_failure` uses `classification_threshold`, separate from risk tiers."""
    info = client.get("/models/info").json()
    assert "model_version" in info["ai4i"]
    assert "classification_threshold" in info["ai4i"]
    assert info["ai4i"]["artifact_integrity"]["verified"] is True
    # Ensure no local filesystem paths leak in /models/info
    assert "/Users/" not in str(info)

    # Normal healthy operating point -> prob < 0.70, predicted_failure False
    r_ok = client.post("/predict/ai4i", json={
        "machine_id": "THR-OK",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": 1551.0,
        "torque_nm": 42.8,
        "tool_wear_min": 10.0,
        "type": "M",
    }).json()
    assert r_ok["classification_threshold"] == info["ai4i"]["classification_threshold"]
    assert r_ok["predicted_failure"] is (r_ok["failure_probability"] >= r_ok["classification_threshold"])
    assert r_ok["explanation_method"] in {"shap_tree_explainer", "fallback_feature_importance"}
    assert r_ok["model_version"] == info["ai4i"]["model_version"]


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_predict_ai4i_machine_appears_in_db(client):
    """After a prediction, the machine should appear in /machines/db."""
    client.post("/predict/ai4i", json={
        "machine_id": "DB-MACHINE-TEST",
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,
        "rotational_speed_rpm": 1400.0,
        "torque_nm": 55.0,
        "tool_wear_min": 100,
        "type": "L",
    })
    resp = client.get("/machines/db/DB-MACHINE-TEST")
    assert resp.status_code == 200
    body = resp.json()
    assert body["machine_id"] == "DB-MACHINE-TEST"
    assert body["prediction_count"] == 1
    assert body["latest_health_status"] in {"HIGH RISK", "MODERATE RISK", "HEALTHY"}


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models not found in configured MODEL_DIR_AI4I")
def test_history_machine_id_endpoint(client):
    """GET /history/{machine_id} scopes correctly."""
    client.post("/predict/ai4i", json={
        "machine_id": "SCOPED-MACHINE",
        "air_temp_k": 299.0,
        "process_temp_k": 309.0,
        "rotational_speed_rpm": 1350,
        "torque_nm": 60.0,
        "tool_wear_min": 80,
        "type": "H",
    })
    resp = client.get("/history/SCOPED-MACHINE")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["items"][0]["machine_id"] == "SCOPED-MACHINE"

    resp2 = client.get("/history/OTHER-MACHINE")
    assert resp2.json()["total"] == 0
