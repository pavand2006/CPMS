"""Integration tests for the FastAPI serving layer.

The database dependency is overridden with an in-memory SQLite session so
these tests run without any external Postgres server.

Requires models/ to be populated first (run `python run_pipeline.py`);
model-dependent tests are skipped automatically when models are absent.

Run:
    pytest tests/test_api.py -v
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Set test DB URL before any app imports
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.serving.main import app
from src.db.session import Base, get_db

MODELS_TRAINED = (
    Path(__file__).resolve().parents[1] / "models" / "failure_classifier.joblib"
).exists()

AI4I_MODELS_TRAINED = (
    Path(__file__).resolve().parents[1] / "models_ai4i" / "failure_classifier.joblib"
).exists()


# ---------------------------------------------------------------------------
# DB override: use a fresh in-memory SQLite for every test
# ---------------------------------------------------------------------------

from sqlalchemy.pool import StaticPool
from src.db.models import Machine, PredictionRecord

@pytest.fixture(scope="function")
def db_override():
    """Create tables in a fresh in-memory SQLite engine and override the
    FastAPI `get_db` dependency for the duration of the test."""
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
    yield
    app.dependency_overrides.clear()
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def client(db_override):  # db_override injected by pytest fixture system
    with TestClient(app) as c:
        yield c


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


def test_machine_db_not_found(client):
    resp = client.get("/machines/db/NONEXISTENT")
    assert resp.status_code == 404


def test_models_info_when_models_absent(client):
    if MODELS_TRAINED:
        pytest.skip("Models present; this test targets the 503 path")
    resp = client.get("/models/info")
    assert resp.status_code == 503


# ---------------------------------------------------------------------------
# Model-dependent tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not MODELS_TRAINED, reason="run run_pipeline.py first to train models")
def test_predict_requires_all_features(client):
    resp = client.post("/predict", json={"machine_id": "M-TEST", "features": {}})
    assert resp.status_code == 422


@pytest.mark.skipif(not MODELS_TRAINED, reason="run run_pipeline.py first to train models")
def test_predict_cmapss_response_shape(client):
    from src.serving.main import _state
    features = {f: 1.0 for f in _state["clf_features"]}
    resp = client.post("/predict", json={"machine_id": "CMAPSS-TEST", "features": features})
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["health_status"] in {"HIGH RISK", "MODERATE RISK", "HEALTHY"}
    assert "estimated_rul_cycles" in body
    assert "top_contributing_factors" in body
    assert body["model_name"] is not None
    assert body["prediction_id"] is not None


@pytest.mark.skipif(not MODELS_TRAINED, reason="run run_pipeline.py first to train models")
def test_models_info(client):
    resp = client.get("/models/info")
    assert resp.status_code == 200
    body = resp.json()
    assert "failure_classifier" in body["cmapss"]
    assert len(body["cmapss"]["classifier_leaderboard"]) == 3


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="run run_pipeline_ai4i.py first")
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
    # New fields (backward-compatible)
    assert "model_name" in body
    assert "prediction_id" in body


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="run run_pipeline_ai4i.py first")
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
    assert item["shap_factors"] is not None
    assert len(item["shap_factors"]) > 0


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="run run_pipeline_ai4i.py first")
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


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="run run_pipeline_ai4i.py first")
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

    # A different machine should not appear
    resp2 = client.get("/history/OTHER-MACHINE")
    assert resp2.json()["total"] == 0
