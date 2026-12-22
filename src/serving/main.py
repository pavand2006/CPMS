"""FastAPI serving layer for the predictive maintenance platform.

Endpoints (unchanged contracts):
  GET  /health                 - service liveness
  GET  /models/info            - which models are loaded / their metrics
  POST /predict                - C-MAPSS: failure prob, RUL, anomaly, SHAP factors
  POST /predict/ai4i           - AI4I 2020: failure prob, anomaly, SHAP factors
  GET  /machines               - live fleet health snapshot (now DB-backed)
  GET  /dashboard              - serve the HTML monitoring dashboard

New endpoints (persistence layer):
  GET  /history                - paginated, filterable prediction history
  GET  /history/{machine_id}   - history for one machine
  GET  /machines/db            - all known machines from the DB with latest state
  GET  /machines/db/{machine_id} - single machine record

Run locally (no Postgres needed — falls back to SQLite):
  uvicorn src.serving.main:app --reload --port 8000

Run with Postgres (Docker Compose or env var):
  DATABASE_URL=postgresql+psycopg2://pdm:pdm@localhost:5432/pdm \\
    uvicorn src.serving.main:app --reload --port 8000
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.models.artifacts import resolve_model_dir
from src.models.explain import build_explainer, top_contributing_factors
from src.db.session import engine, get_db, Base
from src.db import crud

# ---------------------------------------------------------------------------
# Model artifact paths (configurable via MODEL_DIR and MODEL_DIR_AI4I env vars)
# ---------------------------------------------------------------------------
MODEL_DIR = resolve_model_dir("models", "MODEL_DIR")
MODEL_DIR_AI4I = resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")


def _active_model_dir() -> Path:
    return resolve_model_dir("models", "MODEL_DIR") if "MODEL_DIR" in os.environ else MODEL_DIR


def _active_model_dir_ai4i() -> Path:
    return (
        resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")
        if "MODEL_DIR_AI4I" in os.environ
        else MODEL_DIR_AI4I
    )


DASHBOARD_PATH = Path(__file__).resolve().parents[2] / "dashboard" / "index.html"
if not DASHBOARD_PATH.exists():
    DASHBOARD_PATH = Path(__file__).resolve().parents[3] / "pdm-dashboard.html"

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Predictive Maintenance API",
    description=(
        "Failure prediction, anomaly detection, RUL estimation, and SHAP "
        "explainability for industrial sensor data. All predictions are "
        "persisted to PostgreSQL (or SQLite in local/CI mode) with full "
        "history and filtering support."
    ),
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: dict = {}


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
@app.on_event("startup")
def startup():
    # 1. Ensure tables exist (idempotent — Alembic handles migrations in prod)
    Base.metadata.create_all(bind=engine)

    # 2. Load ML artifacts
    model_dir = _active_model_dir()
    model_dir_ai4i = _active_model_dir_ai4i()
    try:
        _state["clf"] = joblib.load(model_dir / "failure_classifier.joblib")
        _state["clf_features"] = joblib.load(model_dir / "failure_classifier_features.joblib")
        _state["rul_model"] = joblib.load(model_dir / "rul_regressor.joblib")
        _state["rul_features"] = joblib.load(model_dir / "rul_regressor_features.joblib")
        _state["iso"] = joblib.load(model_dir / "anomaly_detector.joblib")
        _state["iso_scaler"] = joblib.load(model_dir / "anomaly_scaler.joblib")
        _state["iso_features"] = joblib.load(model_dir / "anomaly_features.joblib")
        _state["explainer"] = build_explainer(model_dir / "failure_classifier.joblib")
        _state["clf_name"] = type(_state["clf"]).__name__
        _state["ready"] = True
    except FileNotFoundError:
        _state["ready"] = False

    try:
        _state["ai4i_clf"] = joblib.load(model_dir_ai4i / "failure_classifier.joblib")
        _state["ai4i_clf_features"] = joblib.load(model_dir_ai4i / "failure_classifier_features.joblib")
        _state["ai4i_iso"] = joblib.load(model_dir_ai4i / "anomaly_detector.joblib")
        _state["ai4i_iso_scaler"] = joblib.load(model_dir_ai4i / "anomaly_scaler.joblib")
        _state["ai4i_iso_features"] = joblib.load(model_dir_ai4i / "anomaly_features.joblib")
        _state["ai4i_explainer"] = build_explainer(model_dir_ai4i / "failure_classifier.joblib")
        _state["ai4i_clf_name"] = type(_state["ai4i_clf"]).__name__
        _state["ai4i_ready"] = True
    except FileNotFoundError:
        _state["ai4i_ready"] = False


# ---------------------------------------------------------------------------
# Pydantic schemas — request bodies (unchanged)
# ---------------------------------------------------------------------------
class SensorReading(BaseModel):
    machine_id: str = Field(..., examples=["M-1024"])
    features: dict[str, float] = Field(
        ..., description="Engineered feature vector matching the classifier's feature columns"
    )


class AI4IReading(BaseModel):
    machine_id: str = Field(..., examples=["L47181"])
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float
    type: str = Field(..., description="Product quality variant: L, M, or H")


# ---------------------------------------------------------------------------
# Pydantic schemas — response bodies (unchanged core fields + model_name)
# ---------------------------------------------------------------------------
class PredictionResponse(BaseModel):
    machine_id: str
    timestamp: str
    failure_probability: float
    health_status: str
    is_anomaly: bool
    anomaly_score: float
    estimated_rul_cycles: float
    top_contributing_factors: list[dict]
    recommended_action: str
    model_name: Optional[str] = None
    prediction_id: Optional[int] = None  # DB row id, useful for auditing


class AI4IPredictionResponse(BaseModel):
    machine_id: str
    timestamp: str
    failure_probability: float
    health_status: str
    is_anomaly: bool
    anomaly_score: float
    top_contributing_factors: list[dict]
    recommended_action: str
    model_name: Optional[str] = None
    prediction_id: Optional[int] = None
    estimated_rul_cycles: Optional[float] = None


# ---------------------------------------------------------------------------
# Pydantic schemas — history / machine endpoints (new)
# ---------------------------------------------------------------------------
class PredictionHistoryItem(BaseModel):
    id: int
    machine_id: str
    dataset: str
    failure_probability: float
    health_status: str
    is_anomaly: bool
    anomaly_score: float
    estimated_rul_cycles: Optional[float]
    recommended_action: str
    model_name: Optional[str]
    shap_factors: Optional[list[dict]]
    predicted_at: str

    class Config:
        from_attributes = True


class PredictionHistoryPage(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[PredictionHistoryItem]


class MachineRecord(BaseModel):
    machine_id: str
    dataset: str
    latest_failure_probability: Optional[float]
    latest_health_status: Optional[str]
    latest_is_anomaly: Optional[bool]
    latest_rul_cycles: Optional[float]
    latest_model_name: Optional[str]
    prediction_count: int
    first_seen_at: str
    last_seen_at: str

    class Config:
        from_attributes = True


class MachineListPage(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[MachineRecord]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _health_status(prob: float) -> str:
    if prob >= 0.7:
        return "HIGH RISK"
    if prob >= 0.35:
        return "MODERATE RISK"
    return "HEALTHY"


def _recommended_action(status: str, is_anomaly: bool) -> str:
    if status == "HIGH RISK":
        return "Schedule preventive maintenance immediately."
    if status == "MODERATE RISK" or is_anomaly:
        return "Increase monitoring frequency and inspect at next opportunity."
    return "No action needed — continue normal operation."


def _record_to_item(r) -> PredictionHistoryItem:
    return PredictionHistoryItem(
        id=r.id,
        machine_id=r.machine_id,
        dataset=r.dataset,
        failure_probability=r.failure_probability,
        health_status=r.health_status,
        is_anomaly=r.is_anomaly,
        anomaly_score=r.anomaly_score,
        estimated_rul_cycles=r.estimated_rul_cycles,
        recommended_action=r.recommended_action,
        model_name=r.model_name,
        shap_factors=r.shap_factors,
        predicted_at=r.predicted_at.isoformat() + "Z",
    )


def _machine_to_record(m) -> MachineRecord:
    return MachineRecord(
        machine_id=m.machine_id,
        dataset=m.dataset,
        latest_failure_probability=m.latest_failure_probability,
        latest_health_status=m.latest_health_status,
        latest_is_anomaly=m.latest_is_anomaly,
        latest_rul_cycles=m.latest_rul_cycles,
        latest_model_name=m.latest_model_name,
        prediction_count=m.prediction_count or 0,
        first_seen_at=m.first_seen_at.isoformat() + "Z",
        last_seen_at=m.last_seen_at.isoformat() + "Z",
    )


def _persist_prediction(
    db: Session,
    *,
    machine_id: str,
    dataset: str,
    failure_probability: float,
    health_status: str,
    is_anomaly: bool,
    anomaly_score: float,
    estimated_rul_cycles: Optional[float],
    recommended_action: str,
    model_name: Optional[str],
    shap_factors: list[dict],
    input_features: Optional[dict],
) -> int:
    """Write machine snapshot + prediction record inside one transaction.

    Returns the new PredictionRecord.id.
    """
    machine = crud.get_or_create_machine(db, machine_id=machine_id, dataset=dataset)
    crud.update_machine_snapshot(
        db,
        machine,
        failure_probability=failure_probability,
        health_status=health_status,
        is_anomaly=is_anomaly,
        rul_cycles=estimated_rul_cycles,
        model_name=model_name,
    )
    record = crud.create_prediction_record(
        db,
        machine=machine,
        dataset=dataset,
        failure_probability=failure_probability,
        health_status=health_status,
        is_anomaly=is_anomaly,
        anomaly_score=anomaly_score,
        estimated_rul_cycles=estimated_rul_cycles,
        recommended_action=recommended_action,
        model_name=model_name,
        shap_factors=shap_factors,
        input_features=input_features,
    )
    db.commit()
    db.refresh(record)
    return record.id


# ---------------------------------------------------------------------------
# Static / utility routes
# ---------------------------------------------------------------------------
@app.get("/")
@app.get("/dashboard")
def get_dashboard():
    if DASHBOARD_PATH.exists():
        return FileResponse(DASHBOARD_PATH, media_type="text/html")
    return {"message": "Predictive Maintenance API", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": _state.get("ready", False),
        "ai4i_models_loaded": _state.get("ai4i_ready", False),
    }


@app.get("/models/info")
def models_info():
    if not _state.get("ready"):
        raise HTTPException(503, "Models not loaded. Run the training pipeline first.")
    model_dir = _active_model_dir()
    model_dir_ai4i = _active_model_dir_ai4i()
    leaderboard_path = model_dir / "classifier_leaderboard.csv"
    leaderboard = (
        pd.read_csv(leaderboard_path).to_dict(orient="records")
        if leaderboard_path.exists()
        else []
    )

    ai4i_leaderboard: list = []
    if _state.get("ai4i_ready"):
        ai4i_path = model_dir_ai4i / "classifier_leaderboard.csv"
        if ai4i_path.exists():
            ai4i_leaderboard = pd.read_csv(ai4i_path).to_dict(orient="records")

    return {
        "cmapss": {
            "failure_classifier": _state.get("clf_name"),
            "rul_regressor": type(_state["rul_model"]).__name__,
            "anomaly_detector": type(_state["iso"]).__name__,
            "classifier_leaderboard": leaderboard,
        },
        "ai4i": {
            "ready": _state.get("ai4i_ready", False),
            "failure_classifier": _state.get("ai4i_clf_name"),
            "anomaly_detector": (
                type(_state["ai4i_iso"]).__name__ if _state.get("ai4i_ready") else None
            ),
            "classifier_leaderboard": ai4i_leaderboard,
        },
    }


# ---------------------------------------------------------------------------
# Prediction endpoints (now DB-connected; response contracts unchanged)
# ---------------------------------------------------------------------------
@app.post("/predict", response_model=PredictionResponse)
def predict(reading: SensorReading, db: Session = Depends(get_db)):
    if not _state.get("ready"):
        raise HTTPException(503, "Models not loaded. Run python run_pipeline.py first.")

    clf_features = _state["clf_features"]
    missing = [f for f in clf_features if f not in reading.features]
    if missing:
        raise HTTPException(422, f"Missing {len(missing)} required features, e.g. {missing[:5]}")

    X = pd.DataFrame([{f: reading.features[f] for f in clf_features}])
    prob = float(_state["clf"].predict_proba(X)[0, 1])
    status = _health_status(prob)

    X_rul = pd.DataFrame([{f: reading.features[f] for f in _state["rul_features"]}])
    rul = float(_state["rul_model"].predict(X_rul)[0])

    X_iso = pd.DataFrame([{f: reading.features[f] for f in _state["iso_features"]}])
    X_iso_scaled = _state["iso_scaler"].transform(X_iso)
    anomaly_score = float(_state["iso"].decision_function(X_iso_scaled)[0])
    is_anomaly = bool(_state["iso"].predict(X_iso_scaled)[0] == -1)

    factors = top_contributing_factors(_state["explainer"], X, top_n=4)
    action = _recommended_action(status, is_anomaly)
    model_name = _state.get("clf_name")

    pred_id = _persist_prediction(
        db,
        machine_id=reading.machine_id,
        dataset="cmapss",
        failure_probability=round(prob, 4),
        health_status=status,
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        estimated_rul_cycles=round(rul, 1),
        recommended_action=action,
        model_name=model_name,
        shap_factors=factors,
        input_features=reading.features,
    )

    return PredictionResponse(
        machine_id=reading.machine_id,
        timestamp=datetime.utcnow().isoformat(),
        failure_probability=round(prob, 4),
        health_status=status,
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        estimated_rul_cycles=round(rul, 1),
        top_contributing_factors=factors,
        recommended_action=action,
        model_name=model_name,
        prediction_id=pred_id,
    )


@app.post("/predict/ai4i", response_model=AI4IPredictionResponse)
def predict_ai4i(reading: AI4IReading, db: Session = Depends(get_db)):
    if not _state.get("ai4i_ready"):
        raise HTTPException(503, "AI4I models not loaded. Run python run_pipeline_ai4i.py first.")

    row = {
        "air_temp_k": reading.air_temp_k,
        "process_temp_k": reading.process_temp_k,
        "rotational_speed_rpm": reading.rotational_speed_rpm,
        "torque_nm": reading.torque_nm,
        "tool_wear_min": reading.tool_wear_min,
        "temp_diff_k": reading.process_temp_k - reading.air_temp_k,
        "power_w": reading.torque_nm * reading.rotational_speed_rpm * (2 * np.pi / 60),
        "wear_torque_interaction": reading.tool_wear_min * reading.torque_nm,
        "type_H": 1 if reading.type == "H" else 0,
        "type_L": 1 if reading.type == "L" else 0,
        "type_M": 1 if reading.type == "M" else 0,
    }

    clf_features = _state["ai4i_clf_features"]
    X = pd.DataFrame([{f: row.get(f, 0.0) for f in clf_features}])
    prob = float(_state["ai4i_clf"].predict_proba(X)[0, 1])
    status = _health_status(prob)

    iso_features = _state["ai4i_iso_features"]
    X_iso = pd.DataFrame([{f: row.get(f, 0.0) for f in iso_features}])
    X_iso_scaled = _state["ai4i_iso_scaler"].transform(X_iso)
    anomaly_score = float(_state["ai4i_iso"].decision_function(X_iso_scaled)[0])
    is_anomaly = bool(_state["ai4i_iso"].predict(X_iso_scaled)[0] == -1)

    factors = top_contributing_factors(_state["ai4i_explainer"], X, top_n=4)
    action = _recommended_action(status, is_anomaly)
    model_name = _state.get("ai4i_clf_name")

    # RUL approximation for AI4I (no time-series RUL model available)
    rul_approx = round(max(0.0, 250.0 - reading.tool_wear_min * 1.05), 1)

    pred_id = _persist_prediction(
        db,
        machine_id=reading.machine_id,
        dataset="ai4i",
        failure_probability=round(prob, 4),
        health_status=status,
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        estimated_rul_cycles=rul_approx,
        recommended_action=action,
        model_name=model_name,
        shap_factors=factors,
        input_features=row,
    )

    return AI4IPredictionResponse(
        machine_id=reading.machine_id,
        timestamp=datetime.utcnow().isoformat(),
        failure_probability=round(prob, 4),
        health_status=status,
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        estimated_rul_cycles=rul_approx,
        top_contributing_factors=factors,
        recommended_action=action,
        model_name=model_name,
        prediction_id=pred_id,
    )


# ---------------------------------------------------------------------------
# /machines — now DB-backed (no more hardcoded SAMPLE_FLEET)
# ---------------------------------------------------------------------------
SAMPLE_FLEET = [
    {"machine_id": "M-1024", "air_temp_k": 304.5, "process_temp_k": 313.2,
     "rotational_speed_rpm": 1280.0, "torque_nm": 68.5, "tool_wear_min": 215.0, "type": "L"},
    {"machine_id": "M-1031", "air_temp_k": 300.2, "process_temp_k": 310.1,
     "rotational_speed_rpm": 1420.0, "torque_nm": 52.0, "tool_wear_min": 145.0, "type": "M"},
    {"machine_id": "M-1007", "air_temp_k": 298.1, "process_temp_k": 308.6,
     "rotational_speed_rpm": 1551.0, "torque_nm": 42.8, "tool_wear_min": 12.0, "type": "H"},
    {"machine_id": "M-1042", "air_temp_k": 297.5, "process_temp_k": 307.8,
     "rotational_speed_rpm": 1605.0, "torque_nm": 38.2, "tool_wear_min": 25.0, "type": "L"},
]


@app.get("/machines")
def list_machines(db: Session = Depends(get_db)):
    """Live fleet health.

    If AI4I models are loaded, runs predictions for the sample fleet and
    persists them. Returns the results (DB-backed).
    """
    if not _state.get("ai4i_ready"):
        raise HTTPException(503, "AI4I models not loaded.")

    results = []
    for m in SAMPLE_FLEET:
        reading = AI4IReading(**m)
        pred = predict_ai4i(reading, db=db)
        pred_dict = pred.model_dump() if hasattr(pred, "model_dump") else pred.dict()
        results.append(pred_dict)
    return results


# ---------------------------------------------------------------------------
# NEW: Prediction history endpoints
# ---------------------------------------------------------------------------
@app.get("/history", response_model=PredictionHistoryPage)
def get_history(
    machine_id: Optional[str] = Query(None, description="Filter by machine ID"),
    dataset: Optional[str] = Query(None, description="Filter by dataset: cmapss or ai4i"),
    health_status: Optional[str] = Query(
        None, description="Filter by health status: HEALTHY, MODERATE RISK, HIGH RISK"
    ),
    is_anomaly: Optional[bool] = Query(None, description="Filter anomalies only"),
    since_hours: Optional[int] = Query(None, ge=1, description="Only predictions in the last N hours"),
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(20, ge=1, le=200, description="Items per page"),
    db: Session = Depends(get_db),
):
    """Paginated, filterable prediction history.

    All parameters are optional — omit to get the full history newest-first.
    """
    records, total = crud.get_prediction_history(
        db,
        machine_id=machine_id,
        dataset=dataset,
        health_status=health_status,
        is_anomaly=is_anomaly,
        since_hours=since_hours,
        page=page,
        page_size=page_size,
    )
    return PredictionHistoryPage(
        total=total,
        page=page,
        page_size=page_size,
        items=[_record_to_item(r) for r in records],
    )


@app.get("/history/{machine_id}", response_model=PredictionHistoryPage)
def get_machine_history(
    machine_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    db: Session = Depends(get_db),
):
    """Full prediction history for a single machine, newest first."""
    records, total = crud.get_prediction_history(
        db,
        machine_id=machine_id,
        page=page,
        page_size=page_size,
    )
    return PredictionHistoryPage(
        total=total,
        page=page,
        page_size=page_size,
        items=[_record_to_item(r) for r in records],
    )


# ---------------------------------------------------------------------------
# NEW: DB-backed machine registry endpoints
# ---------------------------------------------------------------------------
@app.get("/machines/db", response_model=MachineListPage)
def list_machines_db(
    health_status: Optional[str] = Query(None),
    dataset: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    """All machines seen by the API, with their latest prediction snapshot."""
    machines, total = crud.get_machine_list(
        db,
        health_status=health_status,
        dataset=dataset,
        page=page,
        page_size=page_size,
    )
    return MachineListPage(
        total=total,
        page=page,
        page_size=page_size,
        items=[_machine_to_record(m) for m in machines],
    )


@app.get("/machines/db/{machine_id}", response_model=MachineRecord)
def get_machine_db(machine_id: str, db: Session = Depends(get_db)):
    """Latest snapshot for a single machine."""
    machine = crud.get_machine_by_id(db, machine_id)
    if not machine:
        raise HTTPException(404, f"Machine '{machine_id}' not found in the database.")
    return _machine_to_record(machine)
