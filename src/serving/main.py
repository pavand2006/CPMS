"""FastAPI serving layer for the Cloud Predictive Maintenance System (CPMS).

Endpoints:
  GET  /                         - serve the HTML monitoring dashboard
  GET  /dashboard                - serve the HTML monitoring dashboard
  GET  /health                   - service liveness, model readiness, and version/integrity
  GET  /models/info              - loaded models, thresholds, validation & test metrics
  POST /predict                  - C-MAPSS: risk score, thresholded failure, RUL, anomaly, SHAP
  POST /predict/ai4i             - AI4I 2020: risk score, thresholded failure, heuristic RUL, anomaly, SHAP
  GET  /machines                 - read-only fleet health snapshot (DB-backed)
  GET  /history                  - paginated, filterable prediction history
  GET  /history/{machine_id}     - history for one machine
  GET  /machines/db              - all known machines from the DB with latest state
  GET  /machines/db/{machine_id} - single machine record
"""
from __future__ import annotations

import logging
import math
import mimetypes
import os
import secrets
import sys
import threading

for _env_key, _env_val in (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("LOKY_MAX_CPU_COUNT", "1"),
):
    os.environ.setdefault(_env_key, _env_val)
from contextlib import asynccontextmanager
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
from fastapi import Cookie, Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from src.auth.deps import (
    SESSION_COOKIE_NAME,
    AuthContext,
    get_allowed_origins,
    is_cookie_secure,
    require_auth,
    require_csrf,
    require_roles,
    resolve_auth_context,
)
from src.auth.rate_limit import (
    MUTATION_MAX_PER_USER,
    MUTATION_WINDOW_SECONDS,
    PREDICT_MAX_PER_USER,
    PREDICT_WINDOW_SECONDS,
    mutation_limiter,
    predict_limiter,
)
from src.auth.routes import router as auth_router
from src.db import crud
from src.db.models import Machine, SecurityAuditEvent
from src.db.session import Base, engine, get_db
from src.orgs.routes import router as orgs_router
from src.models.artifacts import resolve_model_dir
from src.models.explain import build_explainer, explainer_method, top_contributing_factors
from src.models.promote import (
    load_public_bundle_metadata,
    load_threshold_config,
    verify_bundle_integrity,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model artifact paths (configurable via MODEL_DIR and MODEL_DIR_AI4I env vars)
# ---------------------------------------------------------------------------
MODEL_DIR = resolve_model_dir("models", "MODEL_DIR")
MODEL_DIR_AI4I = resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")

SAMPLE_MACHINE_IDS: frozenset[str] = frozenset({"M-1024", "M-1031", "M-1007", "M-1042"})


def _active_model_dir() -> Path:
    return resolve_model_dir("models", "MODEL_DIR") if "MODEL_DIR" in os.environ else MODEL_DIR


def _active_model_dir_ai4i() -> Path:
    return (
        resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")
        if "MODEL_DIR_AI4I" in os.environ
        else MODEL_DIR_AI4I
    )


DASHBOARD_DIR = Path(__file__).resolve().parents[2] / "dashboard"
DASHBOARD_PATH = DASHBOARD_DIR / "index.html"
LOGIN_PATH = DASHBOARD_DIR / "login.html"
REGISTER_PATH = DASHBOARD_DIR / "register.html"
if not DASHBOARD_PATH.exists():
    DASHBOARD_PATH = Path(__file__).resolve().parents[3] / "pdm-dashboard.html"

_state: dict = {}
_cmapss_lock = threading.Lock()
_ai4i_lock = threading.Lock()


def _default_explanation_method() -> str:
    try:
        import shap  # noqa: F401
        return "shap_tree_explainer"
    except ImportError:
        return "fallback_feature_importance"


def _ensure_cmapss_models() -> None:
    if "clf" in _state and "rul_model" in _state and "iso" in _state and "iso_scaler" in _state:
        return
    with _cmapss_lock:
        if "clf" in _state and "rul_model" in _state and "iso" in _state and "iso_scaler" in _state:
            return
        model_dir = _state.get("cmapss_model_dir") or _active_model_dir()
        _state["clf"] = joblib.load(model_dir / "failure_classifier.joblib")
        _state["rul_model"] = joblib.load(model_dir / "rul_regressor.joblib")
        _state["iso"] = joblib.load(model_dir / "anomaly_detector.joblib")
        _state["iso_scaler"] = joblib.load(model_dir / "anomaly_scaler.joblib")
        _state["clf_name"] = type(_state["clf"]).__name__


def _ensure_cmapss_explainer():
    _ensure_cmapss_models()
    if "explainer" in _state:
        return _state["explainer"]
    with _cmapss_lock:
        if "explainer" not in _state:
            exp = build_explainer(model=_state["clf"])
            _state["explainer"] = exp
            _state["cmapss_explanation_method"] = explainer_method(exp)
        return _state["explainer"]


def _ensure_ai4i_models() -> None:
    if "ai4i_clf" in _state and "ai4i_iso" in _state and "ai4i_iso_scaler" in _state:
        return
    with _ai4i_lock:
        if "ai4i_clf" in _state and "ai4i_iso" in _state and "ai4i_iso_scaler" in _state:
            return
        model_dir_ai4i = _state.get("ai4i_model_dir") or _active_model_dir_ai4i()
        _state["ai4i_clf"] = joblib.load(model_dir_ai4i / "failure_classifier.joblib")
        _state["ai4i_iso"] = joblib.load(model_dir_ai4i / "anomaly_detector.joblib")
        _state["ai4i_iso_scaler"] = joblib.load(model_dir_ai4i / "anomaly_scaler.joblib")
        _state["ai4i_clf_name"] = type(_state["ai4i_clf"]).__name__


def _ensure_ai4i_explainer():
    _ensure_ai4i_models()
    if "ai4i_explainer" in _state:
        return _state["ai4i_explainer"]
    with _ai4i_lock:
        if "ai4i_explainer" not in _state:
            exp = build_explainer(model=_state["ai4i_clf"])
            _state["ai4i_explainer"] = exp
            _state["ai4i_explanation_method"] = explainer_method(exp)
        return _state["ai4i_explainer"]


# ---------------------------------------------------------------------------
# Model loading & lifespan
# ---------------------------------------------------------------------------
def load_models_into_state() -> None:
    """Reset and load lightweight C-MAPSS and AI4I metadata; lazy-load heavy binaries on demand."""
    _state.clear()
    model_dir = _active_model_dir()
    model_dir_ai4i = _active_model_dir_ai4i()

    try:
        integrity = verify_bundle_integrity(model_dir, require_freeze_manifest=False)
        for req in ("failure_classifier.joblib", "rul_regressor.joblib", "anomaly_detector.joblib", "anomaly_scaler.joblib"):
            if not (model_dir / req).is_file():
                raise FileNotFoundError(f"Missing required artifact: {model_dir / req}")
        thr_cfg = load_threshold_config(model_dir)
        cm_meta = load_public_bundle_metadata(model_dir)
        _state["cmapss_model_dir"] = model_dir
        _state["clf_features"] = joblib.load(model_dir / "failure_classifier_features.joblib")
        _state["rul_features"] = joblib.load(model_dir / "rul_regressor_features.joblib")
        _state["iso_features"] = joblib.load(model_dir / "anomaly_features.joblib")
        _state["clf_name"] = (cm_meta.get("training_metadata") or {}).get("selected_classifier", "XGBClassifier")
        _state["cmapss_threshold"] = thr_cfg["selected_threshold"]
        _state["cmapss_threshold_source"] = thr_cfg["source"]
        _state["cmapss_integrity"] = integrity
        _state["cmapss_version"] = integrity["model_version"]
        _state["cmapss_explanation_method"] = _default_explanation_method()
        _state["cmapss_metadata"] = cm_meta
        _state["ready"] = True
    except FileNotFoundError as exc:
        logger.warning("C-MAPSS models/config incomplete in %s: %s", model_dir, exc)
        _state["ready"] = False
    except Exception as exc:
        logger.exception("Failed to load C-MAPSS models from %s: %s", model_dir, exc)
        _state["ready"] = False
        _state["cmapss_load_error"] = str(exc)

    try:
        ai_integrity = verify_bundle_integrity(model_dir_ai4i, require_freeze_manifest=False)
        for req in ("failure_classifier.joblib", "anomaly_detector.joblib", "anomaly_scaler.joblib"):
            if not (model_dir_ai4i / req).is_file():
                raise FileNotFoundError(f"Missing required artifact: {model_dir_ai4i / req}")
        ai_thr_cfg = load_threshold_config(model_dir_ai4i)
        ai_meta = load_public_bundle_metadata(model_dir_ai4i)
        _state["ai4i_model_dir"] = model_dir_ai4i
        _state["ai4i_clf_features"] = joblib.load(
            model_dir_ai4i / "failure_classifier_features.joblib"
        )
        _state["ai4i_iso_features"] = joblib.load(model_dir_ai4i / "anomaly_features.joblib")
        _state["ai4i_clf_name"] = (ai_meta.get("training_metadata") or {}).get("selected_classifier", "LGBMClassifier")
        _state["ai4i_threshold"] = ai_thr_cfg["selected_threshold"]
        _state["ai4i_threshold_source"] = ai_thr_cfg["source"]
        _state["ai4i_integrity"] = ai_integrity
        _state["ai4i_version"] = ai_integrity["model_version"]
        _state["ai4i_explanation_method"] = _default_explanation_method()
        _state["ai4i_metadata"] = ai_meta
        _state["ai4i_ready"] = True
    except FileNotFoundError as exc:
        logger.warning("AI4I models/config incomplete in %s: %s", model_dir_ai4i, exc)
        _state["ai4i_ready"] = False
    except Exception as exc:
        logger.exception("Failed to load AI4I models from %s: %s", model_dir_ai4i, exc)
        _state["ai4i_ready"] = False
        _state["ai4i_load_error"] = str(exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    load_models_into_state()
    yield
    _state.clear()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
_IS_PRODUCTION = os.environ.get("ENVIRONMENT", "development").strip().lower() == "production"

app = FastAPI(
    title="Predictive Maintenance API",
    description=(
        "Failure risk scoring, thresholded failure classification, anomaly detection, "
        "RUL estimation, and SHAP explainability for industrial sensor data."
    ),
    version="2.1.0",
    lifespan=lifespan,
    docs_url=None if _IS_PRODUCTION else "/docs",
    redoc_url=None if _IS_PRODUCTION else "/redoc",
    openapi_url=None if _IS_PRODUCTION else "/openapi.json",
)
_allowed_origins = get_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=bool(_allowed_origins),
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
)
app.include_router(auth_router)
app.include_router(orgs_router)

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")

STATIC_DIR = DASHBOARD_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_NO_STORE_PREFIXES = ("/machines", "/fleet", "/history", "/models", "/orgs", "/audit-events")


@app.exception_handler(RequestValidationError)
async def _safe_validation_exception_handler(_request: Request, exc: RequestValidationError):
    def _sanitize(obj):
        if isinstance(obj, float) and not math.isfinite(obj):
            return str(obj)
        if isinstance(obj, BaseException):
            return str(obj)
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize(v) for v in obj]
        return obj

    return JSONResponse(status_code=422, content={"detail": _sanitize(exc.errors())})


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("X-Frame-Options", "DENY")

    if os.getenv("ENVIRONMENT", "development").strip().lower() == "production" and is_cookie_secure():
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")

    path = request.url.path
    if path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "public, max-age=300")
    elif not path.startswith(("/docs", "/redoc", "/openapi.json")):
        response.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
    if path.startswith(_NO_STORE_PREFIXES):
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("Pragma", "no-cache")
    return response


def _serve_html_with_nonce(path: Path) -> HTMLResponse:
    nonce = secrets.token_urlsafe(16)
    html = path.read_text(encoding="utf-8")
    html = html.replace("<script>", f'<script nonce="{nonce}">', 1)
    resp = HTMLResponse(content=html, status_code=200)
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Content-Security-Policy"] = (
        f"default-src 'self'; script-src 'self' 'nonce-{nonce}'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'none'; object-src 'none'; "
        "base-uri 'self'; form-action 'self'"
    )
    return resp


def _enforce_rate_limit(limiter, key: str, *, limit: int, window_seconds: int) -> None:
    allowed, retry_after = limiter.check(key, limit=limit, window_seconds=window_seconds)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please slow down and try again.",
            headers={"Retry-After": str(retry_after)},
        )
    limiter.record(key, window_seconds=window_seconds)


# ---------------------------------------------------------------------------
# Pydantic schemas — request bodies
# ---------------------------------------------------------------------------
class SensorReading(BaseModel):
    machine_id: str = Field(..., min_length=1, max_length=64, examples=["M-1024"])
    features: dict[str, float] = Field(
        ...,
        max_length=128,
        description="Engineered feature vector matching the classifier's feature columns",
    )

    @field_validator("machine_id")
    @classmethod
    def _clean_id(cls, v: str) -> str:
        return _validate_machine_identifier(v)

    @field_validator("features")
    @classmethod
    def _validate_finite_features(cls, v: dict[str, float]) -> dict[str, float]:
        if len(v) > 128:
            raise ValueError("features must not exceed 128 entries")
        for k, val in v.items():
            if not isinstance(k, str) or len(k) > 64:
                raise ValueError("Invalid feature name")
            if not math.isfinite(val):
                raise ValueError(f"Feature '{k}' must be a finite number")
        return v


class AI4IReading(BaseModel):
    machine_id: str = Field(..., min_length=1, max_length=64, examples=["L47181"])
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float
    type: Literal["L", "M", "H"] = Field(..., description="Product quality variant: L, M, or H")

    @field_validator("machine_id")
    @classmethod
    def _clean_id(cls, v: str) -> str:
        return _validate_machine_identifier(v)

    @field_validator(
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    )
    @classmethod
    def _validate_finite_sensor(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Sensor reading must be a finite number")
        return v


# ---------------------------------------------------------------------------
# Pydantic schemas — response bodies
# ---------------------------------------------------------------------------
class PredictionResponse(BaseModel):
    machine_id: str
    timestamp: str
    failure_probability: float
    classification_threshold: float
    predicted_failure: bool
    health_status: str
    is_anomaly: bool
    anomaly_score: float
    estimated_rul_cycles: float
    rul_method: str = "trained_xgb_regressor"
    rul_unit: str = "cycles"
    top_contributing_factors: list[dict]
    explanation_method: str
    recommended_action: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    prediction_id: Optional[int] = None


class AI4IPredictionResponse(BaseModel):
    machine_id: str
    timestamp: str
    failure_probability: float
    classification_threshold: float
    predicted_failure: bool
    health_status: str
    is_anomaly: bool
    anomaly_score: float
    top_contributing_factors: list[dict]
    explanation_method: str
    recommended_action: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    prediction_id: Optional[int] = None
    estimated_rul_cycles: Optional[float] = None
    rul_method: str = "tool_wear_linear_heuristic"
    rul_unit: str = "unvalidated_heuristic_estimate"


# ---------------------------------------------------------------------------
# Pydantic schemas — history / machine endpoints
# ---------------------------------------------------------------------------
class PredictionHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: str
    machine_name: Optional[str] = None
    machine_is_archived: bool = False
    dataset: str
    failure_probability: float
    health_status: str
    is_anomaly: bool
    anomaly_score: float
    estimated_rul_cycles: Optional[float]
    rul_method: str
    rul_unit: str
    recommended_action: str
    model_name: Optional[str]
    classification_threshold: Optional[float] = None
    predicted_failure: Optional[bool] = None
    model_version: Optional[str] = None
    explanation_method: Optional[str] = None
    shap_factors: Optional[list[dict]]
    predicted_at: str


class PredictionDetailResponse(PredictionHistoryItem):
    input_features: Optional[dict] = None


class HistorySummary(BaseModel):
    total_records: int
    anomaly_flagged_records: int
    distinct_machines: int


class PredictionHistoryPage(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[PredictionHistoryItem]
    summary: Optional[HistorySummary] = None


def _validate_machine_identifier(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("machine_id must not be blank")
    if any(ch in cleaned for ch in ("/", "\\", "?", "#", "%")) or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("machine_id contains unsupported characters")
    return cleaned


class MachineCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(..., min_length=1, max_length=64, examples=["M-1024"])
    dataset: Literal["cmapss", "ai4i"]
    name: Optional[str] = Field(default=None, max_length=120)
    machine_type: Optional[str] = Field(default=None, max_length=64)
    manufacturer: Optional[str] = Field(default=None, max_length=128)
    model_number: Optional[str] = Field(default=None, max_length=128)
    location: Optional[str] = Field(default=None, max_length=128)
    description: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("machine_id")
    @classmethod
    def _clean_machine_id(cls, v: str) -> str:
        return _validate_machine_identifier(v)

    @field_validator("name", "machine_type", "manufacturer", "model_number", "location", "description")
    @classmethod
    def _clean_optional_text(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        stripped = v.strip()
        return stripped or None

    @model_validator(mode="after")
    def _check_dataset_machine_type(self) -> "MachineCreateRequest":
        if self.dataset == "ai4i" and self.machine_type is not None:
            if self.machine_type not in {"L", "M", "H"}:
                raise ValueError("AI4I machine_type must be one of: L, M, H")
        return self


class MachineUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(default=None, max_length=120)
    machine_type: Optional[str] = Field(default=None, max_length=64)
    manufacturer: Optional[str] = Field(default=None, max_length=128)
    model_number: Optional[str] = Field(default=None, max_length=128)
    location: Optional[str] = Field(default=None, max_length=128)
    description: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("name", "machine_type", "manufacturer", "model_number", "location", "description")
    @classmethod
    def _clean_optional_text(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        stripped = v.strip()
        return stripped or None

    @model_validator(mode="after")
    def _require_non_empty_update(self) -> "MachineUpdateRequest":
        if not self.model_fields_set:
            raise ValueError("At least one updatable field must be provided")
        return self


class MachineRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    organization_id: int
    machine_id: str
    dataset: str
    name: Optional[str] = None
    machine_type: Optional[str] = None
    manufacturer: Optional[str] = None
    model_number: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    is_archived: bool = False
    created_by_user_id: Optional[int] = None
    archived_by_user_id: Optional[int] = None
    created_at: str
    updated_at: Optional[str] = None
    archived_at: Optional[str] = None
    evaluation_state: Literal["NOT_EVALUATED", "EVALUATED"]
    latest_failure_probability: Optional[float]
    latest_predicted_failure: Optional[bool] = None
    latest_classification_threshold: Optional[float] = None
    latest_health_status: Optional[str]
    latest_is_anomaly: Optional[bool]
    latest_rul_cycles: Optional[float]
    rul_method: str
    rul_unit: str
    is_sample: bool = False
    latest_model_name: Optional[str]
    latest_model_version: Optional[str] = None
    latest_prediction_at: Optional[str] = None
    prediction_count: int
    first_seen_at: str
    last_seen_at: str


class MachineDetailResponse(MachineRecord):
    latest_prediction: Optional[PredictionHistoryItem] = None


class FleetSummaryResponse(BaseModel):
    organization_id: int
    total_machines: int
    active_machines: int
    archived_machines: int
    active_not_evaluated: int
    active_low_risk: int
    active_moderate_risk: int
    active_high_risk: int
    active_anomaly_flagged: int
    total_predictions: int
    total_predictions_includes_archived: bool
    latest_prediction_at: Optional[str] = None
    risk_score_disclaimer: str


class AttentionMachineListResponse(BaseModel):
    organization_id: int
    total_eligible: int
    limit: int
    ranking_policy: str
    machines: list[MachineRecord]


class MachineListPage(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[MachineRecord]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _format_utc_iso(dt: Optional[datetime]) -> str:
    if dt is None:
        return _utcnow_iso()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _rul_metadata_for_dataset(dataset: str) -> tuple[str, str]:
    if dataset == "cmapss":
        return "trained_xgb_regressor", "cycles"
    return "tool_wear_linear_heuristic", "unvalidated_heuristic_estimate"


def _health_status(prob: float) -> str:
    """Operational risk tier based on model-estimated risk score (uncalibrated)."""
    if prob >= 0.7:
        return "HIGH RISK"
    if prob >= 0.35:
        return "MODERATE RISK"
    return "HEALTHY"


def _recommended_action(status: str, is_anomaly: bool) -> str:
    if status == "HIGH RISK":
        return "Elevated model-estimated risk detected. Prioritize inspection by qualified maintenance personnel."
    if status == "MODERATE RISK" or is_anomaly:
        return "Moderate model-estimated risk or anomalous telemetry detected. Inspect at the next scheduled maintenance window."
    return "Model-estimated risk is below the configured alert threshold. Continue scheduled inspections and routine maintenance."


def _record_to_item(
    r,
    *,
    machine_name: Optional[str] = None,
    machine_is_archived: bool = False,
) -> PredictionHistoryItem:
    rul_method, rul_unit = _rul_metadata_for_dataset(r.dataset)
    expl_method = None
    if isinstance(r.shap_factors, list) and len(r.shap_factors) > 0 and isinstance(r.shap_factors[0], dict):
        expl_method = r.shap_factors[0].get("method")
    return PredictionHistoryItem(
        id=r.id,
        machine_id=r.machine_id,
        machine_name=machine_name,
        machine_is_archived=machine_is_archived,
        dataset=r.dataset,
        failure_probability=r.failure_probability,
        health_status=r.health_status,
        is_anomaly=r.is_anomaly,
        anomaly_score=r.anomaly_score,
        estimated_rul_cycles=r.estimated_rul_cycles,
        rul_method=rul_method,
        rul_unit=rul_unit,
        recommended_action=r.recommended_action,
        model_name=r.model_name,
        classification_threshold=r.classification_threshold,
        predicted_failure=r.predicted_failure,
        model_version=r.model_version,
        explanation_method=expl_method,
        shap_factors=r.shap_factors,
        predicted_at=_format_utc_iso(r.predicted_at),
    )


def _machine_to_record(m) -> MachineRecord:
    rul_method, rul_unit = _rul_metadata_for_dataset(m.dataset)
    evaluated = (m.prediction_count or 0) > 0
    return MachineRecord(
        id=m.id,
        organization_id=m.organization_id,
        machine_id=m.machine_id,
        dataset=m.dataset,
        name=m.name,
        machine_type=m.machine_type,
        manufacturer=m.manufacturer,
        model_number=m.model_number,
        location=m.location,
        description=m.description,
        is_archived=bool(m.is_archived),
        created_by_user_id=m.created_by_user_id,
        archived_by_user_id=m.archived_by_user_id,
        created_at=_format_utc_iso(m.first_seen_at),
        updated_at=_format_utc_iso(m.updated_at) if m.updated_at else None,
        archived_at=_format_utc_iso(m.archived_at) if m.archived_at else None,
        evaluation_state="EVALUATED" if evaluated else "NOT_EVALUATED",
        latest_failure_probability=m.latest_failure_probability if evaluated else None,
        latest_predicted_failure=m.latest_predicted_failure if evaluated else None,
        latest_classification_threshold=m.latest_classification_threshold if evaluated else None,
        latest_health_status=m.latest_health_status if evaluated else None,
        latest_is_anomaly=m.latest_is_anomaly if evaluated else None,
        latest_rul_cycles=m.latest_rul_cycles if evaluated else None,
        rul_method=rul_method,
        rul_unit=rul_unit,
        is_sample=m.machine_id in SAMPLE_MACHINE_IDS,
        latest_model_name=m.latest_model_name if evaluated else None,
        latest_model_version=m.latest_model_version if evaluated else None,
        latest_prediction_at=_format_utc_iso(m.latest_prediction_at) if (evaluated and m.latest_prediction_at) else None,
        prediction_count=m.prediction_count or 0,
        first_seen_at=_format_utc_iso(m.first_seen_at),
        last_seen_at=_format_utc_iso(m.last_seen_at),
    )


def _require_registered_machine_for_prediction(
    db: Session,
    *,
    organization_id: int,
    machine_id: str,
    expected_dataset: str,
) -> Machine:
    """Validate that the target machine is registered in the org, active, and matches dataset."""
    machine = crud.get_machine_by_id(
        db,
        organization_id=organization_id,
        machine_id=machine_id,
    )
    if machine is None:
        raise HTTPException(
            status_code=404,
            detail=f"Machine '{machine_id}' is not registered in this organization",
        )
    if machine.is_archived:
        raise HTTPException(
            status_code=409,
            detail=f"Machine '{machine_id}' is archived and cannot accept predictions",
        )
    if machine.dataset != expected_dataset:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Machine '{machine_id}' is registered for dataset '{machine.dataset}', "
                f"not '{expected_dataset}'"
            ),
        )
    return machine


def _persist_prediction(
    db: Session,
    *,
    organization_id: int,
    machine: Machine,
    dataset: str,
    failure_probability: float,
    predicted_failure: Optional[bool] = None,
    classification_threshold: Optional[float] = None,
    health_status: str,
    is_anomaly: bool,
    anomaly_score: float,
    estimated_rul_cycles: Optional[float],
    recommended_action: str,
    model_name: Optional[str],
    model_version: Optional[str] = None,
    shap_factors: list[dict],
    input_features: Optional[dict],
    submitted_by_user_id: Optional[int] = None,
) -> int:
    """Revalidate archive status and persist machine snapshot + prediction atomically."""
    crud.begin_immediate_write_tx(db)
    stmt = select(Machine).where(
        Machine.id == machine.id,
        Machine.organization_id == organization_id,
    )
    if db.bind is not None and db.bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update()
    locked_machine = db.scalars(stmt).first()
    if locked_machine is None:
        db.rollback()
        raise HTTPException(
            status_code=404,
            detail=f"Machine '{machine.machine_id}' is not registered in this organization",
        )
    db.refresh(locked_machine)
    if locked_machine.is_archived:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail=f"Machine '{locked_machine.machine_id}' is archived and cannot accept predictions",
        )

    prediction_ts = datetime.now(timezone.utc).replace(tzinfo=None)
    crud.update_machine_snapshot(
        db,
        locked_machine,
        failure_probability=failure_probability,
        health_status=health_status,
        is_anomaly=is_anomaly,
        rul_cycles=estimated_rul_cycles,
        model_name=model_name,
        predicted_failure=predicted_failure,
        classification_threshold=classification_threshold,
        model_version=model_version,
        prediction_at=prediction_ts,
    )
    record = crud.create_prediction_record(
        db,
        organization_id=organization_id,
        machine=locked_machine,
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
        submitted_by_user_id=submitted_by_user_id,
        classification_threshold=classification_threshold,
        predicted_failure=predicted_failure,
        model_version=model_version,
    )
    db.commit()
    db.refresh(record)
    return record.id


def run_ai4i_inference_and_persist(
    reading: AI4IReading,
    db: Session,
    *,
    organization_id: int,
    submitted_by_user_id: Optional[int] = None,
    is_sample: bool = False,
) -> AI4IPredictionResponse:
    """Run AI4I inference, apply configured threshold, compute heuristic RUL, and persist."""
    if not _state.get("ai4i_ready"):
        raise HTTPException(503, "AI4I models not loaded. Run python run_pipeline_ai4i.py first.")

    machine = _require_registered_machine_for_prediction(
        db,
        organization_id=organization_id,
        machine_id=reading.machine_id,
        expected_dataset="ai4i",
    )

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

    _ensure_ai4i_models()
    clf_features = _state["ai4i_clf_features"]
    X = pd.DataFrame([{f: row.get(f, 0.0) for f in clf_features}])
    prob = float(_state["ai4i_clf"].predict_proba(X)[0, 1])
    thr = float(_state.get("ai4i_threshold", 0.5))
    predicted_failure = bool(prob >= thr)
    status = _health_status(prob)

    iso_features = _state["ai4i_iso_features"]
    X_iso = pd.DataFrame([{f: row.get(f, 0.0) for f in iso_features}])
    X_iso_scaled = _state["ai4i_iso_scaler"].transform(X_iso)
    anomaly_score = float(_state["ai4i_iso"].decision_function(X_iso_scaled)[0])
    is_anomaly = bool(_state["ai4i_iso"].predict(X_iso_scaled)[0] == -1)

    factors = top_contributing_factors(_ensure_ai4i_explainer(), X, top_n=4)
    action = _recommended_action(status, is_anomaly)
    if is_sample:
        action = f"[Sample Fleet] {action}"
    model_name = _state.get("ai4i_clf_name")
    model_version = _state.get("ai4i_version")
    exp_method = _state.get("ai4i_explanation_method", "shap_tree_explainer")

    # Unvalidated linear tool-wear heuristic (AI4I has no time-series RUL model)
    rul_approx = round(max(0.0, 250.0 - reading.tool_wear_min * 1.05), 1)
    rul_method, rul_unit = _rul_metadata_for_dataset("ai4i")

    pred_id = _persist_prediction(
        db,
        organization_id=organization_id,
        machine=machine,
        dataset="ai4i",
        failure_probability=round(prob, 4),
        predicted_failure=predicted_failure,
        classification_threshold=thr,
        health_status=status,
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        estimated_rul_cycles=rul_approx,
        recommended_action=action,
        model_name=model_name,
        model_version=model_version,
        shap_factors=factors,
        input_features=row,
        submitted_by_user_id=submitted_by_user_id,
    )

    return AI4IPredictionResponse(
        machine_id=reading.machine_id,
        timestamp=_utcnow_iso(),
        failure_probability=round(prob, 4),
        classification_threshold=thr,
        predicted_failure=predicted_failure,
        health_status=status,
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        estimated_rul_cycles=rul_approx,
        rul_method=rul_method,
        rul_unit=rul_unit,
        top_contributing_factors=factors,
        explanation_method=exp_method,
        recommended_action=action,
        model_name=model_name,
        model_version=model_version,
        prediction_id=pred_id,
    )


# ---------------------------------------------------------------------------
# Static / utility routes
# ---------------------------------------------------------------------------
@app.get("/login")
def get_login_page():
    if LOGIN_PATH.exists():
        return _serve_html_with_nonce(LOGIN_PATH)
    raise HTTPException(404, "Login page not found.")


@app.get("/register")
def get_register_page():
    if REGISTER_PATH.exists():
        return _serve_html_with_nonce(REGISTER_PATH)
    raise HTTPException(404, "Registration page not found.")


@app.get("/")
@app.get("/dashboard")
def get_dashboard(
    db: Session = Depends(get_db),
    cpms_session: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
):
    if resolve_auth_context(db, cpms_session) is None:
        return RedirectResponse(url="/login", status_code=302)
    if DASHBOARD_PATH.exists():
        return _serve_html_with_nonce(DASHBOARD_PATH)
    return {"message": "Predictive Maintenance API", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": _state.get("ready", False),
        "ai4i_models_loaded": _state.get("ai4i_ready", False),
    }


@app.get("/models/info")
def models_info(_ctx: AuthContext = Depends(require_auth)):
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

    cm_meta = _state.get("cmapss_metadata", {})
    ai_meta = _state.get("ai4i_metadata", {})

    return {
        "cmapss": {
            "dataset_family": "NASA C-MAPSS FD001",
            "ready": _state.get("ready", False),
            "model_version": _state.get("cmapss_version"),
            "failure_classifier": _state.get("clf_name"),
            "classification_threshold": _state.get("cmapss_threshold"),
            "threshold_source": _state.get("cmapss_threshold_source"),
            "feature_count": len(_state.get("clf_features") or []),
            "feature_names": list(_state.get("clf_features") or []),
            "rul_regressor": type(_state["rul_model"]).__name__ if "rul_model" in _state else "XGBRegressor",
            "rul_provenance": "trained_xgb_regressor (target capped at 130 cycles)",
            "anomaly_detector": type(_state["iso"]).__name__ if "iso" in _state else "IsolationForest",
            "explanation_method": _state.get("cmapss_explanation_method"),
            "artifact_integrity": _state.get("cmapss_integrity"),
            "classifier_leaderboard": leaderboard,
            "validation_metrics": cm_meta.get("validation_comparison"),
            "independent_test_metrics": cm_meta.get("independent_test_metrics"),
            "training_metadata": cm_meta.get("training_metadata"),
        },
        "ai4i": {
            "dataset_family": "AI4I 2020",
            "ready": _state.get("ai4i_ready", False),
            "model_version": _state.get("ai4i_version"),
            "failure_classifier": _state.get("ai4i_clf_name"),
            "classification_threshold": _state.get("ai4i_threshold"),
            "threshold_source": _state.get("ai4i_threshold_source"),
            "feature_count": len(_state.get("ai4i_clf_features") or []),
            "feature_names": list(_state.get("ai4i_clf_features") or []),
            "rul_regressor": None,
            "rul_provenance": "unvalidated_linear_heuristic (no trained AI4I RUL model)",
            "anomaly_detector": (
                (type(_state["ai4i_iso"]).__name__ if "ai4i_iso" in _state else "IsolationForest")
                if _state.get("ai4i_ready")
                else None
            ),
            "explanation_method": _state.get("ai4i_explanation_method"),
            "artifact_integrity": _state.get("ai4i_integrity"),
            "classifier_leaderboard": ai4i_leaderboard,
            "validation_metrics": ai_meta.get("validation_comparison"),
            "independent_test_metrics": ai_meta.get("independent_test_metrics"),
            "training_metadata": ai_meta.get("training_metadata"),
        },
    }


# ---------------------------------------------------------------------------
# Prediction endpoints (internal functions preserved; HTTP routes fail closed until Stage 06C)
# ---------------------------------------------------------------------------
_STAGE06C_UNAVAILABLE_DETAIL = (
    "Operational machine and prediction routes are temporarily unavailable "
    "until Stage 06C implements organization-scoped tenant isolation."
)


def run_cmapss_inference_and_persist(
    reading: SensorReading,
    db: Session,
    *,
    organization_id: int,
    submitted_by_user_id: Optional[int] = None,
) -> PredictionResponse:
    if not _state.get("ready"):
        raise HTTPException(503, "Models not loaded. Run python run_pipeline.py first.")

    machine = _require_registered_machine_for_prediction(
        db,
        organization_id=organization_id,
        machine_id=reading.machine_id,
        expected_dataset="cmapss",
    )

    clf_features = _state["clf_features"]
    missing = [f for f in clf_features if f not in reading.features]
    if missing:
        raise HTTPException(422, f"Missing {len(missing)} required features, e.g. {missing[:5]}")

    _ensure_cmapss_models()
    X = pd.DataFrame([{f: reading.features[f] for f in clf_features}])
    prob = float(_state["clf"].predict_proba(X)[0, 1])
    thr = float(_state.get("cmapss_threshold", 0.5))
    predicted_failure = bool(prob >= thr)
    status = _health_status(prob)

    X_rul = pd.DataFrame([{f: reading.features[f] for f in _state["rul_features"]}])
    rul = max(0.0, float(_state["rul_model"].predict(X_rul)[0]))

    X_iso = pd.DataFrame([{f: reading.features[f] for f in _state["iso_features"]}])
    X_iso_scaled = _state["iso_scaler"].transform(X_iso)
    anomaly_score = float(_state["iso"].decision_function(X_iso_scaled)[0])
    is_anomaly = bool(_state["iso"].predict(X_iso_scaled)[0] == -1)

    factors = top_contributing_factors(_ensure_cmapss_explainer(), X, top_n=4)
    action = _recommended_action(status, is_anomaly)
    model_name = _state.get("clf_name")
    model_version = _state.get("cmapss_version")
    exp_method = _state.get("cmapss_explanation_method", "shap_tree_explainer")
    rul_method, rul_unit = _rul_metadata_for_dataset("cmapss")

    pred_id = _persist_prediction(
        db,
        organization_id=organization_id,
        machine=machine,
        dataset="cmapss",
        failure_probability=round(prob, 4),
        predicted_failure=predicted_failure,
        classification_threshold=thr,
        health_status=status,
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        estimated_rul_cycles=round(rul, 1),
        recommended_action=action,
        model_name=model_name,
        model_version=model_version,
        shap_factors=factors,
        input_features=reading.features,
        submitted_by_user_id=submitted_by_user_id,
    )

    return PredictionResponse(
        machine_id=reading.machine_id,
        timestamp=_utcnow_iso(),
        failure_probability=round(prob, 4),
        classification_threshold=thr,
        predicted_failure=predicted_failure,
        health_status=status,
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        estimated_rul_cycles=round(rul, 1),
        rul_method=rul_method,
        rul_unit=rul_unit,
        top_contributing_factors=factors,
        explanation_method=exp_method,
        recommended_action=action,
        model_name=model_name,
        model_version=model_version,
        prediction_id=pred_id,
    )


@app.post("/machines", response_model=MachineRecord, status_code=201)
def register_machine(
    payload: MachineCreateRequest,
    ctx: AuthContext = Depends(require_csrf),
    _role_ctx: AuthContext = Depends(require_roles("ADMIN", "ENGINEER")),
    db: Session = Depends(get_db),
):
    """Register a machine within the caller's active organization (ADMIN/ENGINEER)."""
    _enforce_rate_limit(
        mutation_limiter,
        f"machine_reg:u{ctx.user.id}",
        limit=MUTATION_MAX_PER_USER,
        window_seconds=MUTATION_WINDOW_SECONDS,
    )
    existing = crud.get_machine_by_id(
        db,
        organization_id=ctx.organization.id,
        machine_id=payload.machine_id,
    )
    if existing is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Machine '{payload.machine_id}' already exists in this organization",
        )
    try:
        machine = crud.create_machine(
            db,
            organization_id=ctx.organization.id,
            machine_id=payload.machine_id,
            dataset=payload.dataset,
            name=payload.name,
            machine_type=payload.machine_type,
            manufacturer=payload.manufacturer,
            model_number=payload.model_number,
            location=payload.location,
            description=payload.description,
            created_by_user_id=ctx.user.id,
        )
        db.flush()
        db.add(
            SecurityAuditEvent(
                event_type="machine_registered",
                actor_user_id=ctx.user.id,
                organization_id=ctx.organization.id,
                target_type="machine",
                target_id=payload.machine_id,
                details={"dataset": payload.dataset},
                created_at=datetime.now(timezone.utc),
            )
        )
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail=f"Machine '{payload.machine_id}' already exists in this organization",
        )
    db.refresh(machine)
    return _machine_to_record(machine)


@app.post("/predict", response_model=PredictionResponse)
def predict(
    reading: SensorReading,
    ctx: AuthContext = Depends(require_csrf),
    _role_ctx: AuthContext = Depends(require_roles("ADMIN", "ENGINEER")),
    db: Session = Depends(get_db),
):
    _enforce_rate_limit(
        predict_limiter,
        f"predict:u{ctx.user.id}",
        limit=PREDICT_MAX_PER_USER,
        window_seconds=PREDICT_WINDOW_SECONDS,
    )
    return run_cmapss_inference_and_persist(
        reading,
        db,
        organization_id=ctx.organization.id,
        submitted_by_user_id=ctx.user.id,
    )


@app.post("/predict/ai4i", response_model=AI4IPredictionResponse)
def predict_ai4i(
    reading: AI4IReading,
    ctx: AuthContext = Depends(require_csrf),
    _role_ctx: AuthContext = Depends(require_roles("ADMIN", "ENGINEER")),
    db: Session = Depends(get_db),
):
    _enforce_rate_limit(
        predict_limiter,
        f"predict:u{ctx.user.id}",
        limit=PREDICT_MAX_PER_USER,
        window_seconds=PREDICT_WINDOW_SECONDS,
    )
    return run_ai4i_inference_and_persist(
        reading,
        db,
        organization_id=ctx.organization.id,
        submitted_by_user_id=ctx.user.id,
    )


# ---------------------------------------------------------------------------
# /machines & /fleet/summary — read-only organization-scoped listings
# ---------------------------------------------------------------------------
@app.get("/machines")
def list_machines(
    search: Optional[str] = Query(None, max_length=128),
    status: Optional[Literal["active", "archived", "all"]] = Query("active"),
    health_status: Optional[str] = Query(None),
    dataset: Optional[Literal["cmapss", "ai4i"]] = Query(None),
    is_anomaly: Optional[bool] = Query(None),
    not_evaluated: Optional[bool] = Query(None),
    sort_by: Literal["name", "created_at", "latest_prediction_at", "latest_risk_score", "last_seen_at"] = Query("last_seen_at"),
    sort_order: Literal["asc", "desc"] = Query("desc"),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """Read-only organization-scoped machine summary with search, filter, sort, and pagination."""
    machines, total = crud.get_machine_list(
        db,
        organization_id=ctx.organization.id,
        status=status,
        search=search,
        health_status=health_status,
        dataset=dataset,
        is_anomaly=is_anomaly,
        not_evaluated=not_evaluated,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
    )
    items = []
    for m in machines:
        rec = _machine_to_record(m).model_dump()
        rec["health_status"] = rec["latest_health_status"]
        rec["failure_probability"] = rec["latest_failure_probability"]
        rec["is_anomaly"] = rec["latest_is_anomaly"]
        rec["estimated_rul_cycles"] = rec["latest_rul_cycles"]
        items.append(rec)
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "machines": items,
    }


@app.get("/fleet/summary", response_model=FleetSummaryResponse)
def get_fleet_summary(
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """Return read-only organization-scoped fleet health and prediction counts."""
    summary = crud.get_fleet_summary(db, organization_id=ctx.organization.id)
    latest_ts = summary["latest_prediction_at"]
    return FleetSummaryResponse(
        **{
            **summary,
            "latest_prediction_at": _format_utc_iso(latest_ts) if latest_ts else None,
            "risk_score_disclaimer": (
                "Classifier risk scores are uncalibrated model estimates and do not represent "
                "verified real-world failure probabilities."
            ),
        }
    )


@app.get("/fleet/attention", response_model=AttentionMachineListResponse)
def get_fleet_attention(
    limit: int = Query(10, ge=1, le=50),
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """Return bounded, deterministic organization-scoped equipment attention candidates."""
    machines, total_eligible = crud.get_attention_machines(
        db,
        organization_id=ctx.organization.id,
        limit=limit,
    )
    return AttentionMachineListResponse(
        organization_id=ctx.organization.id,
        total_eligible=total_eligible,
        limit=limit,
        ranking_policy=(
            "Rule-based operational ranking: HIGH RISK > MODERATE RISK > anomaly-flagged HEALTHY, "
            "then anomaly flag, latest_prediction_at DESC, machine_id ASC. Raw scores across AI4I "
            "and C-MAPSS are uncalibrated and not directly cross-comparable."
        ),
        machines=[_machine_to_record(m) for m in machines],
    )


# ---------------------------------------------------------------------------
# Prediction history endpoints (organization-scoped, read-only)
# ---------------------------------------------------------------------------
@app.get("/history", response_model=PredictionHistoryPage)
def get_history(
    machine_id: Optional[str] = Query(None, description="Filter by machine ID"),
    search: Optional[str] = Query(None, max_length=128, description="Search by machine ID or name"),
    dataset: Optional[str] = Query(None, description="Filter by dataset: cmapss or ai4i"),
    health_status: Optional[str] = Query(
        None, description="Filter by health status: HEALTHY, MODERATE RISK, HIGH RISK"
    ),
    is_anomaly: Optional[bool] = Query(None, description="Filter anomalies only"),
    predicted_failure: Optional[bool] = Query(None, description="Filter by stored predicted failure decision"),
    model_version: Optional[str] = Query(None, max_length=64, description="Filter by stored model version"),
    since_hours: Optional[int] = Query(None, ge=1, description="Only predictions in the last N hours"),
    date_from: Optional[date] = Query(None, description="Inclusive UTC start date (YYYY-MM-DD)"),
    date_to: Optional[date] = Query(None, description="Inclusive UTC end date (YYYY-MM-DD)"),
    sort_order: Literal["desc", "asc"] = Query("desc", description="Sort by predicted_at desc or asc"),
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(20, ge=1, le=200, description="Items per page"),
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    if date_from is not None and date_to is not None and date_from > date_to:
        raise HTTPException(status_code=422, detail="date_from must not be after date_to")
    dt_from = datetime.combine(date_from, time.min) if date_from is not None else None
    dt_to = datetime.combine(date_to, time.max) if date_to is not None else None
    rows, total, summary = crud.get_prediction_history_page(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
        search=search,
        dataset=dataset,
        health_status=health_status,
        is_anomaly=is_anomaly,
        predicted_failure=predicted_failure,
        model_version=model_version,
        since_hours=since_hours,
        date_from=dt_from,
        date_to=dt_to,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
    )
    return PredictionHistoryPage(
        total=total,
        page=page,
        page_size=page_size,
        items=[_record_to_item(r, machine_name=mname, machine_is_archived=march) for r, mname, march in rows],
        summary=HistorySummary(**summary),
    )


@app.get("/history/records/{prediction_id}", response_model=PredictionDetailResponse)
def get_history_record_detail(
    prediction_id: int,
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    found = crud.get_prediction_record_by_id(
        db,
        organization_id=ctx.organization.id,
        prediction_id=prediction_id,
    )
    if found is None:
        raise HTTPException(status_code=404, detail=f"Prediction record '{prediction_id}' not found")
    r, mname, march = found
    item = _record_to_item(r, machine_name=mname, machine_is_archived=march)
    return PredictionDetailResponse(
        **item.model_dump(),
        input_features=r.input_features,
    )


@app.get("/history/{machine_id}", response_model=PredictionHistoryPage)
def get_machine_history(
    machine_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    machine = crud.get_machine_by_id(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
    )
    if machine is None:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found")
    rows, total, summary = crud.get_prediction_history_page(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
        page=page,
        page_size=page_size,
    )
    return PredictionHistoryPage(
        total=total,
        page=page,
        page_size=page_size,
        items=[_record_to_item(r, machine_name=mname, machine_is_archived=march) for r, mname, march in rows],
        summary=HistorySummary(**summary),
    )


# ---------------------------------------------------------------------------
# DB-backed machine registry endpoints (organization-scoped, read-only)
# ---------------------------------------------------------------------------
@app.get("/machines/db", response_model=MachineListPage)
def list_machines_db(
    search: Optional[str] = Query(None, max_length=128),
    status: Optional[Literal["active", "archived", "all"]] = Query("active"),
    health_status: Optional[str] = Query(None),
    dataset: Optional[Literal["cmapss", "ai4i"]] = Query(None),
    is_anomaly: Optional[bool] = Query(None),
    not_evaluated: Optional[bool] = Query(None),
    sort_by: Literal["name", "created_at", "latest_prediction_at", "latest_risk_score", "last_seen_at"] = Query("last_seen_at"),
    sort_order: Literal["asc", "desc"] = Query("desc"),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    machines, total = crud.get_machine_list(
        db,
        organization_id=ctx.organization.id,
        status=status,
        search=search,
        health_status=health_status,
        dataset=dataset,
        is_anomaly=is_anomaly,
        not_evaluated=not_evaluated,
        sort_by=sort_by,
        sort_order=sort_order,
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
def get_machine_db(
    machine_id: str,
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    machine = crud.get_machine_by_id(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
    )
    if machine is None:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found")
    return _machine_to_record(machine)


@app.get("/machines/{machine_id}", response_model=MachineDetailResponse)
def get_machine_detail(
    machine_id: str,
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """Return organization-scoped machine metadata and latest prediction details."""
    machine = crud.get_machine_by_id(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
    )
    if machine is None:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found")
    latest = crud.get_latest_prediction_for_machine(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
    )
    base = _machine_to_record(machine).model_dump()
    return MachineDetailResponse(
        **base,
        latest_prediction=_record_to_item(latest) if latest is not None else None,
    )


@app.patch("/machines/{machine_id}", response_model=MachineRecord)
def update_machine(
    machine_id: str,
    payload: MachineUpdateRequest,
    ctx: AuthContext = Depends(require_csrf),
    _role_ctx: AuthContext = Depends(require_roles("ADMIN", "ENGINEER")),
    db: Session = Depends(get_db),
):
    """Update mutable metadata on an active machine (ADMIN/ENGINEER)."""
    machine = crud.get_machine_by_id(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
    )
    if machine is None:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found")
    if machine.is_archived:
        raise HTTPException(
            status_code=409,
            detail=f"Machine '{machine_id}' is archived and cannot be edited until restored",
        )
    updates = payload.model_dump(exclude_unset=True)
    if (
        "machine_type" in updates
        and updates["machine_type"] is not None
        and machine.dataset == "ai4i"
        and updates["machine_type"] not in {"L", "M", "H"}
    ):
        raise HTTPException(
            status_code=422,
            detail="AI4I machine_type must be one of: L, M, H",
        )
    crud.update_machine_metadata(db, machine, updates=updates)
    db.add(
        SecurityAuditEvent(
            event_type="machine_updated",
            actor_user_id=ctx.user.id,
            organization_id=ctx.organization.id,
            target_type="machine",
            target_id=machine_id,
            details={"updated_fields": sorted(updates.keys())},
            created_at=datetime.now(timezone.utc),
        )
    )
    db.commit()
    db.refresh(machine)
    return _machine_to_record(machine)


@app.post("/machines/{machine_id}/archive", response_model=MachineRecord)
def archive_machine_endpoint(
    machine_id: str,
    ctx: AuthContext = Depends(require_csrf),
    _role_ctx: AuthContext = Depends(require_roles("ADMIN", "ENGINEER")),
    db: Session = Depends(get_db),
):
    """Archive an active machine while preserving historical predictions (ADMIN/ENGINEER)."""
    crud.begin_immediate_write_tx(db)
    machine = crud.get_machine_by_id(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
    )
    if machine is None:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found")
    if machine.is_archived:
        raise HTTPException(
            status_code=409,
            detail=f"Machine '{machine_id}' is already archived",
        )
    crud.archive_machine(db, machine, archived_by_user_id=ctx.user.id)
    db.add(
        SecurityAuditEvent(
            event_type="machine_archived",
            actor_user_id=ctx.user.id,
            organization_id=ctx.organization.id,
            target_type="machine",
            target_id=machine_id,
            details={"archived": True},
            created_at=datetime.now(timezone.utc),
        )
    )
    db.commit()
    db.refresh(machine)
    return _machine_to_record(machine)


@app.post("/machines/{machine_id}/restore", response_model=MachineRecord)
def restore_machine_endpoint(
    machine_id: str,
    ctx: AuthContext = Depends(require_csrf),
    _role_ctx: AuthContext = Depends(require_roles("ADMIN", "ENGINEER")),
    db: Session = Depends(get_db),
):
    """Restore an archived machine back to active status (ADMIN/ENGINEER)."""
    crud.begin_immediate_write_tx(db)
    machine = crud.get_machine_by_id(
        db,
        organization_id=ctx.organization.id,
        machine_id=machine_id,
    )
    if machine is None:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found")
    if not machine.is_archived:
        raise HTTPException(
            status_code=409,
            detail=f"Machine '{machine_id}' is not archived",
        )
    crud.restore_machine(db, machine)
    db.add(
        SecurityAuditEvent(
            event_type="machine_restored",
            actor_user_id=ctx.user.id,
            organization_id=ctx.organization.id,
            target_type="machine",
            target_id=machine_id,
            details={"restored": True},
            created_at=datetime.now(timezone.utc),
        )
    )
    db.commit()
    db.refresh(machine)
    return _machine_to_record(machine)
