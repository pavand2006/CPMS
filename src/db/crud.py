"""CRUD helpers — all DB writes go through here so main.py stays thin.

All functions accept an open SQLAlchemy Session and commit nothing
themselves — the caller decides when to commit, allowing the FastAPI
dependency to commit once per request after all writes succeed.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Optional

from sqlalchemy import desc, select, func
from sqlalchemy.orm import Session

from src.db.models import Machine, PredictionRecord


# ---------------------------------------------------------------------------
# Machine helpers
# ---------------------------------------------------------------------------

def get_or_create_machine(db: Session, machine_id: str, dataset: str) -> Machine:
    """Return the existing Machine row, creating it if absent.

    Never commits — caller is responsible for session lifecycle.
    """
    stmt = select(Machine).where(Machine.machine_id == machine_id)
    machine = db.scalars(stmt).first()
    if machine is None:
        machine = Machine(machine_id=machine_id, dataset=dataset)
        db.add(machine)
        db.flush()  # get the auto-incremented id without committing
    return machine


def update_machine_snapshot(
    db: Session,
    machine: Machine,
    *,
    failure_probability: float,
    health_status: str,
    is_anomaly: bool,
    rul_cycles: Optional[float],
    model_name: Optional[str],
) -> None:
    """Overwrite the latest-state columns on an existing Machine row."""
    machine.latest_failure_probability = failure_probability
    machine.latest_health_status = health_status
    machine.latest_is_anomaly = is_anomaly
    machine.latest_rul_cycles = rul_cycles
    machine.latest_model_name = model_name
    machine.prediction_count = (machine.prediction_count or 0) + 1
    machine.last_seen_at = datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# PredictionRecord helpers
# ---------------------------------------------------------------------------

def create_prediction_record(
    db: Session,
    *,
    machine: Machine,
    dataset: str,
    failure_probability: float,
    health_status: str,
    is_anomaly: bool,
    anomaly_score: float,
    estimated_rul_cycles: Optional[float],
    recommended_action: str,
    model_name: Optional[str],
    shap_factors: Optional[list[dict]],
    input_features: Optional[dict],
) -> PredictionRecord:
    """Insert one prediction row and return it (without committing)."""
    record = PredictionRecord(
        machine_fk=machine.id,
        machine_id=machine.machine_id,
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
    db.add(record)
    return record


def get_prediction_history(
    db: Session,
    *,
    machine_id: Optional[str] = None,
    dataset: Optional[str] = None,
    health_status: Optional[str] = None,
    is_anomaly: Optional[bool] = None,
    since_hours: Optional[int] = None,
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[PredictionRecord], int]:
    """Paginated, filterable query over prediction_records.

    Returns (records, total_count).
    """
    stmt = select(PredictionRecord)

    if machine_id:
        stmt = stmt.where(PredictionRecord.machine_id == machine_id)
    if dataset:
        stmt = stmt.where(PredictionRecord.dataset == dataset)
    if health_status:
        stmt = stmt.where(PredictionRecord.health_status == health_status)
    if is_anomaly is not None:
        stmt = stmt.where(PredictionRecord.is_anomaly == is_anomaly)
    if since_hours is not None:
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=since_hours)
        stmt = stmt.where(PredictionRecord.predicted_at >= cutoff)

    # Count total before pagination
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = db.scalar(count_stmt) or 0

    # Apply ordering and pagination
    stmt = (
        stmt.order_by(desc(PredictionRecord.predicted_at))
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    records = list(db.scalars(stmt).all())
    return records, total


def get_machine_list(
    db: Session,
    *,
    health_status: Optional[str] = None,
    dataset: Optional[str] = None,
    page: int = 1,
    page_size: int = 50,
) -> tuple[list[Machine], int]:
    """Return machines with optional filters, ordered by last_seen_at desc."""
    stmt = select(Machine)
    if health_status:
        stmt = stmt.where(Machine.latest_health_status == health_status)
    if dataset:
        stmt = stmt.where(Machine.dataset == dataset)

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = db.scalar(count_stmt) or 0

    stmt = (
        stmt.order_by(desc(Machine.last_seen_at))
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    machines = list(db.scalars(stmt).all())
    return machines, total


def get_machine_by_id(db: Session, machine_id: str) -> Optional[Machine]:
    """Return a single Machine row or None."""
    return db.scalars(
        select(Machine).where(Machine.machine_id == machine_id)
    ).first()


def get_latest_prediction_for_machine(
    db: Session, machine_id: str
) -> Optional[PredictionRecord]:
    """Return the most recent PredictionRecord for `machine_id`, or None."""
    return db.scalars(
        select(PredictionRecord)
        .where(PredictionRecord.machine_id == machine_id)
        .order_by(desc(PredictionRecord.predicted_at), desc(PredictionRecord.id))
        .limit(1)
    ).first()
