"""Organization-scoped CRUD helpers — all queries enforce `organization_id`."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.db.models import Machine, PredictionRecord, SecurityAuditEvent


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Machine helpers (strictly organization-scoped)
# ---------------------------------------------------------------------------

def create_machine(
    db: Session,
    *,
    organization_id: int,
    machine_id: str,
    dataset: str,
    name: Optional[str] = None,
    machine_type: Optional[str] = None,
    created_by_user_id: Optional[int] = None,
) -> Machine:
    """Create a new machine inside `organization_id` (without committing)."""
    machine = Machine(
        organization_id=organization_id,
        machine_id=machine_id,
        dataset=dataset,
        name=name,
        machine_type=machine_type,
        created_by_user_id=created_by_user_id,
    )
    db.add(machine)
    db.flush()
    return machine


def get_or_create_machine(
    db: Session,
    *,
    organization_id: int,
    machine_id: str,
    dataset: str,
    name: Optional[str] = None,
    machine_type: Optional[str] = None,
    created_by_user_id: Optional[int] = None,
) -> Machine:
    """Return existing Machine in `organization_id`, or create it if absent."""
    machine = get_machine_by_id(db, organization_id=organization_id, machine_id=machine_id)
    if machine is None:
        machine = create_machine(
            db,
            organization_id=organization_id,
            machine_id=machine_id,
            dataset=dataset,
            name=name,
            machine_type=machine_type,
            created_by_user_id=created_by_user_id,
        )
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
    machine.last_seen_at = _utcnow()


def get_machine_by_id(
    db: Session,
    *,
    organization_id: int,
    machine_id: str,
) -> Optional[Machine]:
    """Return a single Machine row scoped to `organization_id`, or None."""
    return db.scalars(
        select(Machine).where(
            Machine.organization_id == organization_id,
            Machine.machine_id == machine_id,
        )
    ).first()


def get_machine_list(
    db: Session,
    *,
    organization_id: int,
    include_archived: bool = False,
    health_status: Optional[str] = None,
    dataset: Optional[str] = None,
    page: int = 1,
    page_size: int = 50,
) -> tuple[list[Machine], int]:
    """Return machines scoped to `organization_id`, ordered by last_seen_at desc."""
    stmt = select(Machine).where(Machine.organization_id == organization_id)
    if not include_archived:
        stmt = stmt.where(Machine.is_archived.is_(False))
    if health_status:
        stmt = stmt.where(Machine.latest_health_status == health_status)
    if dataset:
        stmt = stmt.where(Machine.dataset == dataset)

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = db.scalar(count_stmt) or 0

    stmt = (
        stmt.order_by(desc(Machine.last_seen_at), desc(Machine.id))
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    machines = list(db.scalars(stmt).all())
    return machines, total


# ---------------------------------------------------------------------------
# PredictionRecord helpers (strictly organization-scoped)
# ---------------------------------------------------------------------------

def create_prediction_record(
    db: Session,
    *,
    organization_id: int,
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
    submitted_by_user_id: Optional[int] = None,
) -> PredictionRecord:
    """Insert one organization-scoped prediction row (without committing)."""
    if machine.organization_id != organization_id:
        raise ValueError("Cross-organization machine reference rejected.")
    record = PredictionRecord(
        organization_id=organization_id,
        machine_fk=machine.id,
        machine_id=machine.machine_id,
        submitted_by_user_id=submitted_by_user_id,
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


def get_latest_prediction_for_machine(
    db: Session,
    *,
    organization_id: int,
    machine_id: str,
) -> Optional[PredictionRecord]:
    """Return the most recent PredictionRecord for `machine_id` inside `organization_id`."""
    return db.scalars(
        select(PredictionRecord)
        .where(
            PredictionRecord.organization_id == organization_id,
            PredictionRecord.machine_id == machine_id,
        )
        .order_by(desc(PredictionRecord.predicted_at), desc(PredictionRecord.id))
        .limit(1)
    ).first()


def get_prediction_history(
    db: Session,
    *,
    organization_id: int,
    machine_id: Optional[str] = None,
    dataset: Optional[str] = None,
    health_status: Optional[str] = None,
    is_anomaly: Optional[bool] = None,
    since_hours: Optional[int] = None,
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[PredictionRecord], int]:
    """Paginated, filterable query over prediction_records scoped to `organization_id`."""
    stmt = select(PredictionRecord).where(PredictionRecord.organization_id == organization_id)

    if machine_id:
        stmt = stmt.where(PredictionRecord.machine_id == machine_id)
    if dataset:
        stmt = stmt.where(PredictionRecord.dataset == dataset)
    if health_status:
        stmt = stmt.where(PredictionRecord.health_status == health_status)
    if is_anomaly is not None:
        stmt = stmt.where(PredictionRecord.is_anomaly == is_anomaly)
    if since_hours is not None:
        cutoff = _utcnow() - timedelta(hours=since_hours)
        stmt = stmt.where(PredictionRecord.predicted_at >= cutoff)

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = db.scalar(count_stmt) or 0

    stmt = (
        stmt.order_by(desc(PredictionRecord.predicted_at), desc(PredictionRecord.id))
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    records = list(db.scalars(stmt).all())
    return records, total


# ---------------------------------------------------------------------------
# SecurityAuditEvent helpers (strictly organization-scoped)
# ---------------------------------------------------------------------------

def get_audit_events(
    db: Session,
    *,
    organization_id: int,
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[SecurityAuditEvent], int]:
    """Return paginated security audit events for `organization_id`."""
    stmt = select(SecurityAuditEvent).where(
        SecurityAuditEvent.organization_id == organization_id
    )
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    stmt = (
        stmt.order_by(desc(SecurityAuditEvent.created_at), desc(SecurityAuditEvent.id))
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    return list(db.scalars(stmt).all()), total
