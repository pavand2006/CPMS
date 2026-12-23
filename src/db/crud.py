"""Organization-scoped CRUD helpers — all queries enforce `organization_id`."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import asc, case, desc, func, or_, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from src.db.models import Machine, PredictionRecord, SecurityAuditEvent


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def begin_immediate_write_tx(db: Session, *, max_attempts: int = 8) -> None:
    """Acquire an immediate write lock on SQLite to linearize read-modify-write checks."""
    if db.bind is not None and db.bind.dialect.name == "sqlite":
        if db.in_transaction():
            db.commit()
        for attempt in range(max_attempts):
            try:
                db.connection().exec_driver_sql("BEGIN IMMEDIATE")
                return
            except OperationalError as exc:
                if "locked" in str(exc).lower() and attempt < max_attempts - 1:
                    db.rollback()
                    time.sleep(0.015 * (attempt + 1))
                    continue
                raise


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
    manufacturer: Optional[str] = None,
    model_number: Optional[str] = None,
    location: Optional[str] = None,
    description: Optional[str] = None,
    created_by_user_id: Optional[int] = None,
) -> Machine:
    """Create a new machine inside `organization_id` (without committing)."""
    now = _utcnow()
    machine = Machine(
        organization_id=organization_id,
        machine_id=machine_id,
        dataset=dataset,
        name=name,
        machine_type=machine_type,
        manufacturer=manufacturer,
        model_number=model_number,
        location=location,
        description=description,
        created_by_user_id=created_by_user_id,
        first_seen_at=now,
        last_seen_at=now,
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
    predicted_failure: Optional[bool] = None,
    classification_threshold: Optional[float] = None,
    model_version: Optional[str] = None,
    prediction_at: Optional[datetime] = None,
) -> None:
    """Update machine snapshot if `prediction_at` is not older than `latest_prediction_at`."""
    ts = (prediction_at.astimezone(timezone.utc).replace(tzinfo=None) if prediction_at and prediction_at.tzinfo else prediction_at) or _utcnow()
    machine.prediction_count = (machine.prediction_count or 0) + 1
    if machine.latest_prediction_at is None or ts >= machine.latest_prediction_at:
        machine.latest_failure_probability = failure_probability
        machine.latest_predicted_failure = predicted_failure
        machine.latest_classification_threshold = classification_threshold
        machine.latest_health_status = health_status
        machine.latest_is_anomaly = is_anomaly
        machine.latest_rul_cycles = rul_cycles
        machine.latest_model_name = model_name
        machine.latest_model_version = model_version
        machine.latest_prediction_at = ts
    if machine.last_seen_at is None or ts >= machine.last_seen_at:
        machine.last_seen_at = ts


def update_machine_metadata(
    db: Session,
    machine: Machine,
    *,
    updates: dict[str, Optional[str]],
) -> Machine:
    """Apply validated metadata updates to an active Machine row."""
    allowed = {"name", "manufacturer", "model_number", "location", "description", "machine_type"}
    for field, value in updates.items():
        if field in allowed:
            setattr(machine, field, value)
    machine.updated_at = _utcnow()
    db.flush()
    return machine


def archive_machine(
    db: Session,
    machine: Machine,
    *,
    archived_by_user_id: Optional[int],
) -> Machine:
    """Mark an active machine as archived while preserving historical predictions."""
    now = _utcnow()
    machine.is_archived = True
    machine.archived_at = now
    machine.archived_by_user_id = archived_by_user_id
    machine.updated_at = now
    db.flush()
    return machine


def restore_machine(db: Session, machine: Machine) -> Machine:
    """Restore an archived machine back to active status."""
    now = _utcnow()
    machine.is_archived = False
    machine.archived_at = None
    machine.archived_by_user_id = None
    machine.updated_at = now
    db.flush()
    return machine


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
    status: Optional[str] = None,
    search: Optional[str] = None,
    health_status: Optional[str] = None,
    dataset: Optional[str] = None,
    is_anomaly: Optional[bool] = None,
    not_evaluated: Optional[bool] = None,
    sort_by: str = "last_seen_at",
    sort_order: str = "desc",
    page: int = 1,
    page_size: int = 50,
) -> tuple[list[Machine], int]:
    """Return machines scoped to `organization_id` with search, filter, sort, and pagination."""
    stmt = select(Machine).where(Machine.organization_id == organization_id)

    effective_status = status
    if effective_status is None:
        effective_status = "all" if include_archived else "active"
    if effective_status == "active":
        stmt = stmt.where(Machine.is_archived.is_(False))
    elif effective_status == "archived":
        stmt = stmt.where(Machine.is_archived.is_(True))

    if search:
        escaped = search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        stmt = stmt.where(
            or_(
                Machine.machine_id.ilike(pattern, escape="\\"),
                Machine.name.ilike(pattern, escape="\\"),
                Machine.location.ilike(pattern, escape="\\"),
            )
        )

    if not_evaluated is True or health_status == "NOT_EVALUATED":
        stmt = stmt.where(Machine.prediction_count == 0)
    elif not_evaluated is False:
        stmt = stmt.where(Machine.prediction_count > 0)

    if health_status and health_status != "NOT_EVALUATED":
        stmt = stmt.where(Machine.latest_health_status == health_status)
    if dataset:
        stmt = stmt.where(Machine.dataset == dataset)
    if is_anomaly is not None:
        stmt = stmt.where(Machine.latest_is_anomaly.is_(is_anomaly))

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = db.scalar(count_stmt) or 0

    sort_col_map = {
        "name": func.coalesce(Machine.name, Machine.machine_id),
        "created_at": Machine.first_seen_at,
        "latest_prediction_at": Machine.latest_prediction_at,
        "latest_risk_score": Machine.latest_failure_probability,
        "last_seen_at": Machine.last_seen_at,
    }
    sort_col = sort_col_map.get(sort_by, Machine.last_seen_at)
    order_fn = asc if sort_order == "asc" else desc
    sec_order = asc(Machine.id) if sort_order == "asc" else desc(Machine.id)

    stmt = (
        stmt.order_by(order_fn(sort_col), sec_order)
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    machines = list(db.scalars(stmt).all())
    return machines, total


def get_fleet_summary(db: Session, *, organization_id: int) -> dict:
    """Return read-only organization-scoped fleet health and prediction counts."""
    m_row = db.execute(
        select(
            func.count(Machine.id).label("total_machines"),
            func.coalesce(func.sum(case((Machine.is_archived.is_(False), 1), else_=0)), 0).label("active_machines"),
            func.coalesce(func.sum(case((Machine.is_archived.is_(True), 1), else_=0)), 0).label("archived_machines"),
            func.coalesce(
                func.sum(
                    case(
                        ((Machine.is_archived.is_(False)) & (Machine.prediction_count == 0), 1),
                        else_=0,
                    )
                ),
                0,
            ).label("active_not_evaluated"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            (Machine.is_archived.is_(False))
                            & (Machine.prediction_count > 0)
                            & (Machine.latest_health_status == "HEALTHY"),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("active_low_risk"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            (Machine.is_archived.is_(False))
                            & (Machine.prediction_count > 0)
                            & (Machine.latest_health_status == "MODERATE RISK"),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("active_moderate_risk"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            (Machine.is_archived.is_(False))
                            & (Machine.prediction_count > 0)
                            & (Machine.latest_health_status == "HIGH RISK"),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("active_high_risk"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            (Machine.is_archived.is_(False))
                            & (Machine.prediction_count > 0)
                            & (Machine.latest_is_anomaly.is_(True)),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("active_anomaly_flagged"),
        ).where(Machine.organization_id == organization_id)
    ).one()

    p_row = db.execute(
        select(
            func.count(PredictionRecord.id).label("total_predictions"),
            func.max(PredictionRecord.predicted_at).label("latest_prediction_at"),
        ).where(PredictionRecord.organization_id == organization_id)
    ).one()

    return {
        "organization_id": organization_id,
        "total_machines": int(m_row.total_machines or 0),
        "active_machines": int(m_row.active_machines or 0),
        "archived_machines": int(m_row.archived_machines or 0),
        "active_not_evaluated": int(m_row.active_not_evaluated or 0),
        "active_low_risk": int(m_row.active_low_risk or 0),
        "active_moderate_risk": int(m_row.active_moderate_risk or 0),
        "active_high_risk": int(m_row.active_high_risk or 0),
        "active_anomaly_flagged": int(m_row.active_anomaly_flagged or 0),
        "total_predictions": int(p_row.total_predictions or 0),
        "total_predictions_includes_archived": True,
        "latest_prediction_at": p_row.latest_prediction_at,
    }


def get_attention_machines(
    db: Session,
    *,
    organization_id: int,
    limit: int = 10,
) -> tuple[list[Machine], int]:
    """Return highest-priority active evaluated machines requiring attention.

    Rule-based operational ranking (does not treat cross-model raw scores as
    calibrated comparable probabilities):
      1. Operational risk tier: HIGH RISK -> MODERATE RISK -> HEALTHY
      2. Anomaly flag: flagged -> normal
      3. Latest prediction timestamp descending
      4. Machine ID ascending (deterministic tie-breaker)
    """
    eligible_filter = (
        (Machine.organization_id == organization_id)
        & (Machine.is_archived.is_(False))
        & (Machine.prediction_count > 0)
        & (
            Machine.latest_health_status.in_(["HIGH RISK", "MODERATE RISK"])
            | Machine.latest_is_anomaly.is_(True)
        )
    )
    total_eligible = db.scalar(select(func.count(Machine.id)).where(eligible_filter)) or 0

    tier_rank = case(
        (Machine.latest_health_status == "HIGH RISK", 0),
        (Machine.latest_health_status == "MODERATE RISK", 1),
        else_=2,
    )
    anom_rank = case((Machine.latest_is_anomaly.is_(True), 0), else_=1)

    machines = list(
        db.scalars(
            select(Machine)
            .where(eligible_filter)
            .order_by(
                asc(tier_rank),
                asc(anom_rank),
                desc(Machine.latest_prediction_at),
                asc(Machine.machine_id),
            )
            .limit(limit)
        ).all()
    )
    return machines, int(total_eligible)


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
    classification_threshold: Optional[float] = None,
    predicted_failure: Optional[bool] = None,
    model_version: Optional[str] = None,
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
        classification_threshold=classification_threshold,
        predicted_failure=predicted_failure,
        model_version=model_version,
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


def get_prediction_history_page(
    db: Session,
    *,
    organization_id: int,
    machine_id: Optional[str] = None,
    search: Optional[str] = None,
    dataset: Optional[str] = None,
    health_status: Optional[str] = None,
    is_anomaly: Optional[bool] = None,
    predicted_failure: Optional[bool] = None,
    model_version: Optional[str] = None,
    since_hours: Optional[int] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    sort_order: str = "desc",
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[tuple[PredictionRecord, Optional[str], bool]], int, dict[str, int]]:
    """Paginated, filterable organization-scoped prediction history with machine metadata and summary."""
    base_stmt = (
        select(PredictionRecord, Machine.name, Machine.is_archived)
        .outerjoin(
            Machine,
            (PredictionRecord.machine_fk == Machine.id)
            & (PredictionRecord.organization_id == Machine.organization_id),
        )
        .where(PredictionRecord.organization_id == organization_id)
    )

    if machine_id:
        base_stmt = base_stmt.where(PredictionRecord.machine_id == machine_id)
    if search:
        pattern = f"%{search.strip()}%"
        base_stmt = base_stmt.where(
            or_(
                PredictionRecord.machine_id.ilike(pattern),
                Machine.name.ilike(pattern),
            )
        )
    if dataset:
        base_stmt = base_stmt.where(PredictionRecord.dataset == dataset)
    if health_status:
        base_stmt = base_stmt.where(PredictionRecord.health_status == health_status)
    if is_anomaly is not None:
        base_stmt = base_stmt.where(PredictionRecord.is_anomaly == is_anomaly)
    if predicted_failure is not None:
        base_stmt = base_stmt.where(PredictionRecord.predicted_failure == predicted_failure)
    if model_version:
        base_stmt = base_stmt.where(PredictionRecord.model_version == model_version.strip())
    if since_hours is not None:
        cutoff = _utcnow() - timedelta(hours=since_hours)
        base_stmt = base_stmt.where(PredictionRecord.predicted_at >= cutoff)
    if date_from is not None:
        base_stmt = base_stmt.where(PredictionRecord.predicted_at >= date_from)
    if date_to is not None:
        base_stmt = base_stmt.where(PredictionRecord.predicted_at <= date_to)

    sub = base_stmt.with_only_columns(
        PredictionRecord.id.label("rec_id"),
        PredictionRecord.is_anomaly.label("is_anom"),
        PredictionRecord.machine_id.label("mid"),
    ).subquery()

    agg_row = db.execute(
        select(
            func.count(sub.c.rec_id),
            func.coalesce(func.sum(case((sub.c.is_anom.is_(True), 1), else_=0)), 0),
            func.count(func.distinct(sub.c.mid)),
        )
    ).one()
    total = int(agg_row[0] or 0)
    summary = {
        "total_records": total,
        "anomaly_flagged_records": int(agg_row[1] or 0),
        "distinct_machines": int(agg_row[2] or 0),
    }

    order_fn = asc if sort_order == "asc" else desc
    rows = db.execute(
        base_stmt.order_by(order_fn(PredictionRecord.predicted_at), order_fn(PredictionRecord.id))
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    items = [(r[0], r[1], bool(r[2]) if r[2] is not None else False) for r in rows]
    return items, total, summary


def get_prediction_record_by_id(
    db: Session,
    *,
    organization_id: int,
    prediction_id: int,
) -> Optional[tuple[PredictionRecord, Optional[str], bool]]:
    """Return a single organization-scoped prediction record with machine metadata."""
    row = db.execute(
        select(PredictionRecord, Machine.name, Machine.is_archived)
        .outerjoin(
            Machine,
            (PredictionRecord.machine_fk == Machine.id)
            & (PredictionRecord.organization_id == Machine.organization_id),
        )
        .where(
            PredictionRecord.organization_id == organization_id,
            PredictionRecord.id == prediction_id,
        )
    ).first()
    if row is None:
        return None
    return (row[0], row[1], bool(row[2]) if row[2] is not None else False)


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
