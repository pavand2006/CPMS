"""ORM models: Machine and PredictionRecord.

Machines table  — one row per unique machine_id, carrying its latest
                  known health snapshot for fast fleet-overview queries.

PredictionRecord table — append-only history of every prediction served
                         by the API, with full JSON payloads for SHAP
                         explanations and model metadata.
"""
from __future__ import annotations  # enables postponed evaluation for all annotations
from datetime import datetime, timezone
from typing import Optional, List

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    JSON,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # store as UTC-naive


class Machine(Base):
    """One row per unique machine identifier.

    Updated in-place on every prediction so the row always reflects
    the most-recent known state — useful for fleet overview queries
    without aggregating the full history table.
    """
    __tablename__ = "machines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    dataset: Mapped[str] = mapped_column(String(16), nullable=False, default="ai4i")  # "cmapss" | "ai4i"

    # Latest snapshot — kept in sync on every prediction
    latest_failure_probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latest_health_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    latest_is_anomaly: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    latest_rul_cycles: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latest_model_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    prediction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, onupdate=_utcnow
    )

    # Relationship
    predictions: Mapped[List["PredictionRecord"]] = relationship(
        "PredictionRecord", back_populates="machine", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Machine id={self.machine_id!r} status={self.latest_health_status!r}>"


class PredictionRecord(Base):
    """Append-only log of every prediction the API has served.

    SHAP contributions and raw input features are stored as JSON so
    the schema stays stable regardless of which feature set was used
    (C-MAPSS vs. AI4I) and as the feature set evolves over time.
    """
    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_fk: Mapped[int] = mapped_column(
        Integer, ForeignKey("machines.id", ondelete="CASCADE"), nullable=False, index=True
    )
    machine_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset: Mapped[str] = mapped_column(String(16), nullable=False)  # "cmapss" | "ai4i"

    # Core prediction outputs
    failure_probability: Mapped[float] = mapped_column(Float, nullable=False)
    health_status: Mapped[str] = mapped_column(String(32), nullable=False)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_rul_cycles: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    recommended_action: Mapped[str] = mapped_column(Text, nullable=False)

    # Model metadata
    model_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # JSON payloads — stored as TEXT for broad DB compat, cast via JSON type
    shap_factors: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    input_features: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    predicted_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, index=True
    )

    # Relationship back to machine
    machine: Mapped["Machine"] = relationship("Machine", back_populates="predictions")

    def __repr__(self) -> str:
        return (
            f"<PredictionRecord id={self.id} machine={self.machine_id!r} "
            f"prob={self.failure_probability:.3f} at={self.predicted_at}>"
        )
