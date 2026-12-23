"""ORM models for CPMS: Machine, PredictionRecord, Auth, Organizations, and Audit."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Machine(Base):
    """Organization-scoped machine registry carrying latest prediction snapshot."""

    __tablename__ = "machines"
    __table_args__ = (
        UniqueConstraint("organization_id", "machine_id", name="uq_machines_org_machine_id"),
        UniqueConstraint("id", "organization_id", name="uq_machines_id_org"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    machine_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    machine_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    dataset: Mapped[str] = mapped_column(String(16), nullable=False, default="ai4i")
    manufacturer: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    model_number: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    location: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_by_user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    archived_by_user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    archived_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    latest_failure_probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latest_predicted_failure: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    latest_classification_threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latest_health_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    latest_is_anomaly: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    latest_rul_cycles: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latest_model_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    latest_model_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    latest_prediction_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    prediction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    first_seen_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, onupdate=_utcnow
    )

    organization: Mapped["Organization"] = relationship("Organization", back_populates="machines")
    predictions: Mapped[List["PredictionRecord"]] = relationship(
        "PredictionRecord",
        back_populates="machine",
        primaryjoin="and_(Machine.id == PredictionRecord.machine_fk, Machine.organization_id == PredictionRecord.organization_id)",
        foreign_keys="[PredictionRecord.machine_fk, PredictionRecord.organization_id]",
    )

    def __repr__(self) -> str:
        return f"<Machine org={self.organization_id} id={self.machine_id!r} status={self.latest_health_status!r}>"


class PredictionRecord(Base):
    """Append-only organization-scoped prediction audit log."""

    __tablename__ = "prediction_records"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id"], ["organizations.id"], ondelete="RESTRICT", name="fk_pred_org"
        ),
        ForeignKeyConstraint(
            ["machine_fk", "organization_id"],
            ["machines.id", "machines.organization_id"],
            ondelete="RESTRICT",
            name="fk_pred_machine_org",
        ),
        Index("ix_prediction_records_org_predicted_at", "organization_id", "predicted_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    machine_fk: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    machine_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    submitted_by_user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    dataset: Mapped[str] = mapped_column(String(16), nullable=False)

    failure_probability: Mapped[float] = mapped_column(Float, nullable=False)
    health_status: Mapped[str] = mapped_column(String(32), nullable=False)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_rul_cycles: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    recommended_action: Mapped[str] = mapped_column(Text, nullable=False)

    model_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    classification_threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    predicted_failure: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    model_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    shap_factors: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    input_features: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    predicted_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, index=True
    )

    machine: Mapped["Machine"] = relationship(
        "Machine",
        back_populates="predictions",
        primaryjoin="and_(Machine.id == PredictionRecord.machine_fk, Machine.organization_id == PredictionRecord.organization_id)",
        foreign_keys="[PredictionRecord.machine_fk, PredictionRecord.organization_id]",
    )

    def __repr__(self) -> str:
        return (
            f"<PredictionRecord id={self.id} org={self.organization_id} "
            f"machine={self.machine_id!r} prob={self.failure_probability:.3f}>"
        )


class User(Base):
    """Registered user account (no global admin privileges)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, onupdate=_utcnow
    )

    memberships: Mapped[List["OrganizationMembership"]] = relationship(
        "OrganizationMembership", back_populates="user", cascade="all, delete-orphan"
    )
    sessions: Mapped[List["AuthenticationSession"]] = relationship(
        "AuthenticationSession", back_populates="user", cascade="all, delete-orphan"
    )


class Organization(Base):
    """Tenant organization isolating machines, predictions, and members."""

    __tablename__ = "organizations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    slug: Mapped[str] = mapped_column(String(96), nullable=False, unique=True, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)

    memberships: Mapped[List["OrganizationMembership"]] = relationship(
        "OrganizationMembership", back_populates="organization", cascade="all, delete-orphan"
    )
    machines: Mapped[List["Machine"]] = relationship("Machine", back_populates="organization")


class OrganizationMembership(Base):
    """Organization-scoped role assignment (ADMIN, ENGINEER, VIEWER)."""

    __tablename__ = "organization_memberships"
    __table_args__ = (
        UniqueConstraint("user_id", "organization_id", name="uq_membership_user_org"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    organization_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)

    user: Mapped["User"] = relationship("User", back_populates="memberships")
    organization: Mapped["Organization"] = relationship("Organization", back_populates="memberships")


class AuthenticationSession(Base):
    """Server-side opaque session storing only SHA-256 token_hash and bound CSRF token."""

    __tablename__ = "authentication_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    active_organization_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    csrf_token: Mapped[str] = mapped_column(String(64), nullable=False)
    remember_me: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    revoked_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    user: Mapped["User"] = relationship("User", back_populates="sessions")
    active_organization: Mapped["Organization"] = relationship("Organization")


class Invitation(Base):
    """Organization invitation storing only SHA-256 token_hash (72h single-use)."""

    __tablename__ = "invitations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    invited_by_user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    email: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # ENGINEER | VIEWER
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    accepted_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    revoked_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class SecurityAuditEvent(Base):
    """Append-only organization-scoped authentication & security event log."""

    __tablename__ = "security_audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("organizations.id", ondelete="SET NULL"), nullable=True, index=True
    )
    actor_user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_type: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    target_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    details: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, index=True)
