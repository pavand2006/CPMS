"""Tests for the database persistence layer (organization-scoped).

Uses an in-memory SQLite database with foreign keys enabled — no Postgres required.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

os.environ["DATABASE_URL"] = "sqlite:///:memory:"

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from src.db import crud
from src.db.models import Machine, Organization, PredictionRecord
from src.db.session import Base


@pytest.fixture(scope="function")
def db_session():
    """Provide a fresh in-memory SQLite session per test function with FK enforcement."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture(scope="function")
def org(db_session) -> Organization:
    organization = Organization(name="Primary Org", slug="primary-org", is_active=True)
    db_session.add(organization)
    db_session.commit()
    db_session.refresh(organization)
    return organization


# ---------------------------------------------------------------------------
# Machine CRUD
# ---------------------------------------------------------------------------

def test_get_or_create_machine_creates_new(db_session, org):
    machine = crud.get_or_create_machine(
        db_session, organization_id=org.id, machine_id="M-001", dataset="ai4i"
    )
    db_session.commit()
    assert machine.id is not None
    assert machine.organization_id == org.id
    assert machine.machine_id == "M-001"
    assert machine.dataset == "ai4i"
    assert machine.prediction_count == 0


def test_get_or_create_machine_returns_existing(db_session, org):
    m1 = crud.get_or_create_machine(
        db_session, organization_id=org.id, machine_id="M-002", dataset="cmapss"
    )
    db_session.commit()
    m2 = crud.get_or_create_machine(
        db_session, organization_id=org.id, machine_id="M-002", dataset="cmapss"
    )
    db_session.commit()
    assert m1.id == m2.id


def test_update_machine_snapshot(db_session, org):
    machine = crud.get_or_create_machine(
        db_session, organization_id=org.id, machine_id="M-003", dataset="ai4i"
    )
    db_session.flush()
    crud.update_machine_snapshot(
        db_session,
        machine,
        failure_probability=0.85,
        health_status="HIGH RISK",
        is_anomaly=True,
        rul_cycles=25.0,
        model_name="RandomForestClassifier",
    )
    db_session.commit()
    assert machine.latest_failure_probability == pytest.approx(0.85)
    assert machine.latest_health_status == "HIGH RISK"
    assert machine.latest_is_anomaly is True
    assert machine.latest_rul_cycles == pytest.approx(25.0)
    assert machine.prediction_count == 1


def test_prediction_count_increments(db_session, org):
    machine = crud.get_or_create_machine(
        db_session, organization_id=org.id, machine_id="M-004", dataset="ai4i"
    )
    db_session.flush()
    for _ in range(3):
        crud.update_machine_snapshot(
            db_session,
            machine,
            failure_probability=0.1,
            health_status="HEALTHY",
            is_anomaly=False,
            rul_cycles=None,
            model_name=None,
        )
    db_session.commit()
    assert machine.prediction_count == 3


# ---------------------------------------------------------------------------
# PredictionRecord CRUD
# ---------------------------------------------------------------------------

def _make_prediction(db_session, org_id: int, machine_id: str = "M-TEST", dataset: str = "ai4i"):
    machine = crud.get_or_create_machine(
        db_session, organization_id=org_id, machine_id=machine_id, dataset=dataset
    )
    db_session.flush()
    crud.update_machine_snapshot(
        db_session,
        machine,
        failure_probability=0.72,
        health_status="HIGH RISK",
        is_anomaly=True,
        rul_cycles=None,
        model_name="RandomForestClassifier",
    )
    record = crud.create_prediction_record(
        db_session,
        organization_id=org_id,
        machine=machine,
        dataset=dataset,
        failure_probability=0.72,
        health_status="HIGH RISK",
        is_anomaly=True,
        anomaly_score=-0.12,
        estimated_rul_cycles=None,
        recommended_action="Schedule preventive maintenance immediately.",
        model_name="RandomForestClassifier",
        shap_factors=[{"feature": "tool_wear_min", "shap_value": 0.31, "direction": "increases risk"}],
        input_features={"tool_wear_min": 200.0, "torque_nm": 65.0},
    )
    db_session.commit()
    db_session.refresh(record)
    return machine, record


def test_create_prediction_record_stored(db_session, org):
    _, record = _make_prediction(db_session, org.id)
    assert record.id is not None
    assert record.organization_id == org.id
    assert record.failure_probability == pytest.approx(0.72)
    assert record.health_status == "HIGH RISK"
    assert record.is_anomaly is True
    assert record.anomaly_score == pytest.approx(-0.12)
    assert record.shap_factors[0]["feature"] == "tool_wear_min"
    assert record.input_features["tool_wear_min"] == pytest.approx(200.0)
    assert record.model_name == "RandomForestClassifier"


def test_prediction_linked_to_machine(db_session, org):
    machine, record = _make_prediction(db_session, org.id)
    assert record.machine_fk == machine.id
    assert record.machine_id == machine.machine_id
    assert record.organization_id == machine.organization_id


# ---------------------------------------------------------------------------
# History queries — filters and pagination
# ---------------------------------------------------------------------------

def test_get_prediction_history_all(db_session, org):
    _make_prediction(db_session, org.id, machine_id="M-A", dataset="ai4i")
    _make_prediction(db_session, org.id, machine_id="M-B", dataset="cmapss")
    records, total = crud.get_prediction_history(db_session, organization_id=org.id)
    assert total == 2
    assert len(records) == 2


def test_get_prediction_history_filter_by_machine(db_session, org):
    _make_prediction(db_session, org.id, machine_id="M-X")
    _make_prediction(db_session, org.id, machine_id="M-Y")
    records, total = crud.get_prediction_history(
        db_session, organization_id=org.id, machine_id="M-X"
    )
    assert total == 1
    assert records[0].machine_id == "M-X"


def test_get_prediction_history_filter_by_dataset(db_session, org):
    _make_prediction(db_session, org.id, machine_id="M-1", dataset="ai4i")
    _make_prediction(db_session, org.id, machine_id="M-2", dataset="cmapss")
    records, total = crud.get_prediction_history(
        db_session, organization_id=org.id, dataset="cmapss"
    )
    assert total == 1
    assert records[0].dataset == "cmapss"


def test_get_prediction_history_filter_by_health(db_session, org):
    _make_prediction(db_session, org.id, machine_id="M-3")
    _, total = crud.get_prediction_history(
        db_session, organization_id=org.id, health_status="HIGH RISK"
    )
    assert total == 1
    _, total2 = crud.get_prediction_history(
        db_session, organization_id=org.id, health_status="HEALTHY"
    )
    assert total2 == 0


def test_get_prediction_history_filter_anomaly(db_session, org):
    _make_prediction(db_session, org.id, machine_id="M-4")
    _, total = crud.get_prediction_history(
        db_session, organization_id=org.id, is_anomaly=True
    )
    assert total == 1
    _, total2 = crud.get_prediction_history(
        db_session, organization_id=org.id, is_anomaly=False
    )
    assert total2 == 0


def test_get_prediction_history_pagination(db_session, org):
    for i in range(5):
        _make_prediction(db_session, org.id, machine_id=f"M-P{i}")
    page1, total = crud.get_prediction_history(
        db_session, organization_id=org.id, page=1, page_size=2
    )
    assert total == 5
    assert len(page1) == 2
    page3, _ = crud.get_prediction_history(
        db_session, organization_id=org.id, page=3, page_size=2
    )
    assert len(page3) == 1


def test_get_prediction_history_newest_first(db_session, org):
    _make_prediction(db_session, org.id, machine_id="M-T1")
    _make_prediction(db_session, org.id, machine_id="M-T2")
    records, _ = crud.get_prediction_history(db_session, organization_id=org.id)
    assert records[0].machine_id == "M-T2"


# ---------------------------------------------------------------------------
# Machine list queries
# ---------------------------------------------------------------------------

def test_get_machine_list(db_session, org):
    _make_prediction(db_session, org.id, machine_id="MA-1")
    _make_prediction(db_session, org.id, machine_id="MA-2")
    _, total = crud.get_machine_list(db_session, organization_id=org.id)
    assert total == 2


def test_get_machine_list_filter_health(db_session, org):
    _make_prediction(db_session, org.id, machine_id="MH-1")
    _, total = crud.get_machine_list(
        db_session, organization_id=org.id, health_status="HIGH RISK"
    )
    assert total == 1
    _, total2 = crud.get_machine_list(
        db_session, organization_id=org.id, health_status="HEALTHY"
    )
    assert total2 == 0


def test_get_machine_list_filter_dataset(db_session, org):
    _make_prediction(db_session, org.id, machine_id="MD-1", dataset="ai4i")
    _make_prediction(db_session, org.id, machine_id="MD-2", dataset="cmapss")
    _, total = crud.get_machine_list(
        db_session, organization_id=org.id, dataset="cmapss"
    )
    assert total == 1


def test_get_machine_by_id_found(db_session, org):
    _make_prediction(db_session, org.id, machine_id="MF-1")
    machine = crud.get_machine_by_id(
        db_session, organization_id=org.id, machine_id="MF-1"
    )
    assert machine is not None
    assert machine.machine_id == "MF-1"


def test_get_machine_by_id_not_found(db_session, org):
    machine = crud.get_machine_by_id(
        db_session, organization_id=org.id, machine_id="DOES-NOT-EXIST"
    )
    assert machine is None


# ---------------------------------------------------------------------------
# Referential integrity & cross-organization composite FK enforcement
# ---------------------------------------------------------------------------

def test_delete_machine_with_predictions_restricted(db_session, org):
    machine, _ = _make_prediction(db_session, org.id)
    db_session.delete(machine)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_composite_fk_rejects_cross_org_prediction(db_session, org):
    other_org = Organization(name="Other Org", slug="other-org", is_active=True)
    db_session.add(other_org)
    db_session.commit()
    db_session.refresh(other_org)

    machine = crud.create_machine(
        db_session, organization_id=org.id, machine_id="M-CROSS", dataset="ai4i"
    )
    db_session.commit()

    bad_record = PredictionRecord(
        machine_fk=machine.id,
        organization_id=other_org.id,
        machine_id=machine.machine_id,
        dataset="ai4i",
        failure_probability=0.5,
        health_status="MODERATE RISK",
        is_anomaly=False,
        anomaly_score=0.1,
        estimated_rul_cycles=100.0,
        recommended_action="Monitor",
    )
    db_session.add(bad_record)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()
