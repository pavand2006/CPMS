"""Tests for the database persistence layer.

Uses an in-memory SQLite database — no Postgres required.
Tables are created fresh for each test so tests are fully isolated.

Run:
    pytest tests/test_db.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
# Force in-memory SQLite for all tests in this module — must be set BEFORE
# any src.db imports so the engine is created with the right URL.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Re-import after env var is set so the module picks up the test URL
from src.db.session import Base
from src.db.models import Machine, PredictionRecord
from src.db import crud


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="function")
def db_session():
    """Provide a fresh in-memory SQLite session per test function."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


# ---------------------------------------------------------------------------
# Machine CRUD
# ---------------------------------------------------------------------------

def test_get_or_create_machine_creates_new(db_session):
    machine = crud.get_or_create_machine(db_session, machine_id="M-001", dataset="ai4i")
    db_session.commit()
    assert machine.id is not None
    assert machine.machine_id == "M-001"
    assert machine.dataset == "ai4i"
    assert machine.prediction_count == 0


def test_get_or_create_machine_returns_existing(db_session):
    m1 = crud.get_or_create_machine(db_session, machine_id="M-002", dataset="cmapss")
    db_session.commit()
    m2 = crud.get_or_create_machine(db_session, machine_id="M-002", dataset="cmapss")
    db_session.commit()
    assert m1.id == m2.id  # same row, not two rows


def test_update_machine_snapshot(db_session):
    machine = crud.get_or_create_machine(db_session, machine_id="M-003", dataset="ai4i")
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


def test_prediction_count_increments(db_session):
    machine = crud.get_or_create_machine(db_session, machine_id="M-004", dataset="ai4i")
    db_session.flush()
    for _ in range(3):
        crud.update_machine_snapshot(
            db_session, machine,
            failure_probability=0.1, health_status="HEALTHY",
            is_anomaly=False, rul_cycles=None, model_name=None,
        )
    db_session.commit()
    assert machine.prediction_count == 3


# ---------------------------------------------------------------------------
# PredictionRecord CRUD
# ---------------------------------------------------------------------------

def _make_prediction(db_session, machine_id="M-TEST", dataset="ai4i"):
    """Helper: create a machine + one prediction record."""
    machine = crud.get_or_create_machine(db_session, machine_id=machine_id, dataset=dataset)
    db_session.flush()
    crud.update_machine_snapshot(
        db_session, machine,
        failure_probability=0.72, health_status="HIGH RISK",
        is_anomaly=True, rul_cycles=None, model_name="RandomForestClassifier",
    )
    record = crud.create_prediction_record(
        db_session,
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


def test_create_prediction_record_stored(db_session):
    _, record = _make_prediction(db_session)
    assert record.id is not None
    assert record.failure_probability == pytest.approx(0.72)
    assert record.health_status == "HIGH RISK"
    assert record.is_anomaly is True
    assert record.anomaly_score == pytest.approx(-0.12)
    assert record.shap_factors[0]["feature"] == "tool_wear_min"
    assert record.input_features["tool_wear_min"] == pytest.approx(200.0)
    assert record.model_name == "RandomForestClassifier"


def test_prediction_linked_to_machine(db_session):
    machine, record = _make_prediction(db_session)
    assert record.machine_fk == machine.id
    assert record.machine_id == machine.machine_id


# ---------------------------------------------------------------------------
# History queries — filters and pagination
# ---------------------------------------------------------------------------

def test_get_prediction_history_all(db_session):
    _make_prediction(db_session, machine_id="M-A", dataset="ai4i")
    _make_prediction(db_session, machine_id="M-B", dataset="cmapss")
    records, total = crud.get_prediction_history(db_session)
    assert total == 2
    assert len(records) == 2


def test_get_prediction_history_filter_by_machine(db_session):
    _make_prediction(db_session, machine_id="M-X")
    _make_prediction(db_session, machine_id="M-Y")
    records, total = crud.get_prediction_history(db_session, machine_id="M-X")
    assert total == 1
    assert records[0].machine_id == "M-X"


def test_get_prediction_history_filter_by_dataset(db_session):
    _make_prediction(db_session, machine_id="M-1", dataset="ai4i")
    _make_prediction(db_session, machine_id="M-2", dataset="cmapss")
    records, total = crud.get_prediction_history(db_session, dataset="cmapss")
    assert total == 1
    assert records[0].dataset == "cmapss"


def test_get_prediction_history_filter_by_health(db_session):
    _make_prediction(db_session, machine_id="M-3")  # "HIGH RISK"
    records, total = crud.get_prediction_history(db_session, health_status="HIGH RISK")
    assert total == 1
    records2, total2 = crud.get_prediction_history(db_session, health_status="HEALTHY")
    assert total2 == 0


def test_get_prediction_history_filter_anomaly(db_session):
    _make_prediction(db_session, machine_id="M-4")  # is_anomaly=True
    records, total = crud.get_prediction_history(db_session, is_anomaly=True)
    assert total == 1
    records2, total2 = crud.get_prediction_history(db_session, is_anomaly=False)
    assert total2 == 0


def test_get_prediction_history_pagination(db_session):
    for i in range(5):
        _make_prediction(db_session, machine_id=f"M-P{i}")
    page1, total = crud.get_prediction_history(db_session, page=1, page_size=2)
    assert total == 5
    assert len(page1) == 2
    page3, _ = crud.get_prediction_history(db_session, page=3, page_size=2)
    assert len(page3) == 1  # last page has only 1 item


def test_get_prediction_history_newest_first(db_session):
    """Records should be returned newest-first."""
    _, r1 = _make_prediction(db_session, machine_id="M-T1")
    _, r2 = _make_prediction(db_session, machine_id="M-T2")
    records, _ = crud.get_prediction_history(db_session)
    # r2 was inserted after r1, so it should appear first
    assert records[0].machine_id == "M-T2"


# ---------------------------------------------------------------------------
# Machine list queries
# ---------------------------------------------------------------------------

def test_get_machine_list(db_session):
    _make_prediction(db_session, machine_id="MA-1")
    _make_prediction(db_session, machine_id="MA-2")
    machines, total = crud.get_machine_list(db_session)
    assert total == 2


def test_get_machine_list_filter_health(db_session):
    _make_prediction(db_session, machine_id="MH-1")  # HIGH RISK
    machines, total = crud.get_machine_list(db_session, health_status="HIGH RISK")
    assert total == 1
    machines2, total2 = crud.get_machine_list(db_session, health_status="HEALTHY")
    assert total2 == 0


def test_get_machine_list_filter_dataset(db_session):
    _make_prediction(db_session, machine_id="MD-1", dataset="ai4i")
    _make_prediction(db_session, machine_id="MD-2", dataset="cmapss")
    _, total = crud.get_machine_list(db_session, dataset="cmapss")
    assert total == 1


def test_get_machine_by_id_found(db_session):
    _make_prediction(db_session, machine_id="MF-1")
    machine = crud.get_machine_by_id(db_session, "MF-1")
    assert machine is not None
    assert machine.machine_id == "MF-1"


def test_get_machine_by_id_not_found(db_session):
    machine = crud.get_machine_by_id(db_session, "DOES-NOT-EXIST")
    assert machine is None


# ---------------------------------------------------------------------------
# Cascade delete
# ---------------------------------------------------------------------------

def test_cascade_delete_removes_predictions(db_session):
    machine, record = _make_prediction(db_session)
    pred_id = record.id
    db_session.delete(machine)
    db_session.commit()
    # Prediction should have been cascade-deleted
    assert db_session.get(PredictionRecord, pred_id) is None
