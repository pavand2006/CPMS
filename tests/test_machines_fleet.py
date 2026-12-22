"""Comprehensive Stage 06D tests: machine lifecycle, fleet search/summary, RBAC, and concurrency."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, register_limiter
from src.db import crud
from src.db.models import Organization, OrganizationMembership
from src.db.session import Base, get_db
from src.models.artifacts import resolve_model_dir
from src.serving.main import _persist_prediction, _state, app

ACTIVE_MODEL_DIR_AI4I = resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")
AI4I_MODELS_TRAINED = (ACTIVE_MODEL_DIR_AI4I / "failure_classifier.joblib").exists()


@pytest.fixture(scope="function")
def db_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    yield TestSession
    app.dependency_overrides.clear()
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture(autouse=True)
def _reset_app_state(db_session_factory):
    _state.clear()
    login_limiter.clear()
    register_limiter.clear()
    yield
    _state.clear()


def _register(client: TestClient, *, email: str, org_name: str) -> dict:
    resp = client.post(
        "/auth/register",
        json={
            "full_name": "Ops User",
            "email": email,
            "password": "very secure passphrase 123",
            "organization_name": org_name,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_machine_registration_metadata_and_immutability(db_session_factory):
    with TestClient(app) as client:
        reg = _register(client, email="m1@example.com", org_name="Meta Org")
        csrf = reg["csrf_token"]

        # Invalid payloads: blank ID, slash in ID, bad AI4I type, extra privileged field
        assert client.post(
            "/machines",
            json={"machine_id": "   ", "dataset": "ai4i"},
            headers={"X-CSRF-Token": csrf},
        ).status_code == 422
        assert client.post(
            "/machines",
            json={"machine_id": "M/1", "dataset": "ai4i"},
            headers={"X-CSRF-Token": csrf},
        ).status_code == 422
        assert client.post(
            "/machines",
            json={"machine_id": "M-BAD-T", "dataset": "ai4i", "machine_type": "X"},
            headers={"X-CSRF-Token": csrf},
        ).status_code == 422
        assert client.post(
            "/machines",
            json={"machine_id": "M-PRIV", "dataset": "ai4i", "organization_id": 999},
            headers={"X-CSRF-Token": csrf},
        ).status_code == 422

        # Valid registration with full metadata & trimmed identifier
        created = client.post(
            "/machines",
            json={
                "machine_id": "  M-MILL-01  ",
                "dataset": "ai4i",
                "name": "CNC Mill 01",
                "machine_type": "M",
                "manufacturer": "Haas",
                "model_number": "VF-2",
                "location": "Bay A",
                "description": "Primary 3-axis mill",
            },
            headers={"X-CSRF-Token": csrf},
        )
        assert created.status_code == 201, created.text
        body = created.json()
        assert body["machine_id"] == "M-MILL-01"
        assert body["evaluation_state"] == "NOT_EVALUATED"
        assert body["latest_health_status"] is None
        assert body["manufacturer"] == "Haas"
        assert body["location"] == "Bay A"

        # Duplicate rejected with 409
        assert client.post(
            "/machines",
            json={"machine_id": "M-MILL-01", "dataset": "ai4i"},
            headers={"X-CSRF-Token": csrf},
        ).status_code == 409

        # Detail endpoint returns machine with null latest_prediction
        detail = client.get("/machines/M-MILL-01")
        assert detail.status_code == 200
        assert detail.json()["latest_prediction"] is None

        # Empty PATCH rejected (422), immutable fields rejected (422)
        assert client.patch(
            "/machines/M-MILL-01",
            json={},
            headers={"X-CSRF-Token": csrf},
        ).status_code == 422
        for forbidden in [
            {"organization_id": 2},
            {"machine_id": "M-OTHER"},
            {"dataset": "cmapss"},
            {"is_archived": True},
        ]:
            assert client.patch(
                "/machines/M-MILL-01",
                json=forbidden,
                headers={"X-CSRF-Token": csrf},
            ).status_code == 422

        # Valid PATCH updates metadata and updated_at
        upd = client.patch(
            "/machines/M-MILL-01",
            json={"location": "Bay B", "machine_type": "H"},
            headers={"X-CSRF-Token": csrf},
        )
        assert upd.status_code == 200
        assert upd.json()["location"] == "Bay B"
        assert upd.json()["machine_type"] == "H"
        assert upd.json()["updated_at"] is not None


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models required")
def test_archive_restore_lifecycle_and_historical_preservation(db_session_factory):
    with TestClient(app) as client:
        reg = _register(client, email="arch@example.com", org_name="Lifecycle Org")
        csrf = reg["csrf_token"]

        client.post(
            "/machines",
            json={"machine_id": "M-LIFE-1", "dataset": "ai4i", "name": "Life Mill"},
            headers={"X-CSRF-Token": csrf},
        )
        pred_payload = {
            "machine_id": "M-LIFE-1",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rotational_speed_rpm": 1450.0,
            "torque_nm": 50.0,
            "tool_wear_min": 40.0,
            "type": "M",
        }
        assert client.post("/predict/ai4i", json=pred_payload, headers={"X-CSRF-Token": csrf}).status_code == 200

        # Restore when active -> 409
        assert client.post("/machines/M-LIFE-1/restore", headers={"X-CSRF-Token": csrf}).status_code == 409

        # Archive machine
        arch = client.post("/machines/M-LIFE-1/archive", headers={"X-CSRF-Token": csrf})
        assert arch.status_code == 200
        assert arch.json()["is_archived"] is True
        assert arch.json()["archived_at"] is not None

        # Repeated archive -> 409
        assert client.post("/machines/M-LIFE-1/archive", headers={"X-CSRF-Token": csrf}).status_code == 409

        # Excluded from default active fleet, visible with status=archived
        assert client.get("/machines").json()["total"] == 0
        assert client.get("/machines?status=archived").json()["total"] == 1

        # Archived machine cannot be edited or receive predictions, but history is preserved
        assert client.patch("/machines/M-LIFE-1", json={"name": "Nope"}, headers={"X-CSRF-Token": csrf}).status_code == 409
        assert client.post("/predict/ai4i", json=pred_payload, headers={"X-CSRF-Token": csrf}).status_code == 409
        assert client.get("/history/M-LIFE-1").json()["total"] == 1

        # Summary excludes archived from active risk totals, includes in total_predictions
        summary = client.get("/fleet/summary").json()
        assert summary["total_machines"] == 1
        assert summary["active_machines"] == 0
        assert summary["archived_machines"] == 1
        assert summary["active_low_risk"] == 0
        assert summary["total_predictions"] == 1
        assert summary["total_predictions_includes_archived"] is True

        # Restore machine -> predictions work again
        rest = client.post("/machines/M-LIFE-1/restore", headers={"X-CSRF-Token": csrf})
        assert rest.status_code == 200
        assert rest.json()["is_archived"] is False
        assert client.post("/predict/ai4i", json=pred_payload, headers={"X-CSRF-Token": csrf}).status_code == 200
        assert client.get("/history/M-LIFE-1").json()["total"] == 2


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models required")
def test_search_filter_sort_pagination_and_fleet_summary_semantics(db_session_factory):
    with TestClient(app) as client:
        reg = _register(client, email="fleet@example.com", org_name="Fleet Org")
        csrf = reg["csrf_token"]

        # Empty fleet summary
        empty_sum = client.get("/fleet/summary").json()
        assert empty_sum["total_machines"] == 0
        assert empty_sum["active_not_evaluated"] == 0

        # Register 3 machines: M-A (ai4i, evaluated), M-B (ai4i, not evaluated), M-C (cmapss, not evaluated)
        client.post("/machines", json={"machine_id": "M-A", "dataset": "ai4i", "name": "Alpha", "location": "North"}, headers={"X-CSRF-Token": csrf})
        client.post("/machines", json={"machine_id": "M-B", "dataset": "ai4i", "name": "Beta", "location": "South"}, headers={"X-CSRF-Token": csrf})
        client.post("/machines", json={"machine_id": "M-C", "dataset": "cmapss", "name": "Gamma", "location": "North"}, headers={"X-CSRF-Token": csrf})

        # Evaluate M-A
        client.post(
            "/predict/ai4i",
            json={
                "machine_id": "M-A",
                "air_temp_k": 298.1,
                "process_temp_k": 308.6,
                "rotational_speed_rpm": 1551.0,
                "torque_nm": 42.8,
                "tool_wear_min": 5.0,
                "type": "M",
            },
            headers={"X-CSRF-Token": csrf},
        )

        # Search by location "North" -> M-A, M-C
        north = client.get("/machines?search=North").json()
        assert north["total"] == 2
        # Filter not_evaluated=true -> M-B, M-C
        ne = client.get("/machines?not_evaluated=true").json()
        assert ne["total"] == 2
        # Sort by name asc + pagination
        p1 = client.get("/machines?sort_by=name&sort_order=asc&page=1&page_size=2").json()
        assert [m["machine_id"] for m in p1["machines"]] == ["M-A", "M-B"]
        assert p1["total"] == 3

        # Fleet summary: 2 unevaluated, 1 evaluated (not counted in unevaluated)
        s = client.get("/fleet/summary").json()
        assert s["active_machines"] == 3
        assert s["active_not_evaluated"] == 2
        assert (s["active_low_risk"] + s["active_moderate_risk"] + s["active_high_risk"]) == 1


def test_cross_org_and_viewer_rbac_on_lifecycle_endpoints(db_session_factory):
    with TestClient(app) as admin_c, TestClient(app) as other_c, TestClient(app) as viewer_c:
        a = _register(admin_c, email="a06d@example.com", org_name="Org A")
        b = _register(other_c, email="b06d@example.com", org_name="Org B")
        v = _register(viewer_c, email="v06d@example.com", org_name="Viewer Org")
        org_a_id = a["active_organization"]["id"]

        admin_c.post("/machines", json={"machine_id": "M-SEC-1", "dataset": "ai4i"}, headers={"X-CSRF-Token": a["csrf_token"]})

        # Unauthenticated rejected (401)
        with TestClient(app) as unauth_c:
            assert unauth_c.get("/machines/M-SEC-1").status_code == 401
            assert unauth_c.get("/fleet/summary").status_code == 401

        # Cross-org B gets 404 on detail, update, archive, restore
        assert other_c.get("/machines/M-SEC-1").status_code == 404
        assert other_c.patch("/machines/M-SEC-1", json={"name": "Hack"}, headers={"X-CSRF-Token": b["csrf_token"]}).status_code == 404
        assert other_c.post("/machines/M-SEC-1/archive", headers={"X-CSRF-Token": b["csrf_token"]}).status_code == 404
        assert other_c.post("/machines/M-SEC-1/restore", headers={"X-CSRF-Token": b["csrf_token"]}).status_code == 404

        # Add viewer_c as VIEWER in Org A and switch
        db = db_session_factory()
        try:
            db.add(OrganizationMembership(user_id=v["user_id"], organization_id=org_a_id, role="VIEWER", is_active=True))
            db.commit()
        finally:
            db.close()

        sw = viewer_c.post("/auth/switch-org", json={"organization_id": org_a_id}, headers={"X-CSRF-Token": v["csrf_token"]})
        v_csrf = sw.json()["csrf_token"]
        assert viewer_c.get("/machines/M-SEC-1").status_code == 200
        assert viewer_c.get("/fleet/summary").status_code == 200
        assert viewer_c.patch("/machines/M-SEC-1", json={"name": "Nope"}, headers={"X-CSRF-Token": v_csrf}).status_code == 403
        assert viewer_c.post("/machines/M-SEC-1/archive", headers={"X-CSRF-Token": v_csrf}).status_code == 403
        assert viewer_c.post("/machines/M-SEC-1/restore", headers={"X-CSRF-Token": v_csrf}).status_code == 403


def test_actual_concurrent_registration_archive_and_snapshot_ordering(tmp_path):
    db_file = tmp_path / "concurrent.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()

    Base.metadata.create_all(engine)
    SessionFactory = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    db0 = SessionFactory()
    org = Organization(name="Concurrent Org", slug="concurrent-org", is_active=True)
    db0.add(org)
    db0.commit()
    db0.refresh(org)
    org_id = org.id
    db0.close()

    # 1. Concurrent duplicate machine registration
    def _try_register():
        s = SessionFactory()
        try:
            crud.create_machine(s, organization_id=org_id, machine_id="M-RACE-1", dataset="ai4i")
            s.commit()
            return "created"
        except IntegrityError:
            s.rollback()
            return "conflict"
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: _try_register(), range(2)))
    assert sorted(results) == ["conflict", "created"]

    # 2. Out-of-order snapshot timestamps never overwrite newer snapshot
    db1 = SessionFactory()
    m = crud.get_machine_by_id(db1, organization_id=org_id, machine_id="M-RACE-1")
    t_newer = datetime.now(timezone.utc).replace(tzinfo=None)
    t_older = t_newer - timedelta(seconds=30)
    crud.update_machine_snapshot(
        db1, m, failure_probability=0.9, health_status="HIGH RISK",
        is_anomaly=True, rul_cycles=10.0, model_name="xgb", prediction_at=t_newer,
    )
    crud.update_machine_snapshot(
        db1, m, failure_probability=0.1, health_status="HEALTHY",
        is_anomaly=False, rul_cycles=200.0, model_name="xgb", prediction_at=t_older,
    )
    db1.commit()
    db1.refresh(m)
    assert m.latest_health_status == "HIGH RISK"
    assert m.prediction_count == 2

    # 3. Concurrent archive vs _persist_prediction revalidation
    crud.archive_machine(db1, m, archived_by_user_id=None)
    db1.commit()
    db1.close()

    db2 = SessionFactory()
    m_stale = crud.get_machine_by_id(db2, organization_id=org_id, machine_id="M-RACE-1")
    with pytest.raises(HTTPException) as exc:
        _persist_prediction(
            db2,
            organization_id=org_id,
            machine=m_stale,
            dataset="ai4i",
            failure_probability=0.2,
            health_status="HEALTHY",
            is_anomaly=False,
            anomaly_score=0.1,
            estimated_rul_cycles=150.0,
            recommended_action="Monitor",
            model_name="lgbm",
            shap_factors=[],
            input_features={},
        )
    assert exc.value.status_code == 409
    db2.close()
    engine.dispose()
