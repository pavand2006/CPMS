"""Stage 07C regression tests: dedicated overview assets, contrast, metrics, and read-only refresh."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.auth.rate_limit import login_limiter, mutation_limiter, predict_limiter, register_limiter
from src.db.models import OrganizationMembership
from src.db.session import Base, get_db
from src.models.artifacts import resolve_model_dir
from src.serving.main import _state, app

ACTIVE_MODEL_DIR_AI4I = resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I")
AI4I_MODELS_TRAINED = (ACTIVE_MODEL_DIR_AI4I / "failure_classifier.joblib").exists()


def _make_client_env():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    _state.clear()
    login_limiter.clear()
    register_limiter.clear()
    predict_limiter.clear()
    mutation_limiter.clear()
    return engine, TestSession


def test_overview_assets_csp_contrast_and_module_invariants():
    engine, _ = _make_client_env()
    try:
        with TestClient(app) as client:
            assert "text/css" in client.get("/static/css/overview.css").headers["content-type"]
            for js_path in [
                "/static/js/views/overview.js",
                "/static/js/components/charts.js",
                "/static/js/components/icons.js",
            ]:
                r = client.get(js_path)
                assert r.status_code == 200
                assert "javascript" in r.headers["content-type"]
                assert "localStorage" not in r.text
                assert "sessionStorage" not in r.text
                assert "eval(" not in r.text

            tokens_css = client.get("/static/css/tokens.css").text
            assert "--brand-primary: #1D4ED8;" in tokens_css

            ov_js = client.get("/static/js/views/overview.js").text
            assert "escapeHtml(" in ov_js
            assert "formatRiskPct(" in ov_js
            assert "currentOrgToken()" in ov_js
            assert "uncalibrated model estimates" in ov_js
            assert "not live streaming telemetry" in ov_js

            shell_js = client.get("/static/js/components/shell.js").text
            assert "renderIconSvg(" in shell_js

            reg = client.post(
                "/auth/register",
                json={
                    "full_name": "Ov User",
                    "email": "ov@example.com",
                    "password": "very secure passphrase 123",
                    "organization_name": "Ov Org",
                },
            )
            assert reg.status_code == 201
            dash = client.get("/dashboard")
            assert dash.status_code == 200
            assert "/static/css/overview.css" in dash.text
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.mark.skipif(not AI4I_MODELS_TRAINED, reason="AI4I models required")
def test_overview_summary_reconciliation_read_only_refresh_and_isolation():
    engine, SessionFactory = _make_client_env()
    try:
        with TestClient(app) as c_a, TestClient(app) as c_b:
            reg_a = c_a.post(
                "/auth/register",
                json={
                    "full_name": "Admin A",
                    "email": "ova@example.com",
                    "password": "very secure passphrase 123",
                    "organization_name": "Org Overview A",
                },
            ).json()
            csrf_a = reg_a["csrf_token"]
            org_a_id = reg_a["active_organization"]["id"]

            reg_b = c_b.post(
                "/auth/register",
                json={
                    "full_name": "Viewer B",
                    "email": "ovb@example.com",
                    "password": "very secure passphrase 123",
                    "organization_name": "Org Overview B",
                },
            ).json()

            # Register 3 machines in Org A: 1 unevaluated, 1 evaluated, 1 evaluated+archived
            c_a.post("/machines", json={"machine_id": "OV-UNEVAL", "dataset": "ai4i", "name": "<script>x</script>"}, headers={"X-CSRF-Token": csrf_a})
            c_a.post("/machines", json={"machine_id": "OV-EVAL", "dataset": "ai4i", "name": "Active Mill", "location": "Bay 1"}, headers={"X-CSRF-Token": csrf_a})
            c_a.post("/machines", json={"machine_id": "OV-ARCH", "dataset": "ai4i", "name": "Old Mill"}, headers={"X-CSRF-Token": csrf_a})

            for mid in ["OV-EVAL", "OV-ARCH"]:
                assert c_a.post(
                    "/predict/ai4i",
                    json={
                        "machine_id": mid,
                        "air_temp_k": 300.0,
                        "process_temp_k": 310.0,
                        "rotational_speed_rpm": 1450.0,
                        "torque_nm": 55.0,
                        "tool_wear_min": 180.0,
                        "type": "M",
                    },
                    headers={"X-CSRF-Token": csrf_a},
                ).status_code == 200

            assert c_a.post("/machines/OV-ARCH/archive", headers={"X-CSRF-Token": csrf_a}).status_code == 200

            # Repeated read-only overview refreshes do not alter machine or prediction counts
            for _ in range(3):
                s = c_a.get("/fleet/summary").json()
                assert s["total_machines"] == 3
                assert s["active_machines"] == 2
                assert s["archived_machines"] == 1
                assert s["active_not_evaluated"] == 1
                assert (s["active_low_risk"] + s["active_moderate_risk"] + s["active_high_risk"]) == 1
                assert s["total_predictions"] == 2
                assert s["total_predictions_includes_archived"] is True

            # Org B cannot see Org A's summary counts
            s_b = c_b.get("/fleet/summary").json()
            assert s_b["total_machines"] == 0
            assert s_b["total_predictions"] == 0

            # VIEWER in Org A can read overview endpoints, cannot register
            db = SessionFactory()
            try:
                db.add(OrganizationMembership(user_id=reg_b["user_id"], organization_id=org_a_id, role="VIEWER", is_active=True))
                db.commit()
            finally:
                db.close()

            sw = c_b.post("/auth/switch-org", json={"organization_id": org_a_id}, headers={"X-CSRF-Token": reg_b["csrf_token"]}).json()
            assert c_b.get("/fleet/summary").json()["active_machines"] == 2
            assert c_b.post("/machines", json={"machine_id": "OV-NOPE", "dataset": "ai4i"}, headers={"X-CSRF-Token": sw["csrf_token"]}).status_code == 403
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()
