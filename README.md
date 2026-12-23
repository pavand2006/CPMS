# Cloud Predictive Maintenance System (CPMS)

A full-stack, multi-tenant industrial predictive maintenance platform built with **FastAPI**, **SQLAlchemy / Alembic**, **XGBoost**, **LightGBM**, **Isolation Forest**, **SHAP**, and modular **Vanilla ES Modules**.

- **Live Portfolio Deployment**: https://cpms-jy83.onrender.com *(Render Free + Neon Free PostgreSQL; restricted-access demo with public registration disabled)*
- **Verification Status**: `100/100` automated tests passing; `9/9` user-confirmed cloud acceptance checks passed; Portfolio / Demo Ready (not certified for safety-critical industrial or enterprise production use)

---

## Industrial Problem Statement

Unplanned industrial equipment failures cause costly downtime, while overly conservative fixed-interval maintenance wastes usable component life. CPMS provides an organization-scoped decision-support workspace that evaluates sensor telemetry for failure risk, estimates remaining useful life (RUL) where supported, flags telemetry anomalies, and explains individual predictions using SHAP feature attributions.

---

## Core Features

- **Fleet Overview (`#overview`)**: Organization-scoped KPIs, active fleet risk distribution donut chart, evaluation coverage, and deterministic Equipment Requiring Attention ranking (`GET /fleet/attention`).
- **Machine Inventory & Details (`#machines`, `#machine/<id>`)**: Server-side search, filtering, sorting, pagination, accessible registration/editing dialogs, and non-destructive archive/restore lifecycle.
- **Manual Prediction Workspace (`#predictions`)**: Structured AI4I 2020 sensor form and C-MAPSS 108-feature engineered vector workspace with duplicate-submission locking and provenance persistence.
- **Prediction History & Inspector (`#history`)**: Read-only, filterable audit log with date-range filtering, archived machine history, and a modal inspector showing stored inputs, thresholds, model versions, and SHAP charts.
- **ML Analytics (`#analytics`)**: Side-by-side Stage 05B model provenance, validation leaderboards, held-out test metrics, confusion matrices, and methodology limitations.
- **Simulated Monitoring (`#monitoring`)**: Browser-only synthetic AI4I telemetry generator with Start/Stop controls, torque trend chart, and explicit `Run Prediction` trigger *(does not connect to hardware or auto-write to the database)*.
- **Alerts & Maintenance (`#alerts`, `#maintenance`)**: Read-only operational views of elevated-risk/anomalous equipment and model-generated decision-support guidance.
- **Organization Admin & Account (`#organization`, `#account`)**: Member role management (`ADMIN`, `ENGINEER`, `VIEWER`), hashed invitations (acceptance disabled pending email verification), security audit log, and organization switching.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Backend & API** | Python 3.11.18, FastAPI 0.168.4, Uvicorn 0.58.0, Pydantic 2.14.4 |
| **Database & Migrations** | PostgreSQL (`psycopg2-binary` 2.9.13) in cloud, SQLite for local dev/tests, SQLAlchemy 2.1.10, Alembic 1.20.1 (`e5f6a7b8c904`) |
| **Machine Learning** | XGBoost 3.2.0, LightGBM 4.7.0, Scikit-learn 1.9.1, SHAP 0.51.0, NumPy 2.4.6, Pandas 3.1.2, Joblib 1.6.0 |
| **Security & Auth** | Argon2id (`argon2-cffi` 25.1.0), opaque HttpOnly/Secure DB sessions, `X-CSRF-Token`, per-request CSP nonces |
| **Frontend** | Vanilla HTML5, CSS3 design tokens, native JavaScript ES Modules (zero npm/CDN dependencies) |
| **Cloud & Container** | Docker (`python:3.11-slim`), Render Free Web Service (512 MB RAM), Neon Free PostgreSQL (Singapore) |

---

## System Architecture

```mermaid
flowchart LR
    U["Browser (ES Modules + CSP Nonce)"] -->|"HTTPS + HttpOnly Cookie + X-CSRF-Token"| API["FastAPI + Uvicorn (1 Worker)"]
    API -->|"SQLAlchemy + SSL"| DB[("Neon PostgreSQL")]
    API -->|"Lazy Load + Thread Lock"| ML["Stage 05B Bundles (C-MAPSS & AI4I)"]
    REL["Private GitHub Release"] -->|"Startup Fetch + SHA-256 Verify"| ML
```

---

## ML Training, Evaluation & Explainability

### Methodology & Provenance
- **NASA C-MAPSS FD001 (`stage05b-622eb149`)**: Engine-group-aware splitting (`unit_number`) with `108` causal engineered features (rolling means, standard deviations, slopes, baseline deltas). Uses an **XGBoost Classifier** (`threshold = 0.50`), a trained **XGBRegressor** for RUL (training target capped at `130` cycles), and an **Isolation Forest** trained on healthy training data.
- **AI4I 2020 (`stage05b-13dbc080`)**: Stratified train/validation/test split excluding failure-subtype target leakage columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). Uses a tuned **LightGBM Classifier** (`threshold = 0.70`) and an **Isolation Forest**. Because AI4I 2020 has no time-series RUL target, RUL is reported strictly as an **unvalidated linear tool-wear heuristic** (never as a trained regression estimate).

### Verified Held-Out Test Metrics (Stage 05B)

| Dataset / Task | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
|---|---|---|---|---|---|---|---|
| **C-MAPSS Terminal Classification** (`n=100` engines) | XGBoost | 0.9400 | 0.8800 | 0.8800 | 0.8800 | 0.9867 | `[[72, 3], [3, 22]]` |
| **AI4I 2020 Reserved 15% Test** (`n=1,500` rows, `51` pos.) | LightGBM | 0.9907 | 0.8776 | 0.8431 | 0.8600 | 0.9901 | `[[1443, 6], [8, 43]]` |

- **C-MAPSS Terminal Capped RUL (130 cycles)**: MAE `10.835` cycles, RMSE `14.875` cycles, R² `0.8663`.
- **Anomaly Detection (Proxy Failure Labels)**: C-MAPSS trajectory proxy F1 `0.5265` (ROC-AUC `0.9803`); AI4I test proxy F1 `0.3576` (ROC-AUC `0.9244`).
- **Explainable AI (SHAP)**: Uses `shap.TreeExplainer` to compute signed per-feature attributions rendered on a zero-baseline chart with an accessible table toggle. When SHAP is unavailable, the UI explicitly labels `fallback_feature_importance` as unsigned global importance. Attributions are non-causal model associations.

---

## Security & Database Architecture

- **Authentication & Isolation**: Passwords hashed with Argon2id; opaque session tokens hashed at rest in `authentication_sessions`; `machines` and `prediction_records` enforce multi-tenant isolation via composite foreign keys (`fk_pred_machine_org`).
- **Request Hardening**: Per-request CSP nonces, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store` on auth/API routes, `NaN`/`Infinity` rejection, and `CPMS_ALLOW_PUBLIC_REGISTRATION=false` in the live demo.
- **Database Schema (Alembic `e5f6a7b8c904`)**: `users`, `organizations`, `organization_memberships`, `authentication_sessions`, `invitations`, `security_audit_events`, `machines`, and `prediction_records` (including nullable `classification_threshold`, `predicted_failure`, and `model_version` provenance for new predictions).

---

## Local Installation, Model Training & Testing

> [!NOTE]
> **Trained Model Artifacts & Raw Datasets Excluded:** Pre-trained Stage 05B `.joblib` model bundles are privately hosted for the live Render deployment and are **not** distributed in this public repository. Raw datasets are likewise excluded. To run ML inference or the complete test suite locally, you must first download the public datasets and train local model artifacts.

### 1. Acquire Public Datasets
Download the datasets from their official repositories and place them under `data/raw/`:
- **NASA C-MAPSS FD001** (NASA Ames Prognostics Data Repository): `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` -> `data/raw/CMAPSS/`
- **AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository, CC BY 4.0): `ai4i2020.csv` -> `data/raw/ai4i2020.csv`

### 2. Install Dependencies, Train Local Models & Run

```bash
# 1. Create and activate Python 3.11 environment
python3.11 -m venv .venv311
.venv311/bin/python -m pip install -r requirements.txt -c constraints.txt

# 2. Train leakage-safe Stage 05B model bundles locally (requires raw datasets above)
.venv311/bin/python run_stage05b.py --output-base runtime_artifacts/candidates/stage05b

# 3. Run Alembic migrations on a local SQLite database
DATABASE_URL="sqlite:///./runtime_artifacts/pdm_dev.db" .venv311/bin/python -m alembic upgrade head

# 4. Start the FastAPI server pointing to your locally trained bundles
DATABASE_URL="sqlite:///./runtime_artifacts/pdm_dev.db" \
MODEL_DIR="runtime_artifacts/candidates/stage05b/models" \
MODEL_DIR_AI4I="runtime_artifacts/candidates/stage05b/models_ai4i" \
.venv311/bin/uvicorn src.serving.main:app --host 127.0.0.1 --port 8000

# 5. Run the automated test suite (isolated in-memory SQLite; inference tests require trained MODEL_DIR/MODEL_DIR_AI4I)
DATABASE_URL="sqlite:///:memory:" \
MODEL_DIR="runtime_artifacts/candidates/stage05b/models" \
MODEL_DIR_AI4I="runtime_artifacts/candidates/stage05b/models_ai4i" \
.venv311/bin/python -m pytest tests/ -v
```

*(Note: `scripts/start_prod.py` and `scripts/verify_serving_bundle.py` enforce pinned SHA-256 checksums for the privately hosted Stage 05B production bundles; for local development with newly trained bundles, launch `uvicorn` directly as shown above.)*

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for the Render Free + Neon PostgreSQL deployment architecture.

---

## Application Screenshots

### 1. Fleet Overview
Organization-scoped KPI cards, active fleet risk distribution donut chart, prediction coverage indicator, and equipment attention queue.

![Fleet Overview](docs/screenshots/01-fleet-overview.png)

### 2. Machine Inventory
Searchable, filterable, and paginated equipment registry displaying dataset profiles, lifecycle status, health tiers, and row actions.

![Machine Inventory](docs/screenshots/02-machine-inventory.png)

### 3. Machine Details
Individual asset metadata, latest prediction summary (including AI4I unvalidated RUL heuristic disclosure), and `LGBMClassifier` (`stage05b-13dbc080`) telemetry context.

![Machine Details](docs/screenshots/03-machine-details.png)

### 4. ML Prediction and SHAP Explainability
Manual sensor inference workspace showing validated `AI4I 2020` and `NASA C-MAPSS` model readiness, predicted risk, anomaly score, and signed `SHAP TreeExplainer` feature attributions.

![ML Prediction and SHAP Explainability](docs/screenshots/04-ml-prediction-shap.png)

### 5. Prediction History
Read-only, organization-scoped prediction audit log with machine/dataset/tier/date filters and stored record provenance.

![Prediction History](docs/screenshots/05-prediction-history.png)

### 6. ML Analytics
Side-by-side Stage 05B model provenance, held-out test metrics, confusion matrices (`C-MAPSS` and `AI4I 2020`), and explicit methodology limitations.

![ML Analytics](docs/screenshots/06-ml-analytics.png)

---

## Known Limitations & Future Enhancements

- **Portfolio vs. Enterprise Readiness**: Deployed on Render Free (`512 MB` RAM, cold starts on inactivity, single Uvicorn worker with in-memory rate limiting). Not sized or certified for multi-replica enterprise production or safety-critical industrial control.
- **ML & Telemetry Scope**: Classifier probabilities are uncalibrated model scores; AI4I RUL is an unvalidated heuristic; anomaly detection was evaluated using proxy failure labels; `#monitoring` uses client-side simulated AI4I data rather than live IoT streams; earlier project experiments used the broader AI4I dataset prior to Stage 05A/05B strict splitting.
- **Pending Enhancements**: Email ownership verification (to enable public invitation acceptance), Redis-backed distributed rate limiting, `>=1 GB` RAM hosting, and `lightgbm` CVE monitoring (`CVE-2026-92786` in `lightgbm==4.7.0`, no fix version currently listed).

---

## Dataset Attribution & Licensing

- **NASA C-MAPSS FD001**: A. Saxena and K. Goebel, *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Data Repository.
- **AI4I 2020 Predictive Maintenance Dataset**: S. Matzka, *Explainable Artificial Intelligence for Predictive Maintenance Applications*, UCI Machine Learning Repository (CC BY 4.0).
- **License**: CPMS application source code is licensed under the **Apache License, Version 2.0** (`Copyright 2026 Pavan D`; see [LICENSE](LICENSE)). Third-party Python packages and datasets remain subject to their respective upstream licenses.
