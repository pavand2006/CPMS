# Cloud-Native Predictive Maintenance Platform

An enterprise-grade, cloud-native predictive maintenance (PdM) platform designed to predict industrial equipment failures before they happen. Combines multi-model machine learning (failure classification, remaining useful life regression, and anomaly detection) with SHAP explainability, an asynchronous FastAPI serving layer, database-backed audit logging (SQLAlchemy + Alembic), and an interactive real-time monitoring dashboard.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Data & Feature Engineering
        A1[NASA C-MAPSS FD001] --> B1[Rolling Stats, Trend Slopes, Deltas]
        A2[AI4I 2020 Dataset] --> B2[Power, Temp Diff, Wear*Torque Interactions]
    end

    subgraph Model Training & Explainability
        B1 & B2 --> C1[Classifier Comparison: RF / XGBoost / LightGBM]
        B1 --> C2[RUL Regressor: XGBoost / ExtraTrees]
        B1 & B2 --> C3[Anomaly Detection: Isolation Forest]
        C1 --> C4[SHAP TreeExplainer]
    end

    subgraph Serving & Storage Layer
        C1 & C2 & C3 & C4 --> D1[FastAPI REST API :8000]
        D1 <--> D2[(Database: SQLite / PostgreSQL)]
        D2 <--> D3[Alembic Migrations]
    end

    subgraph Presentation & Client Layer
        D1 <--> E1[Live Monitoring Dashboard :8000/dashboard]
        D1 <--> E2[OpenAPI Swagger Docs :8000/docs]
        D1 -.-> E3[CloudWatch Metrics / AWS Scaffolding]
    end
```

---

## Implemented Components & Runnable Status

| Component | Status | Details |
|---|---|---|
| **Data Loaders & Features** | **Runnable** | Real C-MAPSS FD001 + AI4I 2020 loaders, domain physical feature engineering, synthetic C-MAPSS fallback generator. |
| **Model Pipelines** | **Runnable** | Stratified training for AI4I; engine-grouped honest split for C-MAPSS. Evaluates Random Forest, XGBoost, and LightGBM. |
| **RUL Estimation & Anomalies** | **Runnable** | XGBoost RUL regressor capped at 130 cycles; Isolation Forest unsupervised anomaly detector with scaled scores. |
| **SHAP Explainability** | **Runnable** | Real-time TreeExplainer ranking the top 4 contributing failure factors with impact directions. |
| **Serving API** | **Runnable** | FastAPI app with live inference (`/predict`, `/predict/ai4i`), fleet status (`/machines`), and metadata (`/models/info`). |
| **Database & Audit History** | **Runnable** | SQLAlchemy ORM models (`Machine`, `PredictionRecord`), Alembic migrations, paginated history (`/history`), and SQLite/Postgres support. |
| **Monitoring Dashboard** | **Runnable** | Real-time dark-mode UI with live fleet status, active alerts feed, live sensor inference, audit history log, and model benchmarks. |
| **Automated Test Suite** | **Runnable** | 35 passing tests across API contracts, database CRUD operations, cascades, and S3-mocked model promotion logic. |
| **AWS Cloud Scaffolding** | **Reference Code** | CloudFormation (ECS Fargate, ALB, EventBridge), Lambda weekly retrain handler, and CI/CD workflows ready for AWS deployment. |

---

## Machine Learning Benchmarks

### 1. NASA C-MAPSS (FD001 — 100 Turbofan Engines, 20,631 Cycles)
- **Target**: Engine failure within 30 operational cycles.
- **Split**: Engine-unit grouped split (prevents cycle leakage across train/test).

| Model | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|
| **Random Forest (Best)** | **0.921** | **0.939** | **0.930** | **0.997** |
| **XGBoost** | 0.930 | 0.924 | 0.927 | 0.996 |
| **LightGBM** | 0.921 | 0.924 | 0.923 | 0.996 |

- **RUL Regressor**: MAE = **8.4 cycles**, R² = **0.92** on held-out engines.

### 2. AI4I 2020 (10,000 Industrial Milling Machine Instances, 3.4% Failure Rate)
- **Target**: Machine failure flag across multiple failure modes (TWF, HDF, PWF, OSF, RNF).
- **Split**: Stratified train/test split.

| Model | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|
| **Random Forest (Best)** | **0.964** | **0.794** | **0.871** | **0.985** |
| **XGBoost** | 0.812 | 0.824 | 0.818 | 0.985 |
| **LightGBM** | 0.744 | 0.853 | 0.795 | 0.981 |

---

## Quickstart & Local Execution

### Prerequisites
- **Python 3.11** (verified on `3.11.18`, matching Docker and CI/CD)
- **Apple Silicon (macOS ARM64):** `brew install python@3.11 libomp` (`libomp` is required by LightGBM/XGBoost)
- **Linux (Debian/Ubuntu):** `libgomp1` and `libpq-dev` (included in `Dockerfile`)
- (Optional) Docker & Docker Compose

### Native Setup (macOS / Linux)

```bash
# 1. Navigate to the project root
cd pdm-platform

# 2. Create and activate an isolated Python 3.11 virtual environment
python3.11 -m venv ../.venv311
source ../.venv311/bin/activate

# 3. Install reproducible pinned dependencies
pip install -r requirements.txt -c constraints.txt

# 4. Train isolated model artifacts (recommended to match your Python 3.11 library versions)
python run_pipeline.py --output-dir runtime_artifacts/models
python run_pipeline_ai4i.py --output-dir runtime_artifacts/models_ai4i

# 5. Apply database migrations (SQLite by default) and optionally seed demo fleet
DATABASE_URL="sqlite:///./runtime_artifacts/pdm_dev.db" alembic upgrade head
DATABASE_URL="sqlite:///./runtime_artifacts/pdm_dev.db" MODEL_DIR="runtime_artifacts/models" MODEL_DIR_AI4I="runtime_artifacts/models_ai4i" python -m src.serving.demo_fleet

# 6. Start the API server and integrated dashboard
DATABASE_URL="sqlite:///./runtime_artifacts/pdm_dev.db" MODEL_DIR="runtime_artifacts/models" MODEL_DIR_AI4I="runtime_artifacts/models_ai4i" uvicorn src.serving.main:app --host 127.0.0.1 --port 8000
```

### Automated Testing

```bash
DATABASE_URL="sqlite:///:memory:" \
MODEL_DIR="runtime_artifacts/models" \
MODEL_DIR_AI4I="runtime_artifacts/models_ai4i" \
pytest tests/ -v
```

### Evaluation Methodology & Known Limitations
- **NASA C-MAPSS FD001:** Uses `GroupShuffleSplit` (`80/20`, `seed=42`) grouped by `unit_number` with causal backward-looking rolling features; Isolation Forest and `StandardScaler` fit strictly on healthy training-unit cycles (`RUL > train median`) and evaluate on unseen validation units. Official `test_FD001.txt` + `RUL_FD001.txt` evaluation is reserved behind `--evaluate-test` until model freeze.
- **AI4I 2020:** Uses a deterministic `70/15/15` stratified train/validation/test split (`seed=42`); `UDI`, `Product ID`, `Type`, `machine_failure`, and failure subtypes (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded from features. Isolation Forest fits strictly on non-failed training rows. The 15% test split is reserved behind `--evaluate-test`.
- **Known Limitations:** Anomaly evaluation uses failure labels as proxy ground truth (no independently annotated anomaly labels exist). AI4I has no time-series RUL target (`/predict/ai4i` returns an unvalidated linear tool-wear heuristic).

### Stage 05B Optimization & Independent Test Evaluation
Run controlled Optuna tuning (`56` total trials across 5 studies, `n_jobs=2`), validation threshold selection, candidate freeze, and single-shot independent test evaluation:
```bash
python run_stage05b.py
```
- **C-MAPSS Frozen Candidate (`baseline_xgboost`, threshold `0.50`; `tuned_xgb_regressor` RUL):** Official `test_FD001.txt` (100 engines) terminal RUL capped(130) `MAE = 10.835`, `RMSE = 14.875`, `R² = 0.8663`, `NASA Score = 402.61`; terminal classification `F1 = 0.8800`, `ROC-AUC = 0.9867`.
- **AI4I 2020 Frozen Candidate (`tuned_lightgbm`, threshold `0.70`):** Reserved 1,500-row test split (51 positives) `F1 = 0.8600`, `Precision = 0.8776`, `Recall = 0.8431`, `ROC-AUC = 0.9901`.

### Model Promotion, Versioning & Rollback
- **Active Serving Bundles:** Stage 05B frozen candidates are promoted into `runtime_artifacts/models/` (`stage05b-622eb149`, threshold `0.50`) and `runtime_artifacts/models_ai4i/` (`stage05b-13dbc080`, threshold `0.70`).
- **Threshold Semantics:** `predicted_failure` uses the model's validated `threshold_config.json` (`0.50` / `0.70`), while `health_status` (`HEALTHY`, `MODERATE RISK`, `HIGH RISK`) remains an operational risk-score tier. Class-weighted classifier outputs represent uncalibrated risk scores rather than calibrated real-world failure probabilities.
- **Promote / Rollback Commands:**
  ```bash
  python -m src.models.promote
  python -m src.models.promote --rollback runtime_artifacts/backups/<TIMESTAMP>
  ```
- **Known Docker Deployment Blocker:** `Dockerfile` currently copies the unverified original `models/` and `models_ai4i/` directories rather than the promoted Stage 05B bundles; update container build/model sync before cloud deployment.

### Authentication & Session Security (Stage 06B)
- **Architecture:** Server-side opaque sessions (`cpms_session` `HttpOnly`, `SameSite=Lax` cookie storing SHA-256 `token_hash` in `authentication_sessions`), **Argon2id** password hashing (`15–128` char passphrases), session-bound `X-CSRF-Token` validation, and strict same-origin / `ALLOWED_ORIGINS` checks.
- **Session Lifetimes:** `12 hours` default, `7 days` with `remember_me=True` (enforced server-side, never stored in `localStorage`/`sessionStorage`).
- **Rate Limiting:** Single-process in-memory sliding-window limits on `/auth/login` and `/auth/register` (dev-only; multi-instance production requires a shared store such as Redis).
- **Known Limitations:**
  - Email ownership verification is not yet implemented on `/auth/register`.
  - Operational `/machines`, `/history*`, and `/predict*` HTTP routes currently fail closed (`503`) to prevent unscoped legacy data exposure until Stage 06C implements organization-scoped isolation and RBAC.
- **Migration Rollback:** `alembic downgrade 7a3cefff20b1` (or restore SQLite backup from `runtime_artifacts/backups/`).

### Dependency Management & Model Compatibility
- **`requirements.txt`** pins all direct dependencies; **`constraints.txt`** records the resolved transitive dependency tree (`Python 3.11.18`, macOS `arm64`).
- **Model Artifact Compatibility:** `.joblib` artifacts are sensitive to `scikit-learn`, `xgboost`, and `numpy` versions. Always retrain or verify artifacts against `training_metadata.json` when upgrading ML dependencies.
- **Updating Dependencies:** Update the target version in `requirements.txt`, install into a clean Python 3.11 venv, re-run `run_pipeline*.py` and `pytest tests/ -v`, then refresh `constraints.txt` (excluding `pip`, `setuptools`, `wheel`) and verify on Linux before container deployment.
- **Platform Limitations:** `constraints.txt` was resolved on macOS `arm64`; Linux container builds (`Dockerfile`) have not been executed locally because Docker is not installed on this workstation.

Once started:
- **Web Dashboard**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/) or [http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard)
- **Interactive OpenAPI Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

### Docker Compose Setup (PostgreSQL + API + Dashboard)

When Docker Desktop is installed:

```bash
# 1. Prepare Docker environment configuration
cp .env.example .env.docker

# 2. Start PostgreSQL and FastAPI containers
docker compose up -d

# 3. Stream container logs
docker compose logs -f api
```

---

## REST API Specification

### Health & Metadata
- `GET /health` &rarr; Checks server status, C-MAPSS model readiness, and AI4I model readiness.
- `GET /models/info` &rarr; Returns loaded production models and evaluation benchmark leaderboards.

### Real-time Predictions
- **`POST /predict/ai4i`** (Industrial sensor inputs):
  ```json
  {
    "machine_id": "M-1024",
    "air_temp_k": 300.5,
    "process_temp_k": 310.2,
    "rotational_speed_rpm": 1450.0,
    "torque_nm": 55.0,
    "tool_wear_min": 160.0,
    "type": "M"
  }
  ```
  **Response**:
  ```json
  {
    "machine_id": "M-1024",
    "timestamp": "2026-10-15T04:20:00Z",
    "failure_probability": 0.8833,
    "health_status": "HIGH RISK",
    "is_anomaly": true,
    "anomaly_score": -0.074,
    "estimated_rul_cycles": 24.2,
    "top_contributing_factors": [
      { "feature": "rotational_speed_rpm", "shap_value": 0.1642, "direction": "increases risk" },
      { "feature": "torque_nm", "shap_value": 0.1453, "direction": "increases risk" }
    ],
    "recommended_action": "Schedule preventive maintenance immediately.",
    "model_name": "RandomForestClassifier",
    "prediction_id": 15
  }
  ```

- **`POST /predict`** (NASA C-MAPSS full feature vector):
  Takes engineered rolling statistics and trend slopes (`sensor_2_roll_mean`, etc.), returning failure probability, RUL estimation, and anomaly score.

### Fleet & History
- `GET /machines` &rarr; Real-time status for the monitored fleet.
- `GET /history` &rarr; Paginated prediction audit log (`?page=1&page_size=20&health_status=HIGH+RISK&is_anomaly=true`).
- `GET /history/{machine_id}` &rarr; Scoped historical predictions for a single machine.
- `GET /machines/db` &rarr; Persisted machine inventory snapshots from the database.

---

## Frontend Dashboard Features

The dashboard ([dashboard/index.html](dashboard/index.html)) provides a single-pane-of-glass operator interface:

1. **Fleet Health Sidebar**: Real-time status list with risk indicator dots, individual failure probabilities, and fleet-wide summary counters.
2. **Active Fleet Alerts**: Dynamic alert feed surfacing critical-risk machines and Isolation Forest anomalies with one-click inspection.
3. **Telemetry & RUL Gauges**: Dynamic cards displaying failure probability bars, estimated remaining cycles, and anomaly scores.
4. **SHAP Feature Impact**: Visual directional bars explaining *why* the model predicted a failure (e.g., elevated torque or tool wear).
5. **Interactive Sensor Inference**: Form to test sensor readings and inspect instant live predictions with sub-second latency.
6. **Prediction History & Audit Log**: Database-backed table displaying past predictions with timestamp, machine ID, model name, and risk badges.
7. **Model Evaluation Leaderboards**: Direct display of benchmark metrics (F1, Precision, Recall, ROC-AUC) comparing Random Forest, XGBoost, and LightGBM.

---

## Database & Migrations

The database layer uses SQLAlchemy 2.0 and Alembic:

- **`machines`**: Unique machine records, dataset origin, latest failure probability, health status, RUL, and prediction counter.
- **`prediction_records`**: Immutable historical audit log containing prediction inputs, timestamps, probability, anomaly score, and full SHAP factor JSON.

### Database Commands

```bash
# Run pending migrations
alembic upgrade head

# Generate a new migration after editing src/db/models.py
alembic revision --autogenerate -m "describe_change"

# Rollback one migration
alembic downgrade -1
```

---

## Automated Testing

Run the full suite using pytest:

```bash
pytest tests/ -v
```

The 35 automated tests cover:
- **API Tests** ([tests/test_api.py](tests/test_api.py)): Health checks, contract validation, prediction shapes, history filtering, and pagination.
- **Database Tests** ([tests/test_db.py](tests/test_db.py)): ORM models, snapshot updates, foreign-key relationships, and cascade deletions using an isolated in-memory SQLite database.
- **Model Promotion Tests** ([tests/test_model_promotion.py](tests/test_model_promotion.py)): Lambda retrain handler logic, S3 metrics read-back, and F1 improvement margin validation (mocked via `moto`).

---

## Repository Structure

```
pdm-platform/
├── alembic/                  # Database migration scripts
│   ├── versions/             # Versioned schema migrations
│   └── env.py                # Alembic environment runner
├── alembic.ini               # Alembic configuration
├── dashboard/                # Live frontend monitoring interface
│   └── index.html            # Single-page dashboard (HTML5/CSS3/Vanilla JS)
├── data/                     # Raw and processed datasets
│   ├── raw/                  # C-MAPSS raw files (train_FD001.txt, etc.)
│   └── raw_ai4i/             # AI4I 2020 CSV dataset
├── Dockerfile                # Multi-stage production container image
├── docker-compose.yml        # Multi-service setup (PostgreSQL + FastAPI)
├── infra/                    # Deployment infrastructure
│   ├── cloudformation/       # ECS Fargate, ALB, EventBridge templates
│   └── retrain_lambda/       # Weekly retrain Lambda with model promotion
├── models/                   # Serialized C-MAPSS model artifacts (.joblib)
├── models_ai4i/              # Serialized AI4I model artifacts (.joblib)
├── pdm_local.db              # Local development SQLite database
├── requirements.txt          # Python dependencies
├── run_pipeline.py           # End-to-end C-MAPSS training pipeline
├── run_pipeline_ai4i.py      # End-to-end AI4I training pipeline
├── src/
│   ├── data/                 # Loaders and synthetic data generators
│   ├── db/                   # SQLAlchemy models, session factory, and CRUD
│   ├── features/             # Feature engineering pipelines
│   ├── models/               # Classifier comparisons, RUL, and SHAP
│   ├── monitoring/           # CloudWatch metrics hooks
│   └── serving/              # FastAPI application and route handlers
└── tests/                    # Pytest test suite (API, DB, Model promotion)
```

---

## Multi-Organization Isolation, RBAC & Invitations (Stage 06C)

CPMS enforces strict organization-level multi-tenant isolation at both the API and database layers (`alembic` revision `c9d2e3f4a502`):

- **Database Enforcement**: `machines` enforces per-organization uniqueness (`uq_machines_org_machine_id`) and a composite key (`uq_machines_id_org`), while `prediction_records` enforces a composite foreign key (`fk_pred_machine_org`) preventing cross-organization machine references even at the SQL layer (`PRAGMA foreign_keys=ON` on SQLite).
- **Explicit Machine Registration**: Predictions require a pre-registered, non-archived machine in the caller's active organization matching the target dataset profile (`POST /machines` -> `POST /predict` or `POST /predict/ai4i`).
- **Role-Based Access Control (RBAC)**:
  - `ADMIN`: Full operational access, member role management (`GET/PATCH/DELETE /orgs/members`), invitations (`POST/GET/DELETE /orgs/invitations`), and security audit log (`GET /audit-events`), with transactional last-admin protection.
  - `ENGINEER`: Register machines (`POST /machines`), run predictions (`POST /predict`, `POST /predict/ai4i`), and read org-scoped fleet/history.
  - `VIEWER`: Read-only access to org-scoped fleet, machines, and prediction history.
- **Organization Switching**: Multi-org members can switch active organization via `POST /auth/switch-org` (CSRF-protected).
- **Legacy Data Isolation**: Pre-existing unscoped records are quarantined in an inactive internal `Legacy Demo Organization` (`slug="legacy-demo-internal"`, `is_active=False`) with zero memberships.
- **Demo Fleet Seeding**: Requires explicit organization targeting:
  ```bash
  python -m src.serving.demo_fleet --org-slug <active-org-slug>
  ```
- **Invitation Limitation**: Pending invitations are hashed and persisted, but public `POST /orgs/invitations/accept` remains fail-closed (`HTTP 503`) until email ownership verification is implemented.
- **Migration Rollback**: Revert schema changes with `alembic downgrade b8e4a1f2c901` (aborts if duplicate `machine_id` values exist across organizations).

---

## Machine Management & Fleet Operations (Stage 06D)

Stage 06D extends CPMS with full organization-scoped machine lifecycle management and fleet analytics (`alembic` revision `d4e5f6a7b803`):

- **Machine Metadata & Lifecycle**: `machines` stores optional `manufacturer`, `model_number`, `location`, `description`, `updated_at`, `archived_at`, `archived_by_user_id`, and latest prediction attribution (`latest_predicted_failure`, `latest_classification_threshold`, `latest_model_version`, `latest_prediction_at`). New machines start in `NOT_EVALUATED` state (`prediction_count = 0`).
- **Machine Endpoints**:
  - `POST /machines` (`ADMIN`/`ENGINEER` + CSRF): Register machine with immutable `organization_id`, `machine_id`, and `dataset`.
  - `GET /machines` & `GET /machines/db` (`require_auth`): Organization-scoped search (`machine_id`, `name`, `location`), filtering (`dataset`, `status=active|archived|all`, `health_status`, `not_evaluated`, `is_anomaly`), sorting (`name`, `created_at`, `latest_prediction_at`, `latest_risk_score`, `last_seen_at`), and pagination.
  - `GET /machines/{machine_id}` (`require_auth`): Full metadata + latest prediction details (`404` across orgs).
  - `PATCH /machines/{machine_id}` (`ADMIN`/`ENGINEER` + CSRF): Update mutable metadata (`name`, `manufacturer`, `model_number`, `location`, `description`, `machine_type`); rejects archived machines (`409`) and immutable fields (`422`).
  - `POST /machines/{machine_id}/archive` & `POST /machines/{machine_id}/restore` (`ADMIN`/`ENGINEER` + CSRF): Non-destructive archival preserving historical predictions; archived machines are excluded from default active views and blocked from predictions (`409`).
  - `GET /fleet/summary` (`require_auth`): Organization-scoped active/archived/not-evaluated/risk-tier counts (latest prediction only; `total_predictions` includes archived machines).
- **Concurrency Guarantees**: Uses unique constraint `(organization_id, machine_id)` for concurrent registration conflict handling (`409`), timestamp-guarded latest snapshot updates, and transactional archive revalidation before prediction persistence (`SELECT ... FOR UPDATE` on PostgreSQL; SQLite row refresh + transaction).
- **Verification Status**: Automated suite `82 passed, 0 failed, 0 skipped` (`pytest tests/ -v`), Stage 06E manual browser acceptance `16/16` passed (Stage 06D `17/17` passed), 21/21 authenticated live API smoke test passed, Alembic revision `d4e5f6a7b803`.
- **Evaluation & Metric Notes**:
  - Earlier project experiments used the broader AI4I 2020 dataset before Stage 05A/05B introduced strict stratified train/validation/test partitioning; do not describe the AI4I dataset as unseen across the entire project history.
  - Classifier leaderboard PR metrics use `sklearn.metrics.average_precision_score` (average precision), not trapezoidal PR-AUC.
- **Security Hardening (Stage 06E)**:
  - Per-request CSP nonces on HTML pages, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and `Cache-Control: no-store` on authenticated operational endpoints.
  - `NaN`/`Infinity` rejection, bounded feature vectors (`<= 128`), rate limiting on prediction/machine endpoints (`429` + `Retry-After`), and SQLite `BEGIN IMMEDIATE` write linearization for archive-vs-prediction and last-admin protection.
  - Non-guarantee prediction messaging (`_recommended_action`, fleet alert unevaluated counts, `<0.01%` precision formatting, non-causal SHAP labeling).
  - See [SECURITY.md](SECURITY.md) for supported controls and reporting guidance.
- **Migration Rollback**: Revert Stage 06D columns with `alembic downgrade c9d2e3f4a502`.
- **Remaining Limitations (Not Yet Production-Ready)**:
  1. PostgreSQL integration and concurrency verification pending.
  2. Distributed production-grade rate limiting (Redis/WAF) pending.
  3. Email ownership verification pending (public invitation acceptance remains disabled with HTTP 503).
  4. Secure packaging of validated Stage 05B model artifacts (`Dockerfile` still references original `models/` and `models_ai4i/`) pending.
  5. Dependency vulnerability scanning pending (`pip check` verifies dependency resolution only).
  6. Further verification of concurrent session revocation pending.
  7. Further verification of organization switching concurrent with mutations pending.
  8. Request-body size limit verification pending.
  9. Production HTTPS, secrets management, and infrastructure hardening pending.
  10. Repository ownership, licensing, and public-release review pending.

- **Repository Structure (Stage 07B Modular Frontend)**:
  - `dashboard/index.html`: Semantic CPMS application shell (`skip-link`, persistent sidebar, topbar, `#appContent`, `#toastRegion`).
  - `dashboard/static/assets/`: Minimal CPMS SVG `logo.svg` and `favicon.svg`.
  - `dashboard/static/css/`: `tokens.css`, `base.css`, `components.css`, `layout.css`, `responsive.css` (dark-first industrial palette, local system fonts).
  - `dashboard/static/js/`: `app.js` (bootstrap), `api.js` (same-origin CSRF/error client), `store.js` (in-memory state + `activeOrgToken` race guard), `router.js` (hash routing `#overview`, `#machines`, `#machine/<id>`, `#predictions`, `#history`, `#analytics`, `#organization`, `#account`), `utils.js`, `components/{shell,toast}.js`, and `views/legacy_compat.js` (temporary compatibility adapter preserving Stage 06D/06E workflows until incremental removal in Stages 07C–07F).
  - FastAPI mounts `dashboard/static` at `/static` with `Cache-Control: public, max-age=300` while preserving `Cache-Control: no-store` on `/dashboard` and API routes.
  - **Stage 07B Verification**: Automated suite `84 passed, 0 failed, 0 skipped`, authenticated live HTTP integration passed (including AI4I, C-MAPSS, and multi-org switching), manual browser acceptance `23/23` applicable checks passed (desktop, tablet, mobile drawer). Contrast audit: primary/secondary/muted text and risk badges pass WCAG AA (`>=4.5:1`); white on `#3B82F6` primary buttons (`3.68:1`) and full keyboard/screen-reader accessibility remain scheduled for Stage 07C/07G refinement.
  - **Stage 07C Dedicated Fleet Overview (`/dashboard#overview`)**:
    - `dashboard/static/js/views/overview.js`, `dashboard/static/css/overview.css`, `dashboard/static/js/components/charts.js`, `dashboard/static/js/components/icons.js`.
    - Primary button contrast updated to `--brand-primary: #1D4ED8` (`6.70:1` with white text), hover `#1E40AF`, active `#1E3A8A`; local SVG navigation icons added to sidebar items.
    - Displays authoritative `/fleet/summary` KPI cards (with filtered `#machines` navigation), native SVG active-fleet risk distribution donut chart (`Low Risk`, `Moderate Risk`, `High Risk`, `Not Evaluated` reconciling to `100%`), evaluation coverage bar, deterministic Equipment Requiring Attention queue (`HIGH RISK` -> `MODERATE RISK` -> `HEALTHY` with anomaly & rule-based score ordering, bounded to top `200` risk-sorted + `50` anomaly-filtered active machines), Recent Prediction Activity, read-only manual Refresh with stale-data fallback banner, and role-aware quick actions.
    - **Stage 07C Verification**: Automated suite `86 passed, 0 failed, 0 skipped`, 10-fixture live HTTP integration passed, manual browser acceptance `25/25` checks passed (desktop, tablet, mobile drawer). Remaining compatibility views (`#predictions`, `#history`, `#analytics`, `#organization`, `#account`) continue using `views/legacy_compat.js` until Stages 07E–07F.
  - **Stage 07D Dedicated Machine Inventory & Equipment Details (`/dashboard#machines`, `/dashboard#machine/<id>`)**:
    - `dashboard/static/js/views/machines.js`, `dashboard/static/js/views/machine_detail.js`, `dashboard/static/js/components/{dialog,machine_form,pagination}.js`, `dashboard/static/css/machines.css`.
    - `GET /fleet/attention?limit=10` (`1 <= limit <= 50`, `require_auth`, read-only): Organization-scoped backend endpoint resolving the Stage 07C pagination limit by deterministically ranking all active evaluated machines requiring attention (`HIGH RISK` -> `MODERATE RISK` -> anomaly-flagged `HEALTHY`, then `latest_is_anomaly DESC`, `latest_prediction_at DESC`, `machine_id ASC`) across the full organization fleet without page truncation.
    - Dedicated searchable, filterable, sortable, server-paginated Machine Inventory (`/dashboard#machines`) with accessible modal dialogs for machine registration, metadata editing, and archive/restore lifecycle confirmation.
    - Dedicated Machine Details (`/dashboard#machine/<id>`) with immutable vs. editable asset metadata (`manufacturer`, `model_number`, `updated_at`, `archived_at`, `Latest Stored Prediction`), `Not Evaluated` state preservation, latest prediction summary (uncalibrated risk score, stored classification threshold, model version, trained C-MAPSS RUL in cycles vs. AI4I `— Unvalidated heuristic estimate`, non-fault anomaly score/note), SHAP/fallback attribution with non-causal disclaimer, recent machine prediction history, and pre-targeted `Run Prediction` (`#predictions`) / `View History` (`#history`) navigation.
    - **Stage 07D.1 Metadata Correction**: Fixed `legacy_compat.js` reading `classification_threshold` / `predicted_failure` instead of `latest_classification_threshold` / `latest_predicted_failure` (eliminating the silent `50%` fallback) and fetching `GET /machines/{id}` for stored `anomaly_score` and `shap_factors` (replacing missing fields with explicit `"Unavailable"` labels rather than fabricated defaults).
    - **Stage 07D Verification**: Automated suite `90 passed, 0 failed, 0 skipped, 21 warnings`, 28-point disposable-DB live integration passed (`28/28`), original manual acceptance `46/46` passed, targeted Stage 07D.1 manual acceptance `20/20` passed, visual review `3/3` accepted (Machine Inventory, Machine Details, Register Machine dialog).
    - **Artifact & Database Preservation**: Raw datasets (`data/raw`, `data/raw_ai4i`) and original models (`models/`, `models_ai4i/`) match the Stage 01B backup SHA-256 checksums; active serving bundles match Stage 05B `freeze_manifest.json` checksums (`0` mismatches). `pdm_local.db` retains its exact `6` machines, `79` predictions, and `7a3cefff20b1` revision (with `6` empty Stage 06B/06C tables added at `2026-12-22 23:55` when `Base.metadata.create_all` ran without `DATABASE_URL`; the unmodified `106,496`-byte copy remains archived in `pdm-platform-backup-20261222-1917.tar.gz`).
    - **Deferred Stage 07G Refinements**: Balanced 5-card KPI layout, sans-serif KPI numerals, consistent lifecycle/risk badges (`Low Risk` vs. `HEALTHY`), secondary button prominence, responsive/accessibility polish, and demo org branding.
  - **Stage 07E.1 Dedicated Manual Prediction Workspace (`/dashboard#predictions`)**:
    - `dashboard/static/js/views/predictions.js`, `dashboard/static/css/predictions.css`, `dashboard/static/js/components/shap_chart.js`, and additive `feature_count`/`feature_names` on `GET /models/info`.
    - Supports searchable multi-page active equipment selection, AI4I structured sensor form (Kelvin, rpm, Nm, min, explicit `L`/`M`/`H` selection), C-MAPSS 108-feature engineered JSON workspace, duplicate-submission prevention with no automatic retry on network failure, uncalibrated risk & stored threshold display, RUL/anomaly integrity, and signed SHAP vs. unsigned fallback attribution chart with table alternative.
    - **Stage 07E Roadmap**: `07E.1` Manual Prediction Workspace (completed, `c0d1afe`), `07E.2` Prediction History (implemented, pending manual acceptance), `07E.3` ML Analytics.
    - **Stage 07E.1 Verification**: Automated suite `92 passed, 0 failed, 0 skipped, 22 warnings`; 22-check disposable-DB live HTTP integration passed (`22/22`); large-fleet active-machine pagination verified (`205` active + archived + cross-org); manual browser acceptance `40/40` passed.
    - **Temporary Verification Script Note**: `stage07e1_integration.py` is stored outside the repository in the session scratch directory and excluded from Git.
  - **Stage 07E.2 Dedicated Prediction History Workspace (`/dashboard#history`)**:
    - `dashboard/static/js/views/history.js`, `dashboard/static/css/history.css`, plus additive backend extensions in `src/db/crud.py` and `src/serving/main.py` (`GET /history` optional `search`, `date_from`, `date_to`, `sort_order`, `summary`; `GET /history/records/{prediction_id}` individual record detail with `input_features`, `404` across orgs).
    - Supports organization-wide & machine-specific history (including archived machines), server-side filtering & date range validation before pagination, deterministic `(predicted_at, id)` ordering, page size `25` default, and reusable SHAP/fallback attribution inspector via `shap_chart.js` and `dialog.js`.
    - Historical `PredictionRecord` rows do not store prior thresholds, binary decisions, or model versions and display those fields as `"Not stored on historical record"`.
    - **Stage 07E.2 Verification**: Automated suite `94 passed, 0 failed, 0 skipped, 22 warnings`; 26/26 applicable disposable-DB live HTTP integration checks passed (2 N/A: `predicted_failure` & `model_version` filters); pending manual browser acceptance.

- **Deployment Preparation**: See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for trusted Stage 05B container packaging (`Dockerfile`, `.dockerignore`, `scripts/verify_serving_bundle.py`, `scripts/start_prod.py`), PostgreSQL configuration, resource sizing, and restricted portfolio hosting guidance.

---

## License

This project is licensed under the Apache 2.0 License.
