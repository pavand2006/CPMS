# Changelog

All notable changes to the **Cloud Predictive Maintenance System (CPMS)** are documented in this file.

## [1.0.0] - 2026-12-23 (Proposed Portfolio Release)

### Added
- **Authentication & Multi-Tenant Security (Stages 06A–06E)**:
  - Argon2id password hashing, opaque HttpOnly/Secure DB sessions, `X-CSRF-Token` validation, per-request CSP nonces, and rate limiting.
  - Organization-scoped data isolation via composite foreign keys, RBAC (`ADMIN`, `ENGINEER`, `VIEWER`), security audit logging, and organization switching.
- **Validated ML Pipelines (Stages 05A–05C)**:
  - Leakage-safe C-MAPSS FD001 (`stage05b-622eb149`, XGBoost threshold `0.50`, XGBRegressor RUL capped at 130 cycles) and AI4I 2020 (`stage05b-13dbc080`, LightGBM threshold `0.70`, unvalidated tool-wear heuristic) pipelines with Isolation Forest anomaly detection and `shap.TreeExplainer` attributions.
- **Modular Industrial SaaS Frontend (Stages 07B–07E)**:
  - Dedicated Vanilla ES Module views: Fleet Overview (`#overview`), Machine Inventory & Details (`#machines`, `#machine/<id>`), Manual Prediction Workspace (`#predictions`), Prediction History & Inspector (`#history`), ML Analytics (`#analytics`), Simulated Monitoring (`#monitoring`), Fleet Alerts (`#alerts`), Maintenance Guidance (`#maintenance`), Organization Admin (`#organization`), and Account Settings (`#account`).
- **Prediction Provenance & Cloud Deployment (Stage B / Render Free + Neon)**:
  - Alembic migration `e5f6a7b8c904` adding nullable `classification_threshold`, `predicted_failure`, and `model_version` to `prediction_records`.
  - Lazy model/SHAP loading, thread caps (`OMP_NUM_THREADS=1`), runtime-only `requirements-runtime.txt`, `render.yaml`, Neon SSL URL normalization, and fail-closed startup bundle verification (`scripts/start_prod.py`, `scripts/verify_serving_bundle.py`).
  - Successfully deployed and verified on Render Free (`https://cpms-jy83.onrender.com`) with Neon Free PostgreSQL (`9/9` user-confirmed cloud acceptance checks passed, `100/100` automated tests passed).

### Known Advisories & Limitations
- **Dependency Advisory**: `lightgbm==4.7.0` is affected by `CVE-2026-92786` (no PyPI fix version released yet); temporarily accepted for the private portfolio deployment with fail-closed SHA-256 bundle verification and no untrusted model uploads (see [SECURITY.md](SECURITY.md)).
- **Deployment & Licensing**: Sized for Render Free (`512 MB` RAM, cold starts, single worker with in-memory rate limiting) and pending email ownership verification; CPMS source code is licensed under the Apache License, Version 2.0 (`Copyright 2026 Pavan D`, see [LICENSE](LICENSE)).
