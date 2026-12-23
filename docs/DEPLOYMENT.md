# CPMS Portfolio Deployment Guide

## 1. Trusted Model Packaging & Artifact Delivery
- **Validated Bundles**: Only the Stage 05B serving bundles (`runtime_artifacts/models/` at `6.7 MB` and `runtime_artifacts/models_ai4i/` at `37 MB`, total `~43.7 MB`) are packaged. Original `models/`, `models_ai4i/`, and `data/` are excluded via `.dockerignore`.
- **Fail-Closed Verification**: `scripts/verify_serving_bundle.py` checks an explicit allowlist of inference and analytics files and verifies SHA-256 checksums against `freeze_manifest.json` during Docker build and container startup. (Note: checksums verify integrity against the trusted Stage 05B freeze manifest; they do not by themselves establish external provenance.)
- **Artifact Delivery Options**:
  1. **Local Build Context (Recommended for Portfolio)**: Build the Docker image from a verified workspace where `runtime_artifacts/models/` and `runtime_artifacts/models_ai4i/` are present.
  2. **Private Object Storage**: Fetch the verified Stage 05B tarballs into `runtime_artifacts/` before `docker build` (or at container init) and run `python scripts/verify_serving_bundle.py` before starting Uvicorn.

## 2. Container & Resource Sizing
- **Base Image**: `python:3.11-slim` + `libgomp1`, non-root user `cpms` (UID `10001`).
- **Estimated Container Size**: `~900 MB – 1.2 GB` (estimate; includes Python 3.11, NumPy/Pandas/Scikit-learn/XGBoost/LightGBM/SHAP/psycopg2-binary, and `~43.7 MB` of Stage 05B models).
- **Measured Local Footprint**: Startup `1.69s`, peak RSS `441.9 MB` (measured locally on macOS arm64 with both model families loaded).
- **Recommended Hosting Spec**: Single instance with **1 vCPU, >= 1 GB RAM** (512 MB RAM is insufficient for peak startup/SHAP memory), plus persistent **PostgreSQL** (`>= 256 MB` / `1 GB` disk).

## 3. Required Environment Variables
| Variable | Production Value / Example | Purpose |
|---|---|---|
| `ENVIRONMENT` | `production` | Enables strict cookie, DB, and Swagger-disable guards |
| `DATABASE_URL` | `postgresql+psycopg2://user:pass@host:5432/cpms` | Persistent PostgreSQL (`postgres://` auto-normalized) |
| `ALLOWED_ORIGINS` | `https://your-cpms-domain.example` | Comma-separated trusted origins for CSRF/CORS |
| `CPMS_COOKIE_SECURE` | `true` | Enforces `Secure` flag on session cookies under HTTPS |
| `CPMS_ALLOW_PUBLIC_REGISTRATION` | `false` (after creating demo admin) | Restricts public registration for portfolio hosting |
| `MODEL_DIR` | `/app/models` | C-MAPSS Stage 05B bundle path |
| `MODEL_DIR_AI4I` | `/app/models_ai4i` | AI4I Stage 05B bundle path |
| `PORT` | `8000` (or platform-injected `$PORT`) | Listening port (`0.0.0.0:$PORT`) |

## 4. Build, Migration & Startup Commands
- **Build**: `docker build -t cpms-app:stage05b .`
- **Startup**: `CMD ["python", "scripts/start_prod.py"]` validates `DATABASE_URL` (rejecting missing or SQLite URLs in production), runs `scripts/verify_serving_bundle.py`, executes `alembic upgrade head`, and launches `uvicorn src.serving.main:app --host 0.0.0.0 --port $PORT --proxy-headers`.
- **Health Check**: `GET /health` (`HTTP 200`, safe public readiness response).

## 5. Known Limitations & Portfolio Security
- Email ownership verification is unavailable; public invitation acceptance remains disabled (`HTTP 503`).
- In-memory rate limiting is single-instance only (sufficient for a single-container portfolio deployment, not multi-replica horizontal scaling).
- `#monitoring` uses client-side simulated AI4I telemetry; ML risk scores are uncalibrated and AI4I RUL is an unvalidated heuristic. CPMS is a decision-support portfolio application, not safety-certified industrial software.
