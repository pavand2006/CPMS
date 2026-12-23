# CPMS Render Free + Neon Free Deployment Guide

## 1. Memory Optimization & Free-Tier Considerations
- **Startup Lazy-Loading**: `src/serving/main.py` loads only bundle metadata, thresholds, and feature schemas at startup, lazy-loading heavy `.joblib` model binaries and SHAP `TreeExplainer` instances per family on first inference request (protected by `threading.Lock()`), and reuses the loaded classifier inside `build_explainer(model=...)` to avoid duplicate classifier allocations.
- **Thread & Dependency Caps**: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`, single Uvicorn worker (`--workers 1`), and runtime-only `requirements-runtime.txt` (excludes `optuna`, `boto3`, `pytest`, `moto`, `httpx`).
- **Measured macOS arm64 RSS**:
  - Startup: `1.39s`, `313.0 MB` RSS (down from `441.9 MB` eager startup).
  - After AI4I + SHAP inference: `421.1 MB` RSS.
  - After C-MAPSS + SHAP inference: `444.2 MB` RSS.
  - **Caveat**: macOS RSS cannot be directly extrapolated to Linux glibc containers; `444.2 MB` when both model families are loaded leaves narrow headroom under Render Free's `512 MB` RAM limit.

## 2. Trusted Artifact Delivery (Private GitHub Release)
Because `runtime_artifacts/` is excluded from Git, package the verified Stage 05B bundles locally and upload as a Private GitHub Release asset:
1. Verify locally:
   ```bash
   python scripts/verify_serving_bundle.py
   ```
2. Package only `models` and `models_ai4i` from `runtime_artifacts/`:
   ```bash
   tar -C runtime_artifacts -czf cpms-stage05b-models.tar.gz models models_ai4i
   ```
3. Upload `cpms-stage05b-models.tar.gz` to a **Private GitHub Release** on `pavand2006/cloud-predictive-maintenance-system`.
4. Create a fine-grained GitHub PAT with **read-only Contents** access scoped exclusively to `cloud-predictive-maintenance-system`.
5. Set `CPMS_MODELS_URL` (GitHub API asset URL) and `CPMS_MODELS_TOKEN` (PAT) in **Render Environment Variables** (never in `Dockerfile`, build args, or Git).
6. At container startup, `scripts/start_prod.py` downloads the tarball into `/app/`, rejects any path outside `models/` or `models_ai4i/`, and runs `scripts/verify_serving_bundle.py` (verifying both `freeze_manifest.json` files against Git-pinned Stage 05B SHA-256 hashes and every artifact against the manifest).

## 3. Render Web Service Settings (`render.yaml`)
- **Runtime**: `Docker`, **Plan**: `Free` (`512 MB` RAM, Singapore region matching Neon), **Instances**: `1`.
- **Health Check Path**: `/health`
- **Required Environment Variables**:
  - `ENVIRONMENT=production`
  - `DATABASE_URL=<Neon direct PostgreSQL URL>` (`sslmode=require` auto-appended if omitted)
  - `ALLOWED_ORIGINS=https://<your-service>.onrender.com`
  - `CPMS_COOKIE_SECURE=true`
  - `CPMS_ALLOW_PUBLIC_REGISTRATION=true` initially to create the first admin account, then set to `false` for restricted portfolio hosting
  - `CPMS_MODELS_URL=<GitHub Release asset API URL>`
  - `CPMS_MODELS_TOKEN=<Read-only fine-grained GitHub PAT>`
  - `MODEL_DIR=/app/models`, `MODEL_DIR_AI4I=/app/models_ai4i`
  - `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`
