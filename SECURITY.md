# Security Policy — Cloud Predictive Maintenance System (CPMS)

## Supported Security Controls

- **Authentication & Sessions**: Argon2id password hashing (`argon2-cffi`), database-backed opaque session tokens (`secrets.token_urlsafe(32)`, SHA-256 hashed at rest), session expiration (12 hours default, 7 days remember-me), explicit logout revocation, and `no-store` caching on authentication responses.
- **CSRF, CORS & Browser Hardening**: Session-bound CSRF token validation (`X-CSRF-Token`) plus `Origin`/`Referer` checks on state-changing routes, explicit `ALLOWED_ORIGINS` allowlist (no wildcard credentialed CORS), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and per-request CSP nonces on HTML pages.
- **Organization Isolation & RBAC**: Every operational query and mutation is scoped to the authenticated session's active organization (`ADMIN`, `ENGINEER`, `VIEWER`), backed by database composite foreign keys (`fk_pred_machine_org`) and transactional last-admin protection.
- **Input & Concurrency Controls**: Finite numeric validation (`NaN`/`Infinity` rejected), bounded feature vectors (`<= 128` keys), SQLite `BEGIN IMMEDIATE` write linearization for archive/prediction and membership updates, and bounded single-process sliding-window rate limiters.

## Known Deployment Limitations (Not Production-Ready)

1. **PostgreSQL Concurrency Verification**: Live deployment runs on Neon Free PostgreSQL, but high-concurrency row-level locking (`SELECT ... FOR UPDATE`) under multi-worker load remains unverified.
2. **Distributed Rate Limiting**: In-memory sliding-window limiters are suitable for single-worker portfolio evaluation only; multi-instance production deployments require Redis or edge/WAF throttling.
3. **Email Ownership Verification**: Public `POST /orgs/invitations/accept` remains fail-closed (`HTTP 503`) until verified email delivery and ownership checks are implemented.
4. **Concurrent Session Revocation & Org Switching**: Further concurrent verification of session revocation and organization switching under simultaneous mutations is pending.
5. **Request-Body Size Limits**: Edge/reverse-proxy request-body size limits remain pending verification.
6. **Production Infrastructure & Audit Retention**: Enterprise-grade secrets rotation, `security_audit_events` retention/SIEM forwarding, and repository licensing/public-release review remain pending.

## Dependency Vulnerability Assessment (`CVE-2026-92786`)

- **Affected Dependency & Severity**: `lightgbm==4.7.0` (used for the AI4I 2020 `LGBMClassifier` bundle `stage05b-13dbc080`) is affected by **CVE-2026-92786** (**CWE-787**, Out-of-Bounds Write in `src/io/tree.cpp` / `leaf_depth_` in `include/LightGBM/tree.h`), scored **8.5 High** (`CVSS:4.0/AV:L/AC:L/AT:N/PR:N/UI:P/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N`). No patched PyPI release (`> 4.7.0`) is currently available (`pip-audit` lists no fixed version).
- **Exploit Prerequisites**: Exploitation requires loading a specially crafted, untrusted LightGBM text-format model file containing invalid child/split node references and executing SHAP feature contribution calculations (`pred_contrib=True`). It is **not** triggered by numeric or categorical sensor inputs passed to a trusted model during inference.
- **Confirmed Mitigations & Restricted Loading Controls**:
  - **Fail-Closed Bundle & Checksum Verification**: `scripts/start_prod.py` and `scripts/verify_serving_bundle.py` enforce an exact file allowlist, validate `freeze_manifest.json` against hardcoded SHA-256 digests (`PINNED_MANIFEST_SHA256`), and verify every `frozen_artifacts` SHA-256 checksum before Uvicorn starts; `src/serving/main.py` (`load_models_into_state`) also calls `verify_bundle_integrity()`.
  - **Safe Archive Extraction**: `scripts/start_prod.py` rejects symlinks, hardlinks, non-file/dir entries, absolute paths, `..` traversal, and any archive root outside `models/` and `models_ai4i/`.
  - **No User-Supplied Models**: CPMS has no endpoint or UI accepting user-uploaded `.txt` or `.joblib` model files; prediction endpoints accept only validated numeric/categorical sensor telemetry from authenticated users.
- **Residual Risks & Assumptions**:
  - Assumes the private GitHub Release asset (`CPMS_MODELS_URL`), `CPMS_MODELS_TOKEN`, Render container environment, and original local Stage 05B training environment are uncompromised.
  - Residual risk is assessed as **Low** for the private portfolio deployment (an attacker able to tamper with the container filesystem and pinned manifest hashes could already achieve code execution via `joblib.load()`).
- **Risk Acceptance & Upgrade Requirement**:
  - **Temporary Risk Acceptance**: `lightgbm==4.7.0` is retained under temporary risk acceptance strictly for the private portfolio/demo deployment (`https://cpms-jy83.onrender.com`, public registration disabled).
  - **Upgrade Requirement**: Upgrade `lightgbm` to the first official compatible PyPI release `> 4.7.0` as soon as it is published, and re-run `pip-audit` and the full test suite.
- **Authoritative References**:
  - NVD: `https://nvd.nist.gov/vuln/detail/CVE-2026-92786`
  - Red Hat CVE Database: `https://access.redhat.com/security/cve/CVE-2026-92786`
  - PyPI / deps.dev package metadata for `lightgbm` (`4.7.0` latest)

## Safe Handling of Model Artifacts & Sensitive Data

- Never deserialize untrusted `.joblib` or `.pickle` files. Active serving bundles are verified against SHA-256 freeze manifests before loading.
- Never commit `.env`, SQLite databases, backups, raw session tokens, or invitation tokens.

## Reporting a Vulnerability

If you discover a security issue in this repository, please open a private security advisory or contact the repository maintainer directly through GitHub rather than disclosing exploit details in a public issue.
