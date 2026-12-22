# Security Policy — Cloud Predictive Maintenance System (CPMS)

## Supported Security Controls

- **Authentication & Sessions**: Argon2id password hashing (`argon2-cffi`), database-backed opaque session tokens (`secrets.token_urlsafe(32)`, SHA-256 hashed at rest), session expiration (12 hours default, 7 days remember-me), explicit logout revocation, and `no-store` caching on authentication responses.
- **CSRF, CORS & Browser Hardening**: Session-bound CSRF token validation (`X-CSRF-Token`) plus `Origin`/`Referer` checks on state-changing routes, explicit `ALLOWED_ORIGINS` allowlist (no wildcard credentialed CORS), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and per-request CSP nonces on HTML pages.
- **Organization Isolation & RBAC**: Every operational query and mutation is scoped to the authenticated session's active organization (`ADMIN`, `ENGINEER`, `VIEWER`), backed by database composite foreign keys (`fk_pred_machine_org`) and transactional last-admin protection.
- **Input & Concurrency Controls**: Finite numeric validation (`NaN`/`Infinity` rejected), bounded feature vectors (`<= 128` keys), SQLite `BEGIN IMMEDIATE` write linearization for archive/prediction and membership updates, and bounded single-process sliding-window rate limiters.

## Known Deployment Limitations (Not Production-Ready)

1. **PostgreSQL Concurrency Verification**: Row-level locking (`SELECT ... FOR UPDATE`) and live PostgreSQL integration remain pending.
2. **Distributed Rate Limiting**: In-memory sliding-window limiters are suitable for local/single-worker evaluation only; multi-instance production deployments require Redis or edge/WAF throttling.
3. **Email Ownership Verification**: Public `POST /orgs/invitations/accept` remains fail-closed (`HTTP 503`) until verified email delivery and ownership checks are implemented.
4. **Model Artifact Packaging**: `Dockerfile` still copies original unverified `models/` and `models_ai4i/` rather than verified Stage 05B artifacts.
5. **Dependency Vulnerability Scanning**: Automated CVE vulnerability scanning is pending (`pip check` verifies dependency resolution only).
6. **Concurrent Session Revocation & Org Switching**: Further concurrent verification of session revocation and organization switching under simultaneous mutations is pending.
7. **Request-Body Size Limits**: Edge/reverse-proxy request-body size limits remain pending verification.
8. **Production Infrastructure & Audit Retention**: Production HTTPS, secrets management, `security_audit_events` retention/SIEM forwarding, and repository licensing/public-release review remain pending.

## Safe Handling of Model Artifacts & Sensitive Data

- Never deserialize untrusted `.joblib` or `.pickle` files. Active serving bundles are verified against SHA-256 freeze manifests before loading.
- Never commit `.env`, SQLite databases, backups, raw session tokens, or invitation tokens.

## Reporting a Vulnerability

If you discover a security issue in this repository, please open a private security advisory or contact the repository maintainer directly through GitHub rather than disclosing exploit details in a public issue.
