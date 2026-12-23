# Stage 07A – Professional UI/UX Architecture & Design System

**Project:** Cloud Predictive Maintenance System (CPMS)
**Status:** Approved (User-Confirmed: Modular Vanilla ES Modules, FastAPI static assets, Dark-first palette, Local system fonts, Hash routing `/dashboard#<view>`, Stage 07B–07H roadmap)
**Baseline Commit:** `fb12ca3` (`develop`)
**Backend Compatibility Target:** FastAPI (`src/serving/main.py`, `src/auth/routes.py`, `src/orgs/routes.py`), Alembic `d4e5f6a7b803`, Stage 05B Models (`stage05b-622eb149`, `stage05b-13dbc080`)

---

## 1. Existing Frontend Audit

### 1.1 Inventory & Size
- `dashboard/index.html` (`1,538` lines): Monolithic single-file HTML/CSS/JS application containing layout styles, auth/session bootstrap, organization switcher, sidebar fleet list + filters, fleet alerts, machine detail cards, SHAP bar rendering, register/edit/archive/restore machine controls, manual AI4I/C-MAPSS inference forms, prediction history table, model validation leaderboard, and organization admin panel.
- `dashboard/login.html` (`192` lines): Standalone sign-in card (`POST /auth/login`) with email, password visibility toggle, remember-me checkbox, and error banner.
- `dashboard/register.html` (`194` lines): Standalone registration card (`POST /auth/register`) creating a user and independent organization.
- Backend HTML serving (`src/serving/main.py`): `_serve_html_with_nonce(path)` injects a per-request cryptographic nonce into the first `<script>` tag and enforces `Cache-Control: no-store` plus strict CSP.

### 1.2 Verified Strengths to Preserve
- HttpOnly `cpms_session` cookie authentication (`401` redirects to `/login`).
- Session-bound `X-CSRF-Token` header on all state-changing requests.
- `activeOrgToken` guard preventing delayed responses from a previous organization from overwriting the newly switched organization's UI.
- Stage 06C.1 empty-fleet handling (`200 OK` with `total: 0` renders `"Welcome to CPMS"` rather than a connection failure).
- Neutral `Not Evaluated` state for machines with `prediction_count == 0`, `formatRiskPct()` (`<0.01%`), non-causal SHAP labeling, and explicit AI4I heuristic RUL labeling.
- Safe DOM rendering via `escapeHtml()` and `textContent` for user/API values.

### 1.3 Identified Limitations & Maintainability Gaps
1. **Monolithic Single File**: `dashboard/index.html` mixes 1,500+ lines of CSS, state, API calls, and HTML template literals, making view-level testing and incremental feature work brittle.
2. **Navigation Overload**: All workflows (fleet overview, machine CRUD, manual inference, history, model metrics, and org admin) are stacked vertically on a single scrolling page without dedicated view routing.
3. **Accessibility Gaps**: Missing skip-to-content link, inconsistent ARIA live regions (`aria-live="polite"`) for async feedback/toasts, missing `aria-expanded` / `aria-modal` attributes on edit/archive confirmations, and missing `prefers-reduced-motion` media query.
4. **Responsive Limitations**: Fixed `280px` sidebar collapses abruptly below `768px` without a collapsible drawer; wide history/leaderboard tables rely on horizontal scrolling without compact card/column priorities.
5. **Inline `style` Attributes**: Repeated inline `style="..."` attributes in `index.html` prevent tightening `style-src` CSP in the future.
6. **CSP Nonce Constraint**: `_serve_html_with_nonce` currently replaces only the first `<script>` tag (`html.replace("<script>", ..., 1)`). Externalizing JS into same-origin `/static/*.js` ES modules (`script-src 'self'`) or using a single `<script type="module" nonce="...">` entry point keeps CSP strict without `'unsafe-inline'`.

---

## 2. Frontend Architecture Comparison & Recommendation

| Criterion | Option 1: Modular Vanilla HTML/CSS/ES Modules | Option 2: Lightweight Framework (HTMX / Alpine.js) | Option 3: React + TypeScript + Vite |
| :--- | :--- | :--- | :--- |
| **Backend Compatibility** | Native fit with FastAPI `FileResponse`/`StaticFiles` & existing JSON REST API | HTMX expects HTML fragments, requiring backend template refactoring | Requires Node build pipeline and static bundle serving |
| **CSP Compatibility** | Full `script-src 'self'` (external ES modules) + per-request nonce; zero `'unsafe-eval'` | Alpine.js often requires `'unsafe-eval'` unless CSP-special build is used | Compatible after build, but complicates dev-server HMR under strict CSP |
| **Dependency Overhead** | **0** new npm/runtime packages | 1–2 CDN/vendored JS libraries | Node.js, npm, Vite, React, TypeScript, router, test runner |
| **Deployment Simplicity** | Served directly by Uvicorn/FastAPI; zero build step in `Dockerfile` | Served directly, but adds vendored JS | Adds multi-stage Node build to `Dockerfile` & CI/CD |
| **Maintainability** | High when split into `styles/`, `api/`, `state/`, `components/`, `views/` | Moderate; logic split between HTML attributes and JS | High for large SPAs, overkill for 11 structured views |
| **Testing** | Existing FastAPI/Pytest integration tests + lightweight DOM/unit checks | Existing Pytest + attribute checks | Requires separate Vitest/Jest + Playwright toolchain |

### Recommendation: **Option 1 — Modular Vanilla HTML, CSS & Native ES Modules**
**Justification:** CPMS already has a clean, typed FastAPI JSON API, strict per-request CSP nonces, and 82 passing Pytest tests. Modularizing the frontend into static CSS stylesheets (`tokens.css`, `base.css`, `components.css`) and native ES modules (`api.js`, `store.js`, `router.js`, `views/*.js`) eliminates the 1,538-line monolith, preserves zero-build deployment, adds **zero** third-party JavaScript supply-chain risk, and integrates seamlessly with FastAPI `StaticFiles` under `script-src 'self'`.

---

## 3. CPMS Visual Identity & Design System

### 3.1 Color Tokens (Dark-First Industrial SaaS, WCAG AA Verified)
| Token | Hex / Value | Usage & Contrast Note |
| :--- | :--- | :--- |
| `--bg-canvas` | `#0B0F19` | Primary application background |
| `--bg-surface` | `#151B28` | Cards, sidebar, navigation panels |
| `--bg-elevated` | `#1E2638` | Inputs, modals, hover states, table headers |
| `--border-subtle` | `#2A3447` | Hairline 1px borders and dividers |
| `--text-primary` | `#F1F5F9` | Primary text (`> 13:1` contrast on `#151B28`) |
| `--text-secondary` | `#94A3B8` | Labels, metadata (`> 5.5:1` contrast on `#151B28`) |
| `--text-muted` | `#64748B` | Disabled/placeholder text |
| `--brand-primary` | `#3B82F6` | Primary actions, active nav indicator |
| `--brand-hover` | `#2563EB` | Primary button hover |
| `--risk-low` | `#10B981` | Low-risk evaluated tier (`HEALTHY`) |
| `--risk-low-bg` | `rgba(16, 185, 129, 0.12)` | Low-risk badge background |
| `--risk-mod` | `#F59E0B` | Moderate risk / telemetry anomaly warning |
| `--risk-mod-bg` | `rgba(245, 158, 11, 0.12)` | Warning badge background |
| `--risk-high` | `#EF4444` | High risk / destructive confirmation |
| `--risk-high-bg` | `rgba(239, 68, 68, 0.12)` | High-risk badge background |
| `--state-uneval` | `#64748B` | Neutral grey for `Not Evaluated` & `Archived` |
| `--state-uneval-bg` | `rgba(100, 116, 139, 0.16)` | Neutral pill background |

### 3.2 Typography, Spacing, Radii & Elevation
- **Font Stacks (Local System Only — Zero External Font Requests)**:
  - `--font-sans`: `Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`
  - `--font-mono`: `"SF Mono", "JetBrains Mono", ui-monospace, Consolas, monospace` (used for machine IDs, probabilities, RUL values, timestamps, SHA-256 prefixes).
- **Spacing Scale**: `--space-1: 4px`, `--space-2: 8px`, `--space-3: 12px`, `--space-4: 16px`, `--space-5: 20px`, `--space-6: 24px`, `--space-8: 32px`.
- **Border Radii**: `--radius-sm: 4px`, `--radius-md: 6px`, `--radius-lg: 10px`, `--radius-xl: 12px`, `--radius-pill: 9999px`.
- **Elevation**: Subtle borders (`1px solid var(--border-subtle)`) for flat cards; `0 12px 32px rgba(0, 0, 0, 0.45)` reserved for modals, drawers, and toast notifications.

### 3.3 Component Inventory & Interaction Patterns
- **Iconography**: Inline crisp `16x16` / `20x20` stroke SVGs (`aria-hidden="true"`).
- **Buttons**: Primary (`--brand-primary`), Secondary (outlined `--bg-elevated`), Danger (`--risk-high` outline/fill for archive), Ghost; all `min-height: 36px`, visible `2px solid var(--brand-primary)` `:focus-visible` ring.
- **Form Controls**: Explicit `<label for="...">`, inline validation hints, `aria-invalid="true"` on field errors, disabled state during in-flight submissions.
- **Tables & Cards**: Tabular numeric alignment (`font-variant-numeric: tabular-nums`), sticky headers inside scrollable `.table-wrap`, empty-state rows.
- **Status Indicators**: Distinct dot + text pill (`HIGH RISK`, `MODERATE RISK`, `HEALTHY`, `Not Evaluated`, `Archived`). Never rely on color alone.
- **Dialogs & Toasts**: Accessible confirmation modal (`role="dialog"`, `aria-modal="true"`, Escape to close, focus trap) for Archive/Remove Member; non-blocking toast region (`aria-live="polite"`) for save/prediction feedback.
- **Loading, Empty & Error States**: Shimmering skeleton blocks (disabled under `@media (prefers-reduced-motion: reduce)`), role-aware empty states, and distinct `401` / `403` / `404` / `409` / `422` / `429` / `5xx` / network error panels.
- **Charts**: Lightweight inline SVG horizontal bars (SHAP attributions) and SVG sparklines/histograms (no external chart CDN).
- **Breakpoints**: Mobile `< 640px`, Tablet `640px–1023px` (collapsible sidebar drawer), Desktop `>= 1024px` (persistent `260px` sidebar + fluid workspace).

---

## 4. Information Architecture & RBAC Matrix

### 4.1 Navigation Structure (Hash-Routed Shell under `/dashboard`)
| Nav Item | Route | Backend Data Sources | Availability |
| :--- | :--- | :--- | :--- |
| **Overview** | `#overview` | `GET /fleet/summary`, `GET /machines`, `GET /history` | Active |
| **Machines** | `#machines` | `GET /machines`, `POST /machines`, `POST /machines/{id}/archive\|restore` | Active |
| **Machine Details** | `#machines/{id}` | `GET /machines/{id}`, `GET /history/{id}`, `PATCH /machines/{id}` | Active |
| **Predictions** | `#predictions` | `GET /machines?status=active`, `POST /predict`, `POST /predict/ai4i` | Active |
| **Prediction History** | `#history` | `GET /history` (filters & pagination) | Active |
| **ML Analytics** | `#analytics` | `GET /models/info` | Active |
| **Organization** | `#organization` | `GET /orgs/current`, `GET/PATCH/DELETE /orgs/members`, `GET/POST/DELETE /orgs/invitations` | Active (`ADMIN` for management) |
| **Audit Events** | `#audit` | `GET /audit-events` | Active (`ADMIN` only) |
| **Account** | `#account` | `GET /auth/me`, `POST /auth/switch-org`, `POST /auth/logout` | Active |
| *Live Monitoring* | — | *Future Stage* | **Coming Soon (Disabled)** |
| *Alerts* | — | *Future Stage* | **Coming Soon (Disabled)** |
| *Maintenance* | — | *Future Stage* | **Coming Soon (Disabled)** |

### 4.2 Role-Based Access Control Matrix (Actual Backend Enforcement)
| Capability / Endpoint | `ADMIN` | `ENGINEER` | `VIEWER` |
| :--- | :---: | :---: | :---: |
| View Fleet Summary, Machines, Machine Details, History, Models (`GET`) | Yes | Yes | Yes |
| Register Machine (`POST /machines`) | Yes | Yes | No (`403`) |
| Edit Machine Metadata (`PATCH /machines/{id}`) | Yes | Yes | No (`403`) |
| Archive / Restore Machine (`POST /machines/{id}/archive\|restore`) | Yes | Yes | No (`403`) |
| Submit Predictions (`POST /predict`, `POST /predict/ai4i`) | Yes | Yes | No (`403`) |
| View Members, Update/Remove Members (`GET/PATCH/DELETE /orgs/members`) | Yes | No (`403`) | No (`403`) |
| Manage Invitations (`GET/POST/DELETE /orgs/invitations`) | Yes | No (`403`) | No (`403`) |
| View Security Audit Events (`GET /audit-events`) | Yes | No (`403`) | No (`403`) |
| Public Invitation Acceptance (`POST /orgs/invitations/accept`) | Disabled (`503`) | Disabled (`503`) | Disabled (`503`) |
| Switch Organization (`POST /auth/switch-org`) & Logout (`POST /auth/logout`) | Yes | Yes | Yes |

---

## 5. Page-Level Wireframes (11 Views)

1. **Login (`/login`)**: Centered `420px` card; CPMS brand, email, password + show/hide toggle, remember-me, submit button, error alert (`401`/`429`), link to `/register`. Accessible labels & keyboard submit.
2. **Registration (`/register`)**: Centered `440px` card; full name, email, password (min 12 chars hint), organization name, submit (`POST /auth/register`), note that registration creates an independent organization.
3. **Fleet Overview (`#overview`)**:
   ```
   +------------------+--------------------------------------------------------+
   | CPMS Sidebar     | Topbar: Org Name + Switcher | Role Badge | Sign Out    |
   | - Overview*      +--------------------------------------------------------+
   | - Machines       | KPI Row: Active | High Risk | Moderate | Not Evaluated |
   | - Predictions    | Alert Banner (reports active alerts + unevaluated cnt) |
   | - History        | Recent Predictions Table + Quick Links (Register/Predict)|
   | - ML Analytics   | [If empty fleet: Welcome to CPMS + Register CTA]       |
   +------------------+--------------------------------------------------------+
   ```
4. **Machine Inventory (`#machines`)**: Header + `Register Machine` button (`ADMIN`/`ENGINEER`); toolbar (search by ID/name/location, dataset filter, active/archived/all filter, risk filter, sort selector); paginated table/cards showing `machine_id`, `name`, `dataset`, `evaluation_state` (`Not Evaluated` vs risk tier), `formatRiskPct()`, `last_seen_at`, quick actions (`Inspect`, `Edit`, `Archive`/`Restore`).
5. **Machine Details (`#machines/{id}`)**: Breadcrumb (`Machines / M-101`); asset header (ID, dataset badge, metadata strip, status pill, `Edit` & `Archive`/`Restore` buttons for `ADMIN`/`ENGINEER`); 3 KPI cards (Model Risk Score + threshold, RUL + provenance, Anomaly Status); SHAP non-causal attribution chart; guidance banner; machine-scoped prediction history table.
6. **Machine Registration & Editing (Modal / Drawer)**: Strict fields matching `MachineCreateRequest` (`machine_id`, `dataset`, `name`, `machine_type` L/M/H for AI4I, `manufacturer`, `model_number`, `location`, `description`); Edit mode locks `machine_id` and `dataset` as read-only and blocks archived machines (`409`).
7. **Manual Prediction Workspace (`#predictions`)**: Dataset mode tabs (`AI4I Raw Sensors` vs `C-MAPSS Engineered Features`); active compatible machine selector (`<select>` populated only with non-archived machines matching the chosen dataset); sensor inputs / JSON vector editor; submit button with in-flight lock; live result card with risk score, threshold, RUL provenance, anomaly check, and SHAP factors.
8. **Prediction History (`#history`)**: Filter bar (`machine_id`, `dataset`, `health_status`, `is_anomaly`, `since_hours`), refresh button, paginated table (`Timestamp UTC`, `Machine`, `Dataset`, `Health`, `Risk Score`, `Anomaly`, `RUL / Method`, `Model`), expandable row drawer for stored SHAP factors.
9. **ML Analytics (`#analytics`)**: Active bundle cards (`stage05b-622eb149` C-MAPSS, `stage05b-13dbc080` AI4I, checksum verification status, thresholds `0.50` / `0.70`), classifier validation leaderboards (explicitly noting `average_precision_score` and AI4I dataset history), and RUL/anomaly methodology disclosures.
10. **Organization Administration (`#organization` & `#audit`, `ADMIN` only)**: Org summary card, Members table (role dropdown `PATCH /orgs/members/{id}` + Remove button `DELETE /orgs/members/{id}` with last-admin `409` handling), Invitations panel (create `ENGINEER`/`VIEWER`, revoke, explicit `503` email-verification notice), and paginated Security Audit Events table (`GET /audit-events`).
11. **Account Settings (`#account`)**: User profile (`full_name`, `email`), active organization & role, organization switcher (`POST /auth/switch-org`), session lifetime info, and `Sign Out` (`POST /auth/logout`).

*(All 11 views implement loading skeletons, role-aware empty states, and `401`/`403`/`404`/`409`/`422`/`429`/`5xx` error banners.)*

---

## 6. ML Visualization Integrity & Security Compatibility

### 6.1 ML Integrity Rules
- Never classify unevaluated machines (`prediction_count == 0`) as `HEALTHY`; always render `Not Evaluated`.
- Format risk scores via `formatRiskPct()` (`<0.01%` for tiny nonzero scores, 2 decimals `<1%`, 1 decimal `>=1%`) and label them as **uncalibrated model-estimated risk scores**, never guaranteed probabilities.
- Keep binary classification (`predicted_failure` vs `classification_threshold`) separate from operational risk tiers (`HEALTHY`, `MODERATE RISK`, `HIGH RISK`).
- Label AI4I RUL as **unvalidated linear tool-wear heuristic** (never validated cycles); label C-MAPSS RUL as **trained XGBoost regressor (cycles)**.
- Label SHAP factors as **non-causal statistical feature attributions** and Isolation Forest as **statistical telemetry outlier detection (not a confirmed fault)**.

### 6.2 Security & Backend Compatibility
- Zero tokens in `localStorage` or `sessionStorage`; rely strictly on `cpms_session` HttpOnly cookie + `X-CSRF-Token` from `/auth/me`.
- External ES modules under `/static/` allow `script-src 'self'` (or nonce-tagged module entry) without `'unsafe-inline'` or `'unsafe-eval'`.
- Preserve `activeOrgToken` cancellation across all async fetches during `POST /auth/switch-org`.
- Render all API strings with `textContent` / `escapeHtml()`; never build executable HTML from API values.

---

## 7. Stage 07B–07H Implementation Roadmap

| Stage | Scope | Expected Files | Verification & Rollback |
| :--- | :--- | :--- | :--- |
| **07B** | App shell, static mount, design tokens, router, API client, org-switch guard, `legacy_compat.js` adapter | `src/serving/main.py` (`/static` mount), `dashboard/static/css/*`, `dashboard/static/assets/*`, `dashboard/static/js/*`, `dashboard/index.html` | **Completed** (`84` Pytest, `23/23` manual acceptance; rollback via `git revert`) |
| **07C** | Dedicated Fleet Overview (`#overview`), KPI cards, SVG donut & coverage bar, Equipment Attention, Recent Predictions, local SVG nav icons, `#1D4ED8` button contrast | `dashboard/static/js/views/overview.js`, `dashboard/static/css/overview.css`, `dashboard/static/js/components/{charts,icons}.js`, `tokens.css` | **Completed** (`86` Pytest, 10-fixture live integration, `25/25` manual browser acceptance) |
| **07D** | Dedicated Machine Inventory (replacing secondary sidebar), Machine Detail pages, Register/Edit dialogs, remove `POST /machines` dev labels | `dashboard/static/js/views/{machines,machine_detail}.js`, `components/modal.js` | Pytest + RBAC/archive/restore manual checks |
| **07E** | Predictions Workspace, Prediction History, ML Analytics & SVG SHAP charts | `dashboard/static/js/views/{predictions,history,analytics}.js` | Pytest + AI4I/C-MAPSS inference & RUL/SHAP checks |
| **07F** | Organization Admin, Audit Events, Account Settings, Login/Register token alignment | `dashboard/static/js/views/{org_admin,account}.js`, `dashboard/{login,register}.html` | Pytest + ADMIN/VIEWER/org-switch checks |
| **07G** | Responsive drawer (<1024px), keyboard navigation, ARIA live regions, reduced-motion | `dashboard/static/css/*`, view ARIA attributes | Keyboard-only & mobile viewport inspection |
| **07H** | Full regression test suite, live smoke verification, README update, Git checkpoint | `tests/test_api.py`, `tests/test_security_audit.py`, `README.md` | All `82+` Pytest tests + manual browser acceptance |

---

## 8. Risks, Trade-offs & Decisions Requiring User Approval
- **Trade-off**: Modular Vanilla ES Modules avoid React/Vite build complexity and keep CSP strict, at the cost of manual DOM state synchronization (mitigated by a small central `store.js` and `activeOrgToken` guard).
- **Branding & Visual Restraint**: Consistent `CPMS` product branding across all views, with active organization names visually distinguished in a secondary badge/context selector; restrained dark-first styling avoiding excessive gradients, glassmorphism, decorative animations, and oversized cards.
- **Browser History & Centralized Handling**: Hash-based routing (`window.addEventListener("hashchange", ...)`), supporting browser back/forward navigation, centralized API error/401/403/429 handling, and `activeOrgToken` race-condition protection.
- **CSP & Security Enforcement**: Strict same-origin ES modules (`script-src 'self'`, `style-src 'self'`), zero `unsafe-inline`, zero `unsafe-eval`, zero external CDNs, zero browser token storage, and backend RBAC as the sole security boundary (frontend visibility is UX-only). Visual accessibility (WCAG AA) and CSP/security compatibility for the redesigned shell remain **planned** and will be verified during Stages 07B–07H.
- **Incremental Rollout Guardrails**: Do not replace the complete existing dashboard before equivalent functionality is verified; every stage (`07B`–`07H`) requires regression verification, manual browser acceptance, security compatibility checks, a Git checkpoint, and explicit user approval before advancing.
- **Approved Design Decisions (User-Confirmed)**:
  1. **Approved**: **Option 1 (Modular Vanilla HTML, CSS & Native ES Modules)** served by FastAPI local static assets (no npm, React, or Vite).
  2. **Approved**: **Dark-First Palette (`#0B0F19` / `#151B28` / `#3B82F6`)** and local system font stacks (no external Google Fonts).
  3. **Approved**: **Hash-based view routing** under `/dashboard#<view>` (preserving `/dashboard`, `/login`, `/register` backend URLs).
  4. **Approved**: **Incremental Stage 07B–07H** implementation roadmap.

---

## Stage 07D Implementation Status (Machine Inventory & Details)

- **Dedicated Views Implemented**:
  - `#machines` -> `dashboard/static/js/views/machines.js` (server-side search/filter/sort/pagination, `/fleet/summary` stats strip, role-aware `Register Machine`, `Edit`, `Archive`/`Restore`, `Inspect`).
  - `#machine/<machine_id>` -> `dashboard/static/js/views/machine_detail.js` (breadcrumb, full immutable vs. editable metadata including `manufacturer`, `model_number`, `updated_at`, `archived_at`, `Latest Stored Prediction`, `Not Evaluated` state, latest prediction summary with stored threshold/model version and AI4I `— Unvalidated heuristic estimate` wording, SHAP/fallback attribution with non-causal disclaimer, recent history, pre-targeted `#predictions` / `#history` links).
- **Stage 07D.1 Prediction Metadata Fix**:
  - Fixed `legacy_compat.js` field mapping (`latest_classification_threshold`, `latest_predicted_failure`, `latest_model_version`), removed silent `50%` threshold fallback (displays `"Unavailable"` when missing), and fetched `/machines/{id}` for stored `anomaly_score` and `shap_factors`.
- **Reusable Components**:
  - `dashboard/static/js/components/dialog.js` (accessible modal with focus trap, `Escape` handling, scroll lock, focus restoration; closed on org-switch and route change).
  - `dashboard/static/js/components/machine_form.js` (Register, Edit, Archive, Restore dialogs; distinguishes optional AI4I metadata type from inference-time `L`/`M`/`H` selection).
  - `dashboard/static/js/components/pagination.js` (page size and page navigation controls).
  - `dashboard/static/css/machines.css`.
- **Backend Extension**:
  - `GET /fleet/attention` (`limit` 1–50, `require_auth`, read-only) in `src/serving/main.py` and `src/db/crud.py`, consumed by `overview.js` to resolve the Stage 07C pagination limit across `>200` evaluated / `>50` anomalous machines.
- **Transitional Views Remaining in `legacy_compat.js`**: `#predictions`, `#history`, `#analytics`, `#organization`, `#account`.
- **Deferred Stage 07G Refinements**: Balanced 5-card KPI grid, sans-serif KPI numerals, `Low Risk` badge terminology, secondary button prominence, final responsive/WCAG AA polish, and demo organization branding.
- **Verification**: `90 passed, 0 failed, 0 skipped` (`pytest tests/ -v`), `28/28` disposable-DB live integration passed, `46/46` original manual acceptance passed, `20/20` targeted manual acceptance passed, `3/3` visual review accepted; artifact and `pdm_local.db` checksum reconciliation verified.

---

## Stage 07E.1 Implementation Status (Manual Prediction Workspace)

- **Incremental Stage 07E Plan**: `07E.1` Manual Prediction Workspace (current) -> `07E.2` Prediction History -> `07E.3` ML Analytics.
- **Dedicated View & Styles**: `#predictions` -> `dashboard/static/js/views/predictions.js` and `dashboard/static/css/predictions.css`.
- **Reusable SHAP Component**: `dashboard/static/js/components/shap_chart.js` (signed zero-baseline bar chart, deterministic `|value|` ordering, table alternative, explicit `shap_tree_explainer` vs. `fallback_feature_importance` vs. unavailable distinction, non-causal disclaimer).
- **Backend Extension**: Additive `feature_count` and ordered `feature_names` on `GET /models/info` in `src/serving/main.py`.
- **Verification**: `92 passed, 0 failed, 0 skipped` (`pytest tests/ -v`), `22/22` disposable-DB live HTTP integration passed, large-fleet (`205` active) pagination verified, `40/40` manual browser acceptance passed; `stage07e1_integration.py` kept outside repository in scratch.

---

## Stage 07E.2 Implementation Status (Prediction History Workspace)

- **Dedicated View & Styles**: `#history` -> `dashboard/static/js/views/history.js` and `dashboard/static/css/history.css`.
- **Additive Backend Extensions**:
  - `GET /history`: optional `search`, `date_from`, `date_to`, `sort_order` (`desc` | `asc`), `summary` (`total_records`, `anomaly_flagged_records`, `distinct_machines`), and `Machine` outer-join (`machine_name`, `machine_is_archived`, zero N+1 queries).
  - `GET /history/records/{prediction_id}`: organization-scoped single-record inspector including `input_features` (`404` across orgs).
- **Historical Integrity**: Missing `classification_threshold`, `predicted_failure`, and `model_version` on historical `PredictionRecord` rows are explicitly marked `"Not stored on historical record"`; reuses `shap_chart.js` and `dialog.js`.
- **Verification**: `94 passed, 0 failed, 0 skipped` (`pytest tests/ -v`), `26/26` applicable disposable-DB HTTP integration checks passed; ready for manual browser acceptance.
