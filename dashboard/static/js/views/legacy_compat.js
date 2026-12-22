/**
 * Stage 07B Transitional Compatibility View
 * Preserves all Stage 06D/06E operational functionality inside the new CPMS shell
 * until dedicated views replace each section in Stages 07C–07F.
 */
import { apiRequest } from "../api.js";
import { announceToast } from "../components/toast.js";
import { canWrite, currentOrgToken, getState, isAdmin, nextRequestSignal, setState, subscribe } from "../store.js";
import { escapeHtml, formatRiskPct, hasPredictions, isHeuristicRul, riskClass } from "../utils.js";

export function mountLegacyCompatView(root, { route, reloadFleet }) {
  let destroyed = false;
  let searchTimer = null;
  const detailCache = new Map();

  if (route.name === "machine" && route.param) {
    setState({ activeMachineId: route.param });
  }
  if (route.name === "predictions") {
    const target = getState().pendingPredictionTarget;
    if (target && target.machine_id) {
      setState({ pendingPredictionTarget: null, activeMachineId: target.machine_id });
    }
  }

  function renderCompatShell() {
    if (destroyed) return;
    const st = getState();
    const fleet = st.fleet || [];
    const summary = st.fleetSummary;
    const activeId = st.activeMachineId;

    const hi = summary ? summary.active_high_risk : fleet.filter(m => m.health_status === "HIGH RISK").length;
    const mod = summary ? summary.active_moderate_risk : fleet.filter(m => m.health_status === "MODERATE RISK").length;
    const activeCnt = summary ? summary.active_machines : fleet.length;

    const transitionalBanner = route.name !== "overview"
      ? `<div class="action-banner dim" style="margin-bottom:16px;">
           Viewing <strong>${escapeHtml(route.meta?.title || route.name)}</strong> in Stage 07B compatibility workspace. Dedicated page layout is scheduled for Stages 07C–07F.
         </div>`
      : "";

    root.innerHTML = `
      ${transitionalBanner}
      <div class="compat-layout">
        <aside class="compat-fleet-panel" aria-label="Organization fleet list">
          <div class="fleet-stats">
            <div class="stat hi"><div class="n">${hi}</div><div class="l">High risk</div></div>
            <div class="stat mod"><div class="n">${mod}</div><div class="l">Moderate</div></div>
            <div class="stat"><div class="n">${activeCnt}</div><div class="l">Active units</div></div>
          </div>
          <div style="padding:10px; border-bottom:1px solid var(--border-subtle); display:flex; flex-direction:column; gap:6px;">
            <input type="text" id="fleetSearch" placeholder="Search ID, name, location..." aria-label="Search machines" style="width:100%; background:var(--bg-elevated); border:1px solid var(--border-subtle); border-radius:4px; padding:6px 8px; font-size:12px;">
            <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:4px;">
              <select id="filterDataset" aria-label="Filter by dataset" style="font-size:11px; background:var(--bg-elevated); border:1px solid var(--border-subtle); border-radius:4px; padding:4px;">
                <option value="">All Datasets</option>
                <option value="ai4i">ai4i</option>
                <option value="cmapss">cmapss</option>
              </select>
              <select id="filterStatus" aria-label="Filter by archival status" style="font-size:11px; background:var(--bg-elevated); border:1px solid var(--border-subtle); border-radius:4px; padding:4px;">
                <option value="active" selected>Active</option>
                <option value="archived">Archived</option>
                <option value="all">All</option>
              </select>
              <select id="filterRisk" aria-label="Filter by risk status" style="font-size:11px; background:var(--bg-elevated); border:1px solid var(--border-subtle); border-radius:4px; padding:4px;">
                <option value="">All Risks</option>
                <option value="NOT_EVALUATED">Not Evaluated</option>
                <option value="HIGH RISK">High Risk</option>
                <option value="MODERATE RISK">Moderate</option>
                <option value="HEALTHY">Healthy</option>
              </select>
            </div>
          </div>
          <div class="machine-list" id="compatMachineList"></div>
        </aside>

        <div id="compatMain"></div>
      </div>
    `;

    renderMachineList(fleet, activeId);
    renderMainPanel(fleet, summary, activeId);
    bindFilterEvents();

    const pendingFilter = getState().pendingCompatFilter;
    if (pendingFilter) {
      setState({ pendingCompatFilter: null });
      if (pendingFilter.action === "register") {
        document.getElementById("reg-machine-id")?.focus();
      } else {
        const stEl = document.getElementById("filterStatus");
        const rEl = document.getElementById("filterRisk");
        if (stEl && pendingFilter.status) stEl.value = pendingFilter.status;
        if (rEl && pendingFilter.health_status) rEl.value = pendingFilter.health_status;
        if (stEl || rEl) {
          (rEl || stEl).dispatchEvent(new Event("change"));
        }
      }
    }
  }

  function renderMachineList(fleet, activeId) {
    const listEl = document.getElementById("compatMachineList");
    if (!listEl) return;
    listEl.innerHTML = "";
    if (fleet.length === 0) {
      const empty = document.createElement("div");
      empty.style.cssText = "padding:16px; font-size:12px; color:var(--text-secondary);";
      empty.textContent = "No machines match the current filter.";
      listEl.appendChild(empty);
      return;
    }

    fleet.forEach(m => {
      const evaluated = hasPredictions(m);
      const statusVal = evaluated ? (m.health_status ?? m.latest_health_status) : null;
      const probVal = evaluated ? (m.failure_probability ?? m.latest_failure_probability) : null;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `machine-row ${m.machine_id === activeId ? "active" : ""}`;
      btn.addEventListener("click", () => {
        setState({ activeMachineId: m.machine_id });
        renderMachineList(getState().fleet, m.machine_id);
        renderMainPanel(getState().fleet, getState().fleetSummary, m.machine_id);
      });

      const dot = document.createElement("span");
      dot.className = `dot ${riskClass(statusVal)}`;
      btn.appendChild(dot);

      const idEl = document.createElement("span");
      idEl.className = "id";
      idEl.textContent = m.machine_id;
      btn.appendChild(idEl);

      if (m.is_sample) {
        const tag = document.createElement("span");
        tag.className = "sample-tag";
        tag.textContent = "Sample";
        btn.appendChild(tag);
      }

      const pct = document.createElement("span");
      pct.className = "pct";
      pct.textContent = formatRiskPct(probVal);
      btn.appendChild(pct);

      listEl.appendChild(btn);
    });
  }

  function buildRegisterFormHtml() {
    if (!canWrite()) return "";
    return `
      <div class="interactive-panel" id="registerMachineSection">
        <h2>
          <span>Register Machine</span>
          <span style="font-size:11px; font-weight:400; color:var(--text-secondary);">POST /machines</span>
        </h2>
        <div class="form-grid">
          <div class="form-group"><label for="reg-machine-id">Machine ID *</label><input type="text" id="reg-machine-id" placeholder="M-NEW-01"></div>
          <div class="form-group">
            <label for="reg-dataset">Dataset Profile *</label>
            <select id="reg-dataset"><option value="ai4i" selected>ai4i</option><option value="cmapss">cmapss</option></select>
          </div>
          <div class="form-group"><label for="reg-name">Name</label><input type="text" id="reg-name" placeholder="Line A Mill"></div>
          <div class="form-group"><label for="reg-type">Type (L/M/H for ai4i)</label><input type="text" id="reg-type" placeholder="M"></div>
          <div class="form-group"><label for="reg-manufacturer">Manufacturer</label><input type="text" id="reg-manufacturer" placeholder="Haas / GE"></div>
          <div class="form-group"><label for="reg-model-number">Model Number</label><input type="text" id="reg-model-number" placeholder="VF-2"></div>
          <div class="form-group"><label for="reg-location">Location</label><input type="text" id="reg-location" placeholder="Bay 3"></div>
          <div class="form-group" style="grid-column: span 2;"><label for="reg-description">Description</label><input type="text" id="reg-description" placeholder="Optional asset notes"></div>
        </div>
        <button type="button" class="btn btn-primary" id="btn-register-machine">Register Machine</button>
        <div class="pred-status" id="regStatus" aria-live="polite"></div>
      </div>
    `;
  }

  function buildPredictFormHtml(selectedMachine) {
    if (!canWrite()) {
      return `
        <div class="interactive-panel">
          <h2><span>Read-Only Access (${escapeHtml(getState().currentRole || "VIEWER")})</span></h2>
          <p style="font-size:12.5px; color:var(--text-secondary);">
            Your role permits viewing fleet telemetry and prediction history. Machine registration, metadata updates, archival, and inference submission require ENGINEER or ADMIN access.
          </p>
        </div>
      `;
    }
    const fleet = getState().fleet || [];
    const activeMachines = fleet.filter(x => !x.is_archived);
    const selectedDataset = selectedMachine ? (selectedMachine.dataset || "ai4i") : "ai4i";
    const compatible = activeMachines.filter(x => (x.dataset || "ai4i") === selectedDataset);
    const opts = compatible.length
      ? compatible.map(x => `<option value="${escapeHtml(x.machine_id)}" ${x.machine_id === selectedMachine?.machine_id ? "selected" : ""}>${escapeHtml(x.machine_id)}${x.name ? " — " + escapeHtml(x.name) : ""}</option>`).join("")
      : `<option value="">No active ${escapeHtml(selectedDataset)} machines registered</option>`;
    const isArchived = Boolean(selectedMachine && selectedMachine.is_archived);
    const canSubmit = !isArchived && compatible.length > 0;

    return `
      ${buildRegisterFormHtml()}
      <div class="interactive-panel" id="predictFormSection">
        <h2>
          <span>Manual Sensor Inference (${selectedDataset === "cmapss" ? "C-MAPSS Engineered Features" : "AI4I Raw Sensors"})</span>
          <span style="font-size:11px; font-weight:400; color:var(--text-secondary);">POST ${selectedDataset === "cmapss" ? "/predict" : "/predict/ai4i"}</span>
        </h2>
        ${isArchived ? `<p style="font-size:12px; color:var(--risk-mod); margin-bottom:10px;">Selected machine is archived. Restore it before submitting predictions.</p>` : ""}
        <div class="form-grid">
          <div class="form-group">
            <label for="inp-machine-id">Registered Active Machine (${escapeHtml(selectedDataset)})</label>
            <select id="inp-machine-id" ${canSubmit ? "" : "disabled"}>${opts}</select>
          </div>
          ${selectedDataset === "cmapss" ? `
            <div class="form-group" style="grid-column: span 2;">
              <label for="inp-cmapss-json">Engineered Features JSON</label>
              <textarea id="inp-cmapss-json" rows="3" placeholder='Paste engineered C-MAPSS feature vector JSON'></textarea>
            </div>
          ` : `
            <div class="form-group"><label for="inp-air-temp">Air Temperature (K)</label><input type="number" id="inp-air-temp" step="0.1" value="300.5"></div>
            <div class="form-group"><label for="inp-proc-temp">Process Temperature (K)</label><input type="number" id="inp-proc-temp" step="0.1" value="310.2"></div>
            <div class="form-group"><label for="inp-rot-speed">Rotational Speed (RPM)</label><input type="number" id="inp-rot-speed" step="1" value="1450"></div>
            <div class="form-group"><label for="inp-torque">Torque (Nm)</label><input type="number" id="inp-torque" step="0.1" value="55.0"></div>
            <div class="form-group"><label for="inp-tool-wear">Tool Wear (min)</label><input type="number" id="inp-tool-wear" step="1" value="160"></div>
            <div class="form-group"><label for="inp-type">Product Variant</label><select id="inp-type"><option value="L">L (Low)</option><option value="M" selected>M (Medium)</option><option value="H">H (High)</option></select></div>
          `}
        </div>
        <input type="hidden" id="inp-pred-dataset" value="${escapeHtml(selectedDataset)}">
        <button type="button" class="btn btn-primary" id="btn-run-prediction" ${canSubmit ? "" : "disabled"}>Run Manual Inference</button>
        <div class="pred-status" id="predStatus" aria-live="polite"></div>
      </div>
    `;
  }

  function buildHistoryAndAdminHtml(selectedMachineId) {
    const scopeLabel = selectedMachineId ? `This Machine (${escapeHtml(selectedMachineId)})` : "Selected Machine";
    const filterMachine = getState().historyFilterMachine;
    return `
      <div class="section" id="historySection">
        <h2>
          <span>Prediction History &amp; Audit Log</span>
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            <button type="button" id="btn-hist-all" class="filter-btn ${filterMachine === null ? "active" : ""}">All Fleet</button>
            ${selectedMachineId ? `<button type="button" id="btn-hist-one" class="filter-btn ${filterMachine === selectedMachineId ? "active" : ""}">${scopeLabel}</button>` : ""}
            <button type="button" id="btn-hist-refresh" class="filter-btn">&#x21bb; Refresh</button>
          </div>
        </h2>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Timestamp (UTC)</th><th>Machine</th><th>Dataset</th><th>Health Status</th><th>Risk Score</th><th>Anomaly</th><th>RUL / Estimate</th><th>Model</th></tr></thead>
            <tbody id="historyTableBody"><tr><td colspan="8" style="text-align:center; color:var(--text-secondary);">Loading prediction history...</td></tr></tbody>
          </table>
        </div>
      </div>

      <div class="section" id="metricsSection">
        <h2><span>Model Validation &amp; Test Benchmarks</span><span style="font-size:11px; font-weight:400; color:var(--text-secondary);">GET /models/info</span></h2>
        <div id="metricsContent" style="font-size:12px; color:var(--text-secondary);">Loading model benchmarks...</div>
      </div>

      ${isAdmin() ? `
      <div class="section" id="adminOrgSection">
        <h2>
          <span>Organization Admin: Members, Invitations &amp; Audit Events</span>
          <button type="button" id="btn-admin-refresh" class="filter-btn">&#x21bb; Refresh Admin</button>
        </h2>
        <p style="font-size:11.5px; color:var(--text-secondary); margin-bottom:10px;">
          Note: Pending invitations are recorded securely, but public invitation acceptance remains disabled (HTTP 503) until email ownership verification is implemented.
        </p>
        <div class="form-grid" style="margin-bottom:10px;">
          <div class="form-group"><label for="inv-email">Invite Email</label><input type="email" id="inv-email" placeholder="engineer@example.com"></div>
          <div class="form-group"><label for="inv-role">Role</label><select id="inv-role"><option value="ENGINEER" selected>ENGINEER</option><option value="VIEWER">VIEWER</option></select></div>
        </div>
        <button type="button" class="btn btn-primary" id="btn-create-invite">Create Invitation</button>
        <div class="pred-status" id="adminInviteStatus" aria-live="polite"></div>
        <div id="adminMembersWrap" style="margin-top:10px; font-size:12px; color:var(--text-secondary);">Loading members...</div>
        <div id="adminInvitesWrap" style="margin-top:8px; font-size:12px; color:var(--text-secondary);">Loading invitations...</div>
        <div id="adminAuditWrap" style="margin-top:8px; font-size:12px; color:var(--text-secondary);">Loading audit events...</div>
      </div>
      ` : ""}
    `;
  }

  function renderMainPanel(fleet, summary, activeId) {
    const mainEl = document.getElementById("compatMain");
    if (!mainEl) return;
    const m = fleet.find(x => x.machine_id === activeId);

    if (!m) {
      const prompt = canWrite()
        ? "Your organization has no registered machines yet. Register your first machine below to begin monitoring and running predictions."
        : "Your organization has no registered machines yet. Your role has read-only access; ask an organization ADMIN or ENGINEER to register machines.";
      mainEl.innerHTML = `
        <div class="empty-state">
          <h2>Welcome to CPMS</h2>
          <p>${escapeHtml(prompt)}</p>
        </div>
        ${buildPredictFormHtml(null)}
        ${buildHistoryAndAdminHtml(null)}
      `;
      bindMainEvents(null);
      loadHistory();
      loadModelsInfo();
      if (isAdmin()) loadAdminData();
      return;
    }

    const evaluated = hasPredictions(m);
    const cachedDetail = detailCache.get(m.machine_id);
    const lp = cachedDetail?.latest_prediction || null;
    const statusText = evaluated ? (m.health_status ?? m.latest_health_status) : "Not Evaluated";
    const rc = evaluated ? riskClass(statusText) : "dim";
    const probVal = evaluated ? (m.failure_probability ?? m.latest_failure_probability) : null;
    const pctDisplay = formatRiskPct(probVal);
    const pctClamped = probVal != null ? Math.min(Math.max(Number(probVal) * 100, 0), 100) : 0;
    const storedThreshold = m.latest_classification_threshold ?? m.classification_threshold ?? null;
    const thresholdText = storedThreshold != null ? `${(Number(storedThreshold) * 100).toFixed(0)}%` : "Unavailable";
    const predFailureVal = m.latest_predicted_failure ?? m.predicted_failure ?? null;
    const predFailureText = predFailureVal === true ? "Failure Predicted" : predFailureVal === false ? "Below Threshold" : "Prediction Status Unavailable";
    const modelVersionText = m.latest_model_version || lp?.model_name || m.latest_model_name || "Unavailable";
    const rulRaw = evaluated ? (m.estimated_rul_cycles ?? m.latest_rul_cycles ?? lp?.estimated_rul_cycles) : null;
    const rulVal = rulRaw != null ? Number(rulRaw).toFixed(1) : "—";
    const heuristic = isHeuristicRul(m);
    const rulLabel = heuristic ? "Estimated remaining life (unvalidated heuristic)" : "Estimated remaining useful life";
    const rulUnitText = rulRaw != null ? (heuristic ? " — Unvalidated heuristic estimate" : ` ${lp?.rul_unit || m.rul_unit || "cycles"}`) : "";
    const rulSubNote = !evaluated
      ? "Run inference to generate estimate"
      : (heuristic ? "Linear tool-wear heuristic (not a trained RUL model)" : "Trained XGBoost RUL regressor");
    const rawAnomalyScore = m.anomaly_score ?? lp?.anomaly_score ?? null;
    const anomalyScore = evaluated && rawAnomalyScore != null ? Number(rawAnomalyScore).toFixed(4) : "Unavailable";
    const isAnom = evaluated && Boolean(m.is_anomaly ?? m.latest_is_anomaly);
    const factors = evaluated ? (m.top_contributing_factors || lp?.shap_factors || []) : [];
    const recommendedAction = m.recommended_action || lp?.recommended_action || null;

    const metaBits = [
      m.name ? `Name: ${m.name}` : null,
      m.machine_type ? `Type: ${m.machine_type}` : null,
      m.manufacturer ? `Mfr: ${m.manufacturer}` : null,
      m.model_number ? `Model: ${m.model_number}` : null,
      m.location ? `Loc: ${m.location}` : null,
    ].filter(Boolean);

    mainEl.innerHTML = `
      <div class="main-top">
        <div class="id-block">
          <div class="id">${escapeHtml(m.machine_id)}</div>
          <div class="sub">${m.is_sample ? "Demonstration Fleet" : (evaluated ? "Stored Prediction Snapshot" : "Registered Machine (Not Evaluated)")} &bull; Dataset: ${escapeHtml(m.dataset || "ai4i")}${m.is_archived ? " &bull; ARCHIVED" : ""}</div>
          ${metaBits.length ? `<div class="sub">${escapeHtml(metaBits.join(" • "))}</div>` : ""}
          ${m.description ? `<div class="sub">${escapeHtml(m.description)}</div>` : ""}
        </div>
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
          <div class="status-pill ${rc}"><span class="dot ${rc}"></span>${escapeHtml(statusText)}</div>
          ${canWrite() ? (
            m.is_archived
              ? `<button type="button" class="btn btn-secondary" id="btn-restore-machine">Restore Machine</button>`
              : `<button type="button" class="btn btn-secondary" id="btn-toggle-edit">Edit Metadata</button><button type="button" class="btn btn-danger" id="btn-archive-machine">Archive</button>`
          ) : ""}
        </div>
      </div>

      ${canWrite() && !m.is_archived ? `
      <div class="interactive-panel" id="editMachinePanel" style="display:none;">
        <h2><span>Edit Machine Metadata (${escapeHtml(m.machine_id)})</span></h2>
        <div class="form-grid">
          <div class="form-group"><label for="edit-name">Name</label><input type="text" id="edit-name" value="${escapeHtml(m.name || "")}"></div>
          <div class="form-group"><label for="edit-type">Machine Type</label><input type="text" id="edit-type" value="${escapeHtml(m.machine_type || "")}"></div>
          <div class="form-group"><label for="edit-manufacturer">Manufacturer</label><input type="text" id="edit-manufacturer" value="${escapeHtml(m.manufacturer || "")}"></div>
          <div class="form-group"><label for="edit-model-number">Model Number</label><input type="text" id="edit-model-number" value="${escapeHtml(m.model_number || "")}"></div>
          <div class="form-group"><label for="edit-location">Location</label><input type="text" id="edit-location" value="${escapeHtml(m.location || "")}"></div>
          <div class="form-group"><label for="edit-description">Description</label><input type="text" id="edit-description" value="${escapeHtml(m.description || "")}"></div>
        </div>
        <button type="button" class="btn btn-primary" id="btn-save-machine">Save Metadata</button>
        <div class="pred-status" id="editStatus" aria-live="polite"></div>
      </div>
      ` : ""}

      <div id="alertsSection"></div>

      <div class="grid">
        <div class="card">
          <div class="label">Model-estimated risk score</div>
          <div class="value ${rc}">${escapeHtml(pctDisplay)}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pctClamped}%; background: var(--risk-${rc === "hi" ? "high" : rc === "mod" ? "mod" : rc === "ok" ? "low" : "uneval"})"></div></div>
          <div class="sub">${evaluated ? `Threshold: ${escapeHtml(thresholdText)} &bull; ${escapeHtml(predFailureText)} &bull; Model: ${escapeHtml(modelVersionText)}` : "No predictions recorded yet"}</div>
        </div>
        <div class="card">
          <div class="label">${escapeHtml(rulLabel)}</div>
          <div class="value">${escapeHtml(rulVal)}<span class="unit">${escapeHtml(rulUnitText)}</span></div>
          <div class="sub">${escapeHtml(rulSubNote)}</div>
        </div>
        <div class="card">
          <div class="label">Anomaly status</div>
          <div class="value ${!evaluated ? "dim" : (isAnom ? "mod" : "ok")}">${!evaluated ? "Not Evaluated" : (isAnom ? "Flagged" : "Normal")}</div>
          <div class="sub">${evaluated ? `score ${escapeHtml(anomalyScore)} • telemetry outlier check (not a confirmed fault)` : "No predictions recorded yet"}</div>
        </div>
      </div>

      <div class="section">
        <h2><span id="shapHeadingText">${factors[0]?.method === "fallback_feature_importance" ? "Top contributing factors (Fallback feature importance — SHAP unavailable)" : "Top contributing factors (SHAP — non-causal attributions)"}</span></h2>
        <div id="shapFactorsContainer"></div>
      </div>

      <div class="action-banner ${rc}">${escapeHtml(evaluated ? (recommendedAction || "Model-estimated risk is below the configured alert threshold. Continue scheduled inspections and routine maintenance.") : "No prediction available. Submit valid sensor data to evaluate this machine.")}</div>

      ${buildPredictFormHtml(m)}
      ${buildHistoryAndAdminHtml(m.machine_id)}
    `;

    renderAlertsSection(fleet, summary);
    renderShapFactors(factors, evaluated);
    bindMainEvents(m.machine_id);
    if (evaluated && !cachedDetail && m.anomaly_score == null) {
      const orgToken = currentOrgToken();
      apiRequest(`/machines/${encodeURIComponent(m.machine_id)}`, { signal: nextRequestSignal() })
        .then((detail) => {
          if (destroyed || orgToken !== currentOrgToken()) return;
          detailCache.set(m.machine_id, detail);
          if (getState().activeMachineId === m.machine_id) {
            renderMainPanel(getState().fleet || fleet, getState().fleetSummary, m.machine_id);
          }
        })
        .catch(() => {});
    }
    loadHistory();
    loadModelsInfo();
    if (isAdmin()) loadAdminData();
    scrollToRouteSection();
  }

  function renderAlertsSection(fleet, summary) {
    const container = document.getElementById("alertsSection");
    if (!container) return;
    const alerts = fleet.filter(m => m.health_status === "HIGH RISK" || m.is_anomaly === true);
    if (alerts.length === 0) {
      const uneval = summary
        ? summary.active_not_evaluated
        : fleet.filter(m => !m.is_archived && !hasPredictions(m)).length;
      const msg = uneval > 0
        ? `0 active alerts among evaluated units (${uneval} active unit${uneval === 1 ? "" : "s"} not yet evaluated).`
        : "0 active alerts among evaluated units. Model risk scores are decision-support estimates, not safety guarantees.";
      container.innerHTML = `
        <div class="alert-box">
          <div class="alert-header"><h3>Fleet Alert Summary</h3><span style="font-size:11px; color:var(--risk-low);">No active alerts</span></div>
          <div class="alert-empty">${escapeHtml(msg)}</div>
        </div>
      `;
      return;
    }
    container.innerHTML = `
      <div class="alert-box">
        <div class="alert-header"><h3>Fleet Alert Summary (${alerts.length})</h3></div>
        <div class="alert-list" id="alertListInner"></div>
      </div>
    `;
    const inner = document.getElementById("alertListInner");
    alerts.forEach(a => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "alert-card";
      const left = document.createElement("span");
      left.textContent = `${a.machine_id} — ${a.health_status || "Anomaly"}`;
      const right = document.createElement("span");
      right.textContent = "Inspect →";
      btn.append(left, right);
      btn.addEventListener("click", () => {
        setState({ activeMachineId: a.machine_id });
        renderCompatShell();
      });
      inner.appendChild(btn);
    });
  }

  function renderShapFactors(factors, evaluated) {
    const container = document.getElementById("shapFactorsContainer");
    if (!container) return;
    if (!evaluated) {
      container.innerHTML = `<div style="font-size:12px; color:var(--text-secondary);">No predictions recorded yet. Run manual inference below to generate SHAP attributions.</div>`;
      return;
    }
    if (!factors || factors.length === 0) {
      container.innerHTML = `<div style="font-size:12px; color:var(--text-secondary);">No SHAP explanation features stored for this record.</div>`;
      return;
    }
    factors.forEach(f => {
      const row = document.createElement("div");
      row.className = "factor-row";
      const fname = document.createElement("div");
      fname.className = "fname";
      fname.textContent = f.feature;
      const track = document.createElement("div");
      track.className = "factor-bar-track";
      const fill = document.createElement("div");
      const val = Number(f.shap_value) || 0;
      fill.className = `factor-bar-fill ${val > 0 ? "up" : "down"}`;
      fill.style.width = `${Math.min(Math.abs(val) * 30, 50)}%`;
      track.appendChild(fill);
      const dir = document.createElement("div");
      dir.className = "factor-dir";
      dir.textContent = f.direction;
      row.append(fname, track, dir);
      container.appendChild(row);
    });
  }

  function scrollToRouteSection() {
    const targetMap = {
      machines: "registerMachineSection",
      predictions: "predictFormSection",
      history: "historySection",
      analytics: "metricsSection",
      organization: "adminOrgSection",
    };
    const targetId = targetMap[route.name];
    if (targetId) {
      const el = document.getElementById(targetId);
      if (el) el.scrollIntoView({ behavior: "auto", block: "start" });
    }
  }

  function bindFilterEvents() {
    const doFilter = async () => {
      const orgToken = currentOrgToken();
      const params = new URLSearchParams();
      const s = (document.getElementById("fleetSearch")?.value || "").trim();
      const d = document.getElementById("filterDataset")?.value || "";
      const stVal = document.getElementById("filterStatus")?.value || "active";
      const rVal = document.getElementById("filterRisk")?.value || "";
      if (s) params.set("search", s);
      if (d) params.set("dataset", d);
      if (stVal) params.set("status", stVal);
      if (rVal) params.set("health_status", rVal);
      try {
        const data = await apiRequest(`/machines?${params.toString()}`, { signal: nextRequestSignal() });
        if (destroyed || orgToken !== currentOrgToken()) return;
        const machines = Array.isArray(data) ? data : (data.machines || []);
        const currentActive = getState().activeMachineId;
        const nextActive = machines.some(x => x.machine_id === currentActive)
          ? currentActive
          : (machines[0]?.machine_id || null);
        setState({ fleet: machines, activeMachineId: nextActive });
        renderMachineList(machines, nextActive);
        renderMainPanel(machines, getState().fleetSummary, nextActive);
      } catch (err) {
        if (!err.isAborted) announceToast(err.message, "error");
      }
    };

    const searchEl = document.getElementById("fleetSearch");
    if (searchEl) {
      searchEl.addEventListener("input", () => {
        window.clearTimeout(searchTimer);
        searchTimer = window.setTimeout(doFilter, 200);
      });
    }
    ["filterDataset", "filterStatus", "filterRisk"].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.addEventListener("change", doFilter);
    });
  }

  function bindMainEvents(selectedId) {
    document.getElementById("btn-register-machine")?.addEventListener("click", handleRegister);
    document.getElementById("btn-run-prediction")?.addEventListener("click", handlePredict);
    document.getElementById("btn-toggle-edit")?.addEventListener("click", () => {
      const p = document.getElementById("editMachinePanel");
      if (p) p.style.display = p.style.display === "none" ? "block" : "none";
    });
    if (selectedId) {
      document.getElementById("btn-save-machine")?.addEventListener("click", () => handleUpdate(selectedId));
      document.getElementById("btn-archive-machine")?.addEventListener("click", () => handleArchive(selectedId));
      document.getElementById("btn-restore-machine")?.addEventListener("click", () => handleRestore(selectedId));
    }
    document.getElementById("btn-hist-all")?.addEventListener("click", () => {
      setState({ historyFilterMachine: null });
      loadHistory();
    });
    document.getElementById("btn-hist-one")?.addEventListener("click", () => {
      setState({ historyFilterMachine: selectedId });
      loadHistory();
    });
    document.getElementById("btn-hist-refresh")?.addEventListener("click", loadHistory);
    document.getElementById("btn-admin-refresh")?.addEventListener("click", loadAdminData);
    document.getElementById("btn-create-invite")?.addEventListener("click", handleCreateInvite);
  }

  async function handleRegister() {
    const statusEl = document.getElementById("regStatus");
    const machineId = (document.getElementById("reg-machine-id")?.value || "").trim();
    if (!machineId) {
      if (statusEl) statusEl.textContent = "Machine ID is required.";
      return;
    }
    const orgToken = currentOrgToken();
    try {
      const created = await apiRequest("/machines", {
        method: "POST",
        body: {
          machine_id: machineId,
          dataset: document.getElementById("reg-dataset")?.value || "ai4i",
          name: (document.getElementById("reg-name")?.value || "").trim() || null,
          machine_type: (document.getElementById("reg-type")?.value || "").trim() || null,
          manufacturer: (document.getElementById("reg-manufacturer")?.value || "").trim() || null,
          model_number: (document.getElementById("reg-model-number")?.value || "").trim() || null,
          location: (document.getElementById("reg-location")?.value || "").trim() || null,
          description: (document.getElementById("reg-description")?.value || "").trim() || null,
        },
      });
      if (destroyed || orgToken !== currentOrgToken()) return;
      announceToast(`Registered ${created.machine_id}`, "success");
      await reloadFleet();
      setState({ activeMachineId: created.machine_id });
      renderCompatShell();
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message;
      announceToast(err.message, "error");
    }
  }

  async function handleUpdate(machineId) {
    const statusEl = document.getElementById("editStatus");
    const orgToken = currentOrgToken();
    try {
      await apiRequest(`/machines/${encodeURIComponent(machineId)}`, {
        method: "PATCH",
        body: {
          name: (document.getElementById("edit-name")?.value || "").trim() || null,
          machine_type: (document.getElementById("edit-type")?.value || "").trim() || null,
          manufacturer: (document.getElementById("edit-manufacturer")?.value || "").trim() || null,
          model_number: (document.getElementById("edit-model-number")?.value || "").trim() || null,
          location: (document.getElementById("edit-location")?.value || "").trim() || null,
          description: (document.getElementById("edit-description")?.value || "").trim() || null,
        },
      });
      if (destroyed || orgToken !== currentOrgToken()) return;
      announceToast(`Updated ${machineId}`, "success");
      await reloadFleet();
      setState({ activeMachineId: machineId });
      renderCompatShell();
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message;
    }
  }

  async function handleArchive(machineId) {
    if (!window.confirm(`Archive machine ${machineId}? Historical predictions will be preserved, and new predictions will be blocked.`)) return;
    const orgToken = currentOrgToken();
    try {
      await apiRequest(`/machines/${encodeURIComponent(machineId)}/archive`, { method: "POST" });
      if (destroyed || orgToken !== currentOrgToken()) return;
      announceToast(`Archived ${machineId}`, "info");
      await reloadFleet();
      renderCompatShell();
    } catch (err) {
      announceToast(err.message, "error");
    }
  }

  async function handleRestore(machineId) {
    const orgToken = currentOrgToken();
    try {
      await apiRequest(`/machines/${encodeURIComponent(machineId)}/restore`, { method: "POST" });
      if (destroyed || orgToken !== currentOrgToken()) return;
      announceToast(`Restored ${machineId}`, "success");
      await reloadFleet();
      setState({ activeMachineId: machineId });
      renderCompatShell();
    } catch (err) {
      announceToast(err.message, "error");
    }
  }

  async function handlePredict() {
    const btn = document.getElementById("btn-run-prediction");
    const statusEl = document.getElementById("predStatus");
    const machineId = (document.getElementById("inp-machine-id")?.value || "").trim();
    const dataset = document.getElementById("inp-pred-dataset")?.value || "ai4i";
    if (!machineId) return;

    let endpoint = "/predict/ai4i";
    let payload;
    if (dataset === "cmapss") {
      endpoint = "/predict";
      try {
        payload = { machine_id: machineId, features: JSON.parse((document.getElementById("inp-cmapss-json")?.value || "").trim() || "{}") };
      } catch (e) {
        if (statusEl) statusEl.textContent = `Invalid JSON: ${e.message}`;
        return;
      }
    } else {
      payload = {
        machine_id: machineId,
        air_temp_k: parseFloat(document.getElementById("inp-air-temp")?.value) || 300.0,
        process_temp_k: parseFloat(document.getElementById("inp-proc-temp")?.value) || 310.0,
        rotational_speed_rpm: parseFloat(document.getElementById("inp-rot-speed")?.value) || 1500,
        torque_nm: parseFloat(document.getElementById("inp-torque")?.value) || 45.0,
        tool_wear_min: parseFloat(document.getElementById("inp-tool-wear")?.value) || 100,
        type: document.getElementById("inp-type")?.value || "M",
      };
    }

    if (btn) btn.disabled = true;
    if (statusEl) statusEl.textContent = "Running model inference and persisting prediction...";
    const orgToken = currentOrgToken();
    try {
      const data = await apiRequest(endpoint, { method: "POST", body: payload });
      if (destroyed || orgToken !== currentOrgToken()) return;
      await reloadFleet();
      const updated = getState().fleet.map(x => (
        x.machine_id === machineId
          ? { ...x, ...data, latest_health_status: data.health_status, latest_failure_probability: data.failure_probability, latest_is_anomaly: data.is_anomaly, latest_rul_cycles: data.estimated_rul_cycles }
          : x
      ));
      setState({ fleet: updated, activeMachineId: machineId });
      renderCompatShell();
      const postEl = document.getElementById("predStatus");
      if (postEl) {
        postEl.textContent = `DB ID #${data.prediction_id ?? "N/A"} | Risk: ${formatRiskPct(data.failure_probability)} | Health: ${data.health_status}`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `Error: ${err.message}`;
      announceToast(err.message, "error");
    } finally {
      const postBtn = document.getElementById("btn-run-prediction");
      if (postBtn) postBtn.disabled = false;
    }
  }

  async function loadHistory() {
    const tbody = document.getElementById("historyTableBody");
    if (!tbody) return;
    const orgToken = currentOrgToken();
    const filterMachine = getState().historyFilterMachine;
    const url = filterMachine ? `/history/${encodeURIComponent(filterMachine)}?page=1&page_size=15` : "/history?page=1&page_size=15";
    try {
      const data = await apiRequest(url, { signal: nextRequestSignal() });
      if (destroyed || orgToken !== currentOrgToken()) return;
      const items = data.items || [];
      tbody.innerHTML = "";
      if (items.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; color:var(--text-secondary);">No predictions stored yet.</td></tr>`;
        return;
      }
      items.forEach(item => {
        const tr = document.createElement("tr");
        const rulTxt = item.estimated_rul_cycles != null
          ? `${Number(item.estimated_rul_cycles).toFixed(1)} (${isHeuristicRul(item) ? "heuristic" : "cycles"})`
          : "—";
        const cells = [
          item.predicted_at,
          item.machine_id,
          item.dataset,
          item.health_status,
          formatRiskPct(item.failure_probability),
          item.is_anomaly ? "Flagged" : "Normal",
          rulTxt,
          item.model_name || "—",
        ];
        cells.forEach(val => {
          const td = document.createElement("td");
          td.textContent = val;
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    } catch (err) {
      if (!err.isAborted) {
        tbody.innerHTML = `<tr><td colspan="8" style="color:var(--risk-high);">${escapeHtml(err.message)}</td></tr>`;
      }
    }
  }

  async function loadModelsInfo() {
    const container = document.getElementById("metricsContent");
    if (!container) return;
    const orgToken = currentOrgToken();
    try {
      const info = await apiRequest("/models/info", { signal: nextRequestSignal() });
      if (destroyed || orgToken !== currentOrgToken()) return;
      const cm = info.cmapss || {};
      const ai = info.ai4i || {};
      container.innerHTML = `
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px;">
          <div class="card">
            <div class="label">C-MAPSS Active Classifier</div>
            <div style="font-weight:600;">${escapeHtml(cm.failure_classifier || "—")} (${escapeHtml(cm.model_version || "—")})</div>
            <div class="sub">Threshold: ${cm.classification_threshold ?? 0.5} &bull; Checksum verified: ${cm.artifact_integrity?.verified ? "Yes" : "No"}</div>
          </div>
          <div class="card">
            <div class="label">AI4I Active Classifier</div>
            <div style="font-weight:600;">${escapeHtml(ai.failure_classifier || "—")} (${escapeHtml(ai.model_version || "—")})</div>
            <div class="sub">Threshold: ${ai.classification_threshold ?? 0.7} &bull; Checksum verified: ${ai.artifact_integrity?.verified ? "Yes" : "No"}</div>
          </div>
        </div>
      `;
    } catch (err) {
      if (!err.isAborted) container.textContent = `Model info unavailable: ${err.message}`;
    }
  }

  async function loadAdminData() {
    if (!isAdmin()) return;
    const orgToken = currentOrgToken();
    try {
      const [mData, iData, aData] = await Promise.all([
        apiRequest("/orgs/members", { signal: nextRequestSignal() }),
        apiRequest("/orgs/invitations", { signal: nextRequestSignal() }),
        apiRequest("/audit-events?page=1&page_size=10", { signal: nextRequestSignal() }),
      ]);
      if (destroyed || orgToken !== currentOrgToken()) return;
      const mEl = document.getElementById("adminMembersWrap");
      const iEl = document.getElementById("adminInvitesWrap");
      const aEl = document.getElementById("adminAuditWrap");
      if (mEl) mEl.textContent = `Members (${mData.total}): ` + mData.members.map(m => `${m.email} [${m.role}${m.is_active ? "" : ", inactive"}]`).join(" | ");
      if (iEl) iEl.textContent = `Invitations (${iData.total}): ` + (iData.invitations.length ? iData.invitations.map(inv => `${inv.email} (${inv.role}, ${inv.status})`).join(" | ") : "None");
      if (aEl) aEl.textContent = `Audit Events (${aData.total}): ` + (aData.events.length ? aData.events.map(ev => `${ev.event_type} (${ev.created_at})`).join(" | ") : "None");
    } catch (err) {
      if (!err.isAborted) announceToast(err.message, "error");
    }
  }

  async function handleCreateInvite() {
    const statusEl = document.getElementById("adminInviteStatus");
    const email = (document.getElementById("inv-email")?.value || "").trim();
    const role = document.getElementById("inv-role")?.value || "ENGINEER";
    if (!email) {
      if (statusEl) statusEl.textContent = "Invite email is required.";
      return;
    }
    try {
      const inv = await apiRequest("/orgs/invitations", { method: "POST", body: { email, role } });
      if (statusEl) statusEl.textContent = `Invitation #${inv.id} recorded for ${inv.email} (${inv.role}).`;
      await loadAdminData();
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message;
    }
  }

  const unsub = subscribe((st) => {
    if (!destroyed && st.user && st.route?.name === route.name) {
      // Re-render only when org changes or fleet updates externally
    }
  });

  renderCompatShell();

  return () => {
    destroyed = true;
    window.clearTimeout(searchTimer);
    unsub();
  };
}
