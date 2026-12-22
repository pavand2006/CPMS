/** Stage 07E.1: Dedicated Manual Prediction Workspace (/dashboard#predictions). */
import { apiRequest } from "../api.js";
import { renderShapAttribution } from "../components/shap_chart.js";
import { announceToast } from "../components/toast.js";
import { navigateTo } from "../router.js";
import {
  canWrite,
  currentOrgToken,
  getState,
  nextRequestSignal,
  setState,
} from "../store.js";
import {
  escapeHtml,
  formatRiskPct,
  isHeuristicRul,
  riskClass,
} from "../utils.js";

function formatTierLabel(status) {
  if (!status) return "Unavailable";
  if (status === "HEALTHY") return "Low Risk";
  return status;
}

function formatTimestamp(iso) {
  if (!iso) return "Unavailable";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

async function fetchAllActiveMachines(signal) {
  const all = [];
  let page = 1;
  const pageSize = 200;
  while (true) {
    const res = await apiRequest(`/machines?status=active&page=${page}&page_size=${pageSize}`, { signal });
    const items = Array.isArray(res?.machines)
      ? res.machines
      : Array.isArray(res?.items)
      ? res.items
      : [];
    all.push(...items);
    const total = Number(res?.total ?? all.length);
    if (all.length >= total || items.length < pageSize) break;
    page += 1;
  }
  return all;
}

export async function mountPredictionsView(root) {
  const writable = canWrite();
  const pendingTarget = getState().pendingPredictionTarget;
  const pendingCompat = getState().pendingCompatFilter;
  if (pendingTarget) setState({ pendingPredictionTarget: null });
  if (pendingCompat) setState({ pendingCompatFilter: null });

  let preselectedId = pendingTarget?.machine_id || getState().activeMachineId || null;
  let activeMachines = [];
  let modelsInfo = null;
  let selectedMachine = null;
  let lastResult = null;
  let isSubmitting = false;
  let destroyed = false;

  root.innerHTML = `
    <div class="pred-header">
      <div>
        <h2>Manual Sensor Inference</h2>
        <p>Submit organization-scoped sensor readings to run validated predictive maintenance models.</p>
      </div>
      <div class="detail-actions">
        <a href="#machines" class="btn btn-secondary btn-sm">Machine Inventory</a>
      </div>
    </div>
    <div id="pred-models-strip" class="model-status-strip" aria-label="Model availability">
      <div class="model-pill">Loading model availability…</div>
    </div>
    <div id="pred-body">
      <div class="loading-state">Loading active equipment and inference contracts…</div>
    </div>
  `;

  const modelsStrip = root.querySelector("#pred-models-strip");
  const bodyEl = root.querySelector("#pred-body");

  function renderModelsStrip() {
    if (!modelsInfo) {
      modelsStrip.innerHTML = `<div class="model-pill">Model availability unavailable</div>`;
      return;
    }
    const ai = modelsInfo.ai4i || {};
    const cm = modelsInfo.cmapss || {};
    const aiBadge = ai.ready
      ? `<span class="badge badge-info">READY</span>`
      : `<span class="badge badge-danger">UNAVAILABLE</span>`;
    const cmBadge = cm.ready
      ? `<span class="badge badge-info">READY</span>`
      : `<span class="badge badge-danger">UNAVAILABLE</span>`;
    const aiThresh = ai.classification_threshold != null ? formatRiskPct(ai.classification_threshold) : "Unavailable";
    const cmThresh = cm.classification_threshold != null ? formatRiskPct(cm.classification_threshold) : "Unavailable";

    modelsStrip.innerHTML = `
      <div class="model-pill">
        ${aiBadge}
        <span><strong>AI4I 2020</strong> · ${escapeHtml(ai.failure_classifier || "—")} · ${escapeHtml(ai.model_version || "Unavailable")} · Threshold ${escapeHtml(aiThresh)}</span>
      </div>
      <div class="model-pill">
        ${cmBadge}
        <span><strong>NASA C-MAPSS</strong> · ${escapeHtml(cm.failure_classifier || "—")} · ${escapeHtml(cm.model_version || "Unavailable")} · Threshold ${escapeHtml(cmThresh)}</span>
      </div>
    `;
  }

  function renderResultPanel(container) {
    if (!container) return;
    if (!lastResult) {
      container.innerHTML = `
        <section class="card empty-state" aria-label="Prediction result placeholder">
          <h3>No Inference Run Yet</h3>
          <p class="text-muted">Select an active machine, enter valid sensor inputs, and click <strong>Run Prediction</strong> to view model risk, RUL, anomaly status, and feature attributions.</p>
        </section>
      `;
      return;
    }

    const res = lastResult;
    const isCmapss = selectedMachine?.dataset === "cmapss" || res.rul_method === "trained_xgb_regressor";
    const tierText = formatTierLabel(res.health_status);
    const tierBadgeCls = riskClass(res.health_status);
    const probText = formatRiskPct(res.failure_probability);
    const threshText =
      res.classification_threshold != null ? formatRiskPct(res.classification_threshold) : "Unavailable";
    const predFailText =
      res.predicted_failure === true
        ? "Failure Predicted"
        : res.predicted_failure === false
        ? "Below Threshold"
        : "Unavailable";
    const rulValueText =
      res.estimated_rul_cycles != null
        ? isHeuristicRul(res) || !isCmapss
          ? `${Number(res.estimated_rul_cycles).toFixed(1)} — Unvalidated heuristic estimate`
          : `${Number(res.estimated_rul_cycles).toFixed(1)} ${res.rul_unit || "cycles"}`
        : "Unavailable";
    const rulNote = isCmapss
      ? "Trained XGBRegressor RUL estimate (training target capped at 130 cycles)."
      : "Unvalidated tool-wear heuristic (AI4I has no trained RUL regression target).";
    const anomScoreText = res.anomaly_score != null ? Number(res.anomaly_score).toFixed(4) : "Unavailable";

    container.innerHTML = `
      <section class="card" aria-label="Prediction results">
        <div class="card-header" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <h3>Inference Result</h3>
          <span class="badge ${tierBadgeCls}">${escapeHtml(tierText)}</span>
        </div>

        <div class="pred-result-kpis">
          <div class="meta-item">
            <div class="m-k">Model-Estimated Risk Score</div>
            <div class="m-v mono" style="font-size:1.25rem;">${escapeHtml(probText)}</div>
            <p class="text-muted" style="margin:4px 0 0;font-size:0.78rem;">
              Uncalibrated score · Threshold: <strong>${escapeHtml(threshText)}</strong> · Decision: <strong>${escapeHtml(predFailText)}</strong>.
            </p>
          </div>
          <div class="meta-item">
            <div class="m-k">Remaining Useful Life</div>
            <div class="m-v mono">${escapeHtml(rulValueText)}</div>
            <p class="text-muted" style="margin:4px 0 0;font-size:0.78rem;">${escapeHtml(rulNote)}</p>
          </div>
          <div class="meta-item">
            <div class="m-k">Anomaly Detection</div>
            <div class="m-v">
              ${
                res.is_anomaly
                  ? `<span class="badge badge-warning">ANOMALOUS</span>`
                  : `<span class="badge badge-muted">Normal</span>`
              }
              <span class="mono" style="margin-left:6px;">Score: ${escapeHtml(anomScoreText)}</span>
            </div>
            <p class="text-muted" style="margin:4px 0 0;font-size:0.78rem;">
              Flags unusual telemetry patterns; does not by itself confirm an equipment fault.
            </p>
          </div>
        </div>

        <div class="action-banner ${tierBadgeCls}" style="margin-bottom:14px;">
          <strong>Operational Guidance:</strong> ${escapeHtml(res.recommended_action || "Continue scheduled inspections.")}
        </div>

        <div id="pred-shap-container"></div>

        <div class="pred-provenance-grid" aria-label="Prediction provenance">
          <div class="meta-item"><div class="m-k">Machine ID</div><div class="m-v mono">${escapeHtml(res.machine_id)}</div></div>
          <div class="meta-item"><div class="m-k">Dataset Profile</div><div class="m-v">${escapeHtml((selectedMachine?.dataset || (isCmapss ? "cmapss" : "ai4i")).toUpperCase())}</div></div>
          <div class="meta-item"><div class="m-k">Model Version</div><div class="m-v mono">${escapeHtml(res.model_version || "Unavailable")}</div></div>
          <div class="meta-item"><div class="m-k">Record ID</div><div class="m-v mono">${escapeHtml(res.prediction_id != null ? String(res.prediction_id) : "Unavailable")}</div></div>
          <div class="meta-item"><div class="m-k">Timestamp</div><div class="m-v">${escapeHtml(formatTimestamp(res.timestamp))}</div></div>
        </div>

        <div class="pred-form-actions">
          <button type="button" class="btn btn-secondary btn-sm" id="res-inspect-btn">Inspect Machine</button>
          <button type="button" class="btn btn-secondary btn-sm" id="res-history-btn">View Machine History</button>
          <button type="button" class="btn btn-secondary btn-sm" id="res-new-btn">New Prediction</button>
        </div>
      </section>
    `;

    renderShapAttribution(container.querySelector("#pred-shap-container"), {
      factors: res.top_contributing_factors || [],
      explanationMethod: res.explanation_method || null,
    });

    container.querySelector("#res-inspect-btn")?.addEventListener("click", () => {
      navigateTo(`#machine/${encodeURIComponent(res.machine_id)}`);
    });
    container.querySelector("#res-history-btn")?.addEventListener("click", () => {
      setState({ historyFilterMachine: res.machine_id });
      navigateTo("#history");
    });
    container.querySelector("#res-new-btn")?.addEventListener("click", () => {
      lastResult = null;
      renderResultPanel(container);
    });
  }

  function renderWorkspace() {
    if (activeMachines.length === 0) {
      bodyEl.innerHTML = `
        <section class="card empty-state">
          <h3>No Active Equipment Eligible for Inference</h3>
          <p class="text-muted">Only registered, non-archived machines can receive predictions. Register or restore a machine in Machine Inventory first.</p>
          <a href="#machines" class="btn btn-primary">Go to Machine Inventory</a>
        </section>
      `;
      return;
    }

    if (!selectedMachine || !activeMachines.some((m) => m.machine_id === selectedMachine.machine_id)) {
      selectedMachine =
        activeMachines.find((m) => m.machine_id === preselectedId) || activeMachines[0];
    }

    const dataset = (selectedMachine.dataset || "ai4i").toLowerCase();
    const cmapssMeta = modelsInfo?.cmapss?.training_metadata || {};
    const cmapssFeatures = Array.isArray(modelsInfo?.cmapss?.feature_names)
      ? modelsInfo.cmapss.feature_names
      : Array.isArray(cmapssMeta.feature_names)
      ? cmapssMeta.feature_names
      : [];
    const cmapssCount = Number(modelsInfo?.cmapss?.feature_count || cmapssMeta.feature_count || cmapssFeatures.length || 108);
    const modelReady = dataset === "cmapss" ? Boolean(modelsInfo?.cmapss?.ready) : Boolean(modelsInfo?.ai4i?.ready);
    const regTypeUpper = (selectedMachine.machine_type || "").trim().toUpperCase();
    const ai4iTypePreselect = ["L", "M", "H"].includes(regTypeUpper) ? regTypeUpper : "";

    const sensorFormHtml =
      dataset === "cmapss"
        ? `
          <p class="text-muted" style="font-size:0.84rem;margin:0 0 10px;">
            C-MAPSS inference requires a pre-computed <strong>${escapeHtml(String(cmapssCount))}-feature engineered vector</strong> (rolling means, standard deviations, slopes, and baseline deltas), not raw instantaneous sensor readings.
          </p>
          <details style="margin-bottom:10px;">
            <summary style="cursor:pointer;font-size:0.84rem;color:var(--text-secondary);">View Ordered Feature Names (${escapeHtml(String(cmapssFeatures.length || cmapssCount))})</summary>
            <div class="cmapss-feature-list mono">${escapeHtml(cmapssFeatures.join(", ") || "Unavailable")}</div>
          </details>
          <div class="form-group">
            <label for="pred-cmapss-json">Engineered Feature Vector JSON <span aria-hidden="true">*</span></label>
            <textarea id="pred-cmapss-json" rows="6" placeholder='{"op_setting_1": 0.0, ...}'></textarea>
          </div>
          <div style="margin-top:8px;">
            <button type="button" class="btn btn-secondary btn-sm" id="pred-copy-template-btn">Insert Empty Feature Keys Template</button>
          </div>
        `
        : `
          <div class="pred-sensor-grid">
            <div class="form-group">
              <label for="pred-air-temp">Air Temperature (K) <span aria-hidden="true">*</span></label>
              <input id="pred-air-temp" type="number" step="0.1" value="300.0" required />
            </div>
            <div class="form-group">
              <label for="pred-proc-temp">Process Temperature (K) <span aria-hidden="true">*</span></label>
              <input id="pred-proc-temp" type="number" step="0.1" value="310.0" required />
            </div>
            <div class="form-group">
              <label for="pred-rot-speed">Rotational Speed (rpm) <span aria-hidden="true">*</span></label>
              <input id="pred-rot-speed" type="number" step="1" value="1500" required />
            </div>
            <div class="form-group">
              <label for="pred-torque">Torque (Nm) <span aria-hidden="true">*</span></label>
              <input id="pred-torque" type="number" step="0.1" value="42.0" required />
            </div>
            <div class="form-group">
              <label for="pred-tool-wear">Tool Wear (min) <span aria-hidden="true">*</span></label>
              <input id="pred-tool-wear" type="number" step="1" value="100" required />
            </div>
            <div class="form-group">
              <label for="pred-ai4i-type">Machine Type (L/M/H) <span aria-hidden="true">*</span></label>
              <select id="pred-ai4i-type" required>
                <option value="" ${ai4iTypePreselect === "" ? "selected" : ""}>Select type (L, M, or H)</option>
                <option value="L" ${ai4iTypePreselect === "L" ? "selected" : ""}>L (Low)</option>
                <option value="M" ${ai4iTypePreselect === "M" ? "selected" : ""}>M (Medium)</option>
                <option value="H" ${ai4iTypePreselect === "H" ? "selected" : ""}>H (High)</option>
              </select>
            </div>
          </div>
          <p class="text-muted" style="margin:10px 0 0;font-size:0.8rem;">
            Input validation checks required fields and finite numeric values; it does not enforce physical equipment operating limits.
          </p>
        `;

    bodyEl.innerHTML = `
      <div class="pred-workspace-grid">
        <section class="card" aria-label="Sensor inference input">
          <div class="card-header" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
            <h3>Equipment &amp; Sensor Input</h3>
            <span class="badge badge-info">${escapeHtml(dataset.toUpperCase())}</span>
          </div>

          <div class="pred-picker-row">
            <div class="form-group">
              <label for="pred-machine-search">Filter Active Equipment</label>
              <input id="pred-machine-search" type="search" placeholder="Search ID, name, location…" />
            </div>
            <div class="form-group">
              <label for="pred-machine-select">Target Active Machine <span aria-hidden="true">*</span></label>
              <select id="pred-machine-select"></select>
            </div>
          </div>

          <div class="selected-asset-summary" id="pred-asset-summary">
            <span><strong>ID:</strong> <span class="mono">${escapeHtml(selectedMachine.machine_id)}</span></span>
            <span><strong>Name:</strong> ${escapeHtml(selectedMachine.name || "—")}</span>
            <span><strong>Type:</strong> ${escapeHtml(selectedMachine.machine_type || "Unspecified")}</span>
            <span><strong>Location:</strong> ${escapeHtml(selectedMachine.location || "—")}</span>
          </div>

          ${
            !writable
              ? `<div class="pred-validation-box" style="background:rgba(245,158,11,0.12);border-color:rgba(245,158,11,0.4);color:var(--risk-mod);">
                   Read-only role (${escapeHtml(getState().currentRole || "VIEWER")}): inference submission requires ENGINEER or ADMIN access.
                 </div>`
              : ""
          }

          ${
            !modelReady
              ? `<div class="pred-validation-box">The ${escapeHtml(dataset.toUpperCase())} model bundle is currently unavailable on the server.</div>`
              : ""
          }

          <form id="pred-form" novalidate>
            ${sensorFormHtml}
            <div id="pred-error-box" class="pred-validation-box" role="alert" style="display:none;"></div>
            <div id="pred-status-live" class="text-muted" aria-live="polite" style="margin-top:8px;font-size:0.84rem;"></div>
            <div class="pred-form-actions">
              ${
                writable
                  ? `<button type="submit" class="btn btn-primary" id="pred-submit-btn" ${modelReady ? "" : "disabled"}>Run Prediction</button>
                     <button type="button" class="btn btn-secondary" id="pred-reset-btn">Reset Form</button>`
                  : ""
              }
            </div>
          </form>
        </section>

        <div id="pred-result-column"></div>
      </div>
    `;

    const searchEl = bodyEl.querySelector("#pred-machine-search");
    const selectEl = bodyEl.querySelector("#pred-machine-select");
    const resultCol = bodyEl.querySelector("#pred-result-column");
    const errorBox = bodyEl.querySelector("#pred-error-box");
    const liveEl = bodyEl.querySelector("#pred-status-live");
    const formEl = bodyEl.querySelector("#pred-form");
    const submitBtn = bodyEl.querySelector("#pred-submit-btn");
    const resetBtn = bodyEl.querySelector("#pred-reset-btn");

    function populateMachineOptions(query = "") {
      const q = query.trim().toLowerCase();
      const filtered = q
        ? activeMachines.filter((m) =>
            `${m.machine_id} ${m.name || ""} ${m.location || ""} ${m.dataset || ""}`
              .toLowerCase()
              .includes(q)
          )
        : activeMachines;
      if (filtered.length === 0) {
        selectEl.innerHTML = `<option value="">No matching active machines</option>`;
        return;
      }
      selectEl.innerHTML = filtered
        .map(
          (m) =>
            `<option value="${escapeHtml(m.machine_id)}" ${
              m.machine_id === selectedMachine.machine_id ? "selected" : ""
            }>${escapeHtml(m.machine_id)}${m.name ? ` — ${escapeHtml(m.name)}` : ""} (${escapeHtml((m.dataset || "ai4i").toUpperCase())})</option>`
        )
        .join("");
    }

    populateMachineOptions("");
    renderResultPanel(resultCol);

    searchEl?.addEventListener("input", () => {
      populateMachineOptions(searchEl.value);
    });

    selectEl?.addEventListener("change", () => {
      const next = activeMachines.find((m) => m.machine_id === selectEl.value);
      if (!next) return;
      selectedMachine = next;
      preselectedId = next.machine_id;
      setState({ activeMachineId: next.machine_id });
      lastResult = null;
      renderWorkspace();
    });

    bodyEl.querySelector("#pred-copy-template-btn")?.addEventListener("click", () => {
      const ta = bodyEl.querySelector("#pred-cmapss-json");
      if (!ta || cmapssFeatures.length === 0) return;
      const tmpl = {};
      cmapssFeatures.forEach((f) => {
        tmpl[f] = null;
      });
      ta.value = JSON.stringify(tmpl, null, 2);
      ta.focus();
    });

    resetBtn?.addEventListener("click", () => {
      if (errorBox) {
        errorBox.style.display = "none";
        errorBox.textContent = "";
      }
      if (liveEl) liveEl.textContent = "";
      formEl?.reset();
    });

    formEl?.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!writable || isSubmitting || !modelReady) return;
      errorBox.style.display = "none";
      errorBox.textContent = "";

      let endpoint = "/predict/ai4i";
      let payload = null;

      if (dataset === "cmapss") {
        endpoint = "/predict";
        const rawText = (bodyEl.querySelector("#pred-cmapss-json")?.value || "").trim();
        if (!rawText) {
          errorBox.textContent = "Please paste a C-MAPSS engineered feature JSON object.";
          errorBox.style.display = "block";
          return;
        }
        let parsed;
        try {
          parsed = JSON.parse(rawText);
        } catch {
          errorBox.textContent = "Invalid JSON syntax in C-MAPSS feature vector.";
          errorBox.style.display = "block";
          return;
        }
        const features = parsed && typeof parsed === "object" && !Array.isArray(parsed)
          ? parsed.features && typeof parsed.features === "object" && !Array.isArray(parsed.features)
            ? parsed.features
            : parsed
          : null;
        if (!features) {
          errorBox.textContent = "C-MAPSS input must be a JSON object mapping feature names to finite numbers.";
          errorBox.style.display = "block";
          return;
        }
        const keys = Object.keys(features);
        if (keys.length > 128) {
          errorBox.textContent = "Feature vector cannot exceed 128 entries.";
          errorBox.style.display = "block";
          return;
        }
        if (cmapssFeatures.length > 0) {
          const missing = cmapssFeatures.filter((k) => !(k in features));
          const extra = keys.filter((k) => !cmapssFeatures.includes(k));
          if (missing.length > 0) {
            errorBox.textContent = `Missing ${missing.length} required feature(s), starting with: ${missing.slice(0, 4).join(", ")}.`;
            errorBox.style.display = "block";
            return;
          }
          if (extra.length > 0) {
            errorBox.textContent = `Unexpected feature key(s): ${extra.slice(0, 4).join(", ")}.`;
            errorBox.style.display = "block";
            return;
          }
        }
        const cleanFeatures = {};
        for (const k of keys) {
          const num = Number(features[k]);
          if (features[k] === null || features[k] === "" || typeof features[k] === "boolean" || !Number.isFinite(num)) {
            errorBox.textContent = `Feature '${k}' must be a finite number.`;
            errorBox.style.display = "block";
            return;
          }
          cleanFeatures[k] = num;
        }
        payload = { machine_id: selectedMachine.machine_id, features: cleanFeatures };
      } else {
        const fields = [
          ["#pred-air-temp", "Air Temperature (K)"],
          ["#pred-proc-temp", "Process Temperature (K)"],
          ["#pred-rot-speed", "Rotational Speed (rpm)"],
          ["#pred-torque", "Torque (Nm)"],
          ["#pred-tool-wear", "Tool Wear (min)"],
        ];
        const vals = {};
        for (const [sel, label] of fields) {
          const raw = (bodyEl.querySelector(sel)?.value || "").trim();
          const num = Number(raw);
          if (!raw || !Number.isFinite(num)) {
            errorBox.textContent = `${label} must be a finite number.`;
            errorBox.style.display = "block";
            bodyEl.querySelector(sel)?.focus();
            return;
          }
          vals[sel] = num;
        }
        const typeVal = (bodyEl.querySelector("#pred-ai4i-type")?.value || "").trim();
        if (!["L", "M", "H"].includes(typeVal)) {
          errorBox.textContent = "Please select a valid AI4I Machine Type (L, M, or H).";
          errorBox.style.display = "block";
          bodyEl.querySelector("#pred-ai4i-type")?.focus();
          return;
        }
        payload = {
          machine_id: selectedMachine.machine_id,
          air_temp_k: vals["#pred-air-temp"],
          process_temp_k: vals["#pred-proc-temp"],
          rotational_speed_rpm: vals["#pred-rot-speed"],
          torque_nm: vals["#pred-torque"],
          tool_wear_min: vals["#pred-tool-wear"],
          type: typeVal,
        };
      }

      isSubmitting = true;
      const orgToken = currentOrgToken();
      const signal = nextRequestSignal();
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Running Inference…";
      }
      if (liveEl) liveEl.textContent = "Submitting sensor telemetry for inference…";

      try {
        const result = await apiRequest(endpoint, {
          method: "POST",
          body: payload,
          signal,
        });
        if (destroyed || orgToken !== currentOrgToken()) return;
        lastResult = result;
        renderResultPanel(resultCol);
        if (liveEl) liveEl.textContent = `Inference completed for ${result.machine_id}.`;
        announceToast(`Prediction completed for ${result.machine_id}`, "success");
      } catch (err) {
        if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
        const msg =
          err?.status === 0 || err?.message?.toLowerCase().includes("network")
            ? "Network error — do not automatically retry if the backend may have already persisted the prediction; check Prediction History first."
            : err?.message || "Inference request failed.";
        errorBox.textContent = msg;
        errorBox.style.display = "block";
        if (liveEl) liveEl.textContent = msg;
        announceToast(msg, "error");
      } finally {
        isSubmitting = false;
        if (submitBtn && !destroyed) {
          submitBtn.disabled = !modelReady;
          submitBtn.textContent = "Run Prediction";
        }
      }
    });
  }

  const orgToken = currentOrgToken();
  const signal = nextRequestSignal();
  try {
    const [machines, info] = await Promise.all([
      fetchAllActiveMachines(signal),
      apiRequest("/models/info", { signal }).catch(() => null),
    ]);
    if (destroyed || orgToken !== currentOrgToken()) return;
    activeMachines = machines;
    modelsInfo = info;
    renderModelsStrip();
    renderWorkspace();
  } catch (err) {
    if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
    bodyEl.innerHTML = `
      <div class="card error-state">
        <p>${escapeHtml(err?.message || "Failed to load prediction workspace.")}</p>
        <button type="button" class="btn btn-secondary btn-sm" id="pred-retry-btn">Retry</button>
      </div>
    `;
    bodyEl.querySelector("#pred-retry-btn")?.addEventListener("click", () => mountPredictionsView(root));
  }

  return () => {
    destroyed = true;
  };
}
