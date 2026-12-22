import { apiRequest } from "../api.js";
import {
  openArchiveConfirmDialog,
  openEditMachineDialog,
  openRestoreConfirmDialog,
} from "../components/machine_form.js";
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
  hasPredictions,
  isHeuristicRul,
  riskClass,
} from "../utils.js";

function formatTimestamp(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatNumber(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function renderExplanations(lp) {
  const inferredMethod =
    lp.explanation_method ||
    (Array.isArray(lp.shap_factors) && lp.shap_factors.length > 0 ? lp.shap_factors[0]?.method : null) ||
    (Array.isArray(lp.shap_factors) && lp.shap_factors.length > 0 ? "shap_tree_explainer" : "unavailable");
  const isShap = inferredMethod === "shap_tree_explainer";
  const methodLabel = isShap
    ? "SHAP TreeExplainer Attribution"
    : inferredMethod === "fallback_feature_importance"
    ? "Fallback Feature Importance (SHAP unavailable)"
    : "Feature Attribution Unavailable";

  let entries = [];
  if (Array.isArray(lp.shap_factors) && lp.shap_factors.length > 0) {
    entries = lp.shap_factors.map((item) => {
      if (item && typeof item === "object") {
        return {
          name: String(item.feature ?? item.name ?? "feature"),
          value: Number(item.shap_value ?? item.importance ?? item.value ?? 0),
        };
      }
      return { name: String(item), value: 0 };
    });
  } else if (Array.isArray(lp.top_features) && lp.top_features.length > 0) {
    entries = lp.top_features.map((item) => {
      if (Array.isArray(item)) {
        return { name: String(item[0]), value: Number(item[1]) };
      }
      if (item && typeof item === "object") {
        return {
          name: String(item.feature ?? item.name ?? "feature"),
          value: Number(item.shap_value ?? item.importance ?? item.value ?? 0),
        };
      }
      return { name: String(item), value: 0 };
    });
  } else if (lp.shap_values && typeof lp.shap_values === "object") {
    entries = Object.entries(lp.shap_values)
      .map(([name, val]) => ({ name, value: Number(val) }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 8);
  }

  const listHtml =
    entries.length === 0
      ? `<p class="text-muted">No feature attribution values were recorded for this prediction.</p>`
      : `<div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Attribution / Importance</th>
                <th>Direction</th>
              </tr>
            </thead>
            <tbody>
              ${entries
                .map((e) => {
                  const val = Number.isFinite(e.value) ? e.value : 0;
                  const dir =
                    val > 0 ? "Increases Risk" : val < 0 ? "Decreases Risk" : "Neutral (0)";
                  const dirBadge =
                    val > 0 ? "badge-danger" : val < 0 ? "badge-success" : "badge-muted";
                  return `
                    <tr>
                      <td class="mono">${escapeHtml(e.name)}</td>
                      <td class="mono">${escapeHtml(val.toFixed(4))}</td>
                      <td><span class="badge ${dirBadge}">${escapeHtml(dir)}</span></td>
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        </div>`;

  return `
    <section class="card" aria-label="Feature explanations">
      <div class="card-header" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <h3>Feature Attribution</h3>
        <span class="badge ${isShap ? "badge-info" : "badge-warning"}">${escapeHtml(methodLabel)}</span>
      </div>
      ${listHtml}
      <p class="text-muted" style="margin-top:10px;font-size:0.85rem;">
        Non-causal disclaimer: Feature attributions reflect model associations for this specific input vector and do not establish causal root-cause proof.
      </p>
    </section>
  `;
}

export async function mountMachineDetailView(root, rawMachineId) {
  const machineId = decodeURIComponent(String(rawMachineId || "").trim());
  const writable = canWrite();

  if (!machineId) {
    root.innerHTML = `
      <div class="card empty-state">
        <h2>Machine Not Found</h2>
        <p class="text-muted">No machine identifier was provided.</p>
        <a href="#machines" class="btn btn-secondary">Back to Machine Inventory</a>
      </div>
    `;
    return;
  }

  root.innerHTML = `
    <nav class="breadcrumb" aria-label="Breadcrumb">
      <a href="#machines">Machines</a>
      <span aria-hidden="true">/</span>
      <span>${escapeHtml(machineId)}</span>
    </nav>
    <div id="machine-detail-body">
      <div class="loading-state">Loading machine details…</div>
    </div>
  `;

  const bodyEl = root.querySelector("#machine-detail-body");
  let loadSeq = 0;

  async function loadDetail() {
    const seq = ++loadSeq;
    const orgToken = currentOrgToken();
    const signal = nextRequestSignal();
    bodyEl.innerHTML = `<div class="loading-state">Loading machine details…</div>`;

    try {
      const [machine, historyRes] = await Promise.all([
        apiRequest(`/machines/${encodeURIComponent(machineId)}`, { signal }),
        apiRequest(`/history/${encodeURIComponent(machineId)}?page=1&page_size=10`, { signal }),
      ]);
      if (seq !== loadSeq || orgToken !== currentOrgToken()) return;

      const evaluated = hasPredictions(machine) && machine.latest_prediction;
      const lp = machine.latest_prediction;
      const isArchived = Boolean(machine.is_archived);
      const healthBadge = evaluated
        ? `<span class="badge ${riskClass(machine.latest_health_status)}">${escapeHtml(machine.latest_health_status)}</span>`
        : `<span class="badge badge-muted">NOT EVALUATED</span>`;
      const lifecycleBadge = isArchived
        ? `<span class="badge badge-muted">ARCHIVED</span>`
        : `<span class="badge badge-info">ACTIVE</span>`;

      const canPredict = writable && !isArchived;
      const predictDisabledTitle = !writable
        ? "Only ADMIN or ENGINEER roles can run predictions"
        : isArchived
        ? "Restore archived machine before running predictions"
        : "Run ML prediction for this machine";

      const thresholdDisplay =
        machine.latest_classification_threshold != null
          ? formatRiskPct(machine.latest_classification_threshold)
          : "Unavailable";
      const predictedFailureDisplay =
        machine.latest_predicted_failure === true
          ? "Yes"
          : machine.latest_predicted_failure === false
          ? "No"
          : "Unavailable";
      const modelVersionDisplay = machine.latest_model_version || "Unavailable";
      const modelNameDisplay = lp?.model_name || machine.latest_model_name || "Unavailable";
      const rulDisplay =
        lp?.estimated_rul_cycles != null
          ? isHeuristicRul(lp)
            ? `${formatNumber(lp.estimated_rul_cycles, 1)} — Unvalidated heuristic estimate`
            : `${formatNumber(lp.estimated_rul_cycles, 1)} ${lp.rul_unit || "cycles"}`
          : "Unavailable";
      const anomalyScoreDisplay =
        lp?.anomaly_score != null ? formatNumber(lp.anomaly_score, 4) : "Unavailable";

      const latestPredHtml = !evaluated
        ? `
          <section class="card empty-state" aria-label="Latest prediction status">
            <h3>Not Evaluated</h3>
            <p class="text-muted">No predictions have been recorded for this machine yet.</p>
            ${
              canPredict
                ? `<button type="button" class="btn btn-primary" id="md-empty-predict-btn">Run Prediction</button>`
                : ""
            }
          </section>
        `
        : `
          <section class="card" aria-label="Latest prediction summary">
            <div class="card-header" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
              <h3>Latest Prediction Summary</h3>
              <span class="text-muted mono" style="font-size:0.85rem;">Model: ${escapeHtml(modelNameDisplay)} (${escapeHtml(modelVersionDisplay)}) · ${escapeHtml(formatTimestamp(lp.predicted_at))}</span>
            </div>
            <div class="pred-summary-grid">
              <div class="meta-item">
                <div class="m-k">Failure Risk Tier</div>
                <div class="m-v">
                  <span class="badge ${riskClass(lp.health_status || machine.latest_health_status)}">${escapeHtml(lp.health_status || machine.latest_health_status)}</span>
                  <span class="mono" style="margin-left:8px;">${escapeHtml(formatRiskPct(lp.failure_probability))}</span>
                </div>
                <p class="text-muted" style="margin:6px 0 0;font-size:0.8rem;">
                  Uncalibrated model score · Stored threshold: <strong>${escapeHtml(thresholdDisplay)}</strong> · Predicted failure: <strong>${escapeHtml(predictedFailureDisplay)}</strong>.
                </p>
              </div>
              <div class="meta-item">
                <div class="m-k">Remaining Useful Life (RUL)</div>
                <div class="m-v mono">${escapeHtml(rulDisplay)}</div>
                <p class="text-muted" style="margin:6px 0 0;font-size:0.8rem;">
                  ${
                    isHeuristicRul(lp)
                      ? "Unvalidated tool-wear heuristic (AI4I does not use a trained RUL regression model)."
                      : "Trained XGBRegressor RUL estimate (cycles, training target capped at 130)."
                  }
                </p>
              </div>
              <div class="meta-item">
                <div class="m-k">Anomaly Detection</div>
                <div class="m-v">
                  ${
                    lp.is_anomaly
                      ? `<span class="badge badge-warning">ANOMALOUS</span>`
                      : `<span class="badge badge-muted">Normal</span>`
                  }
                  <span class="mono" style="margin-left:8px;">Score: ${escapeHtml(anomalyScoreDisplay)}</span>
                </div>
                <p class="text-muted" style="margin:6px 0 0;font-size:0.8rem;">
                  Isolation Forest novelty signal; anomaly does not by itself confirm a failure.
                </p>
              </div>
            </div>
          </section>
          ${renderExplanations(lp)}
        `;

      const historyItems = Array.isArray(historyRes?.items) ? historyRes.items : [];
      const historyHtml =
        historyItems.length === 0
          ? `<p class="text-muted">No prediction history recorded for this machine yet.</p>`
          : `<div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Health Tier</th>
                    <th>Failure Prob</th>
                    <th>RUL</th>
                    <th>Anomaly</th>
                    <th>Model Version</th>
                  </tr>
                </thead>
                <tbody>
                  ${historyItems
                    .map(
                      (item) => `
                    <tr>
                      <td>${escapeHtml(formatTimestamp(item.predicted_at))}</td>
                      <td><span class="badge ${riskClass(item.health_status)}">${escapeHtml(item.health_status || "—")}</span></td>
                      <td class="mono">${escapeHtml(formatRiskPct(item.failure_probability))}</td>
                      <td class="mono">${escapeHtml(formatNumber(item.estimated_rul_cycles, 1))}${isHeuristicRul(item) ? " (heur.)" : ""}</td>
                      <td>${item.is_anomaly ? `<span class="badge badge-warning">ANOMALOUS</span>` : `<span class="badge badge-muted">Normal</span>`}</td>
                      <td class="mono">${escapeHtml(item.model_name || "—")}</td>
                    </tr>`
                    )
                    .join("")}
                </tbody>
              </table>
            </div>`;

      bodyEl.innerHTML = `
        <header class="detail-header">
          <div class="detail-title-row">
            <h2>${escapeHtml(machine.name || machine.machine_id)}</h2>
            <span class="badge badge-muted mono">${escapeHtml(machine.machine_id)}</span>
            <span class="badge badge-info">${escapeHtml((machine.dataset || "cmapss").toUpperCase())}</span>
            ${lifecycleBadge}
            ${healthBadge}
          </div>
          <div class="detail-actions">
            <button type="button" class="btn btn-primary btn-sm" id="md-predict-btn" ${canPredict ? "" : "disabled"} title="${escapeHtml(predictDisabledTitle)}">
              Run Prediction
            </button>
            <button type="button" class="btn btn-secondary btn-sm" id="md-history-btn">View History</button>
            ${
              writable
                ? `<button type="button" class="btn btn-secondary btn-sm" id="md-edit-btn">Edit Metadata</button>
                   ${
                     isArchived
                       ? `<button type="button" class="btn btn-secondary btn-sm" id="md-restore-btn">Restore</button>`
                       : `<button type="button" class="btn btn-secondary btn-sm" id="md-archive-btn">Archive</button>`
                   }`
                : ""
            }
          </div>
        </header>

        <section class="card" aria-label="Machine metadata">
          <div class="card-header">
            <h3>Asset Metadata</h3>
          </div>
          <div class="meta-grid">
            <div class="meta-item"><div class="m-k">Machine ID (Immutable)</div><div class="m-v mono">${escapeHtml(machine.machine_id)}</div></div>
            <div class="meta-item"><div class="m-k">Dataset Profile (Immutable)</div><div class="m-v">${escapeHtml((machine.dataset || "cmapss").toUpperCase())}</div></div>
            <div class="meta-item"><div class="m-k">Created At (Immutable)</div><div class="m-v">${escapeHtml(formatTimestamp(machine.created_at))}</div></div>
            <div class="meta-item"><div class="m-k">Updated At</div><div class="m-v">${machine.updated_at ? escapeHtml(formatTimestamp(machine.updated_at)) : "—"}</div></div>
            <div class="meta-item"><div class="m-k">Latest Stored Prediction</div><div class="m-v">${machine.latest_prediction_at ? escapeHtml(formatTimestamp(machine.latest_prediction_at)) : "Never"}</div></div>
            <div class="meta-item"><div class="m-k">Lifecycle Status</div><div class="m-v">${isArchived ? "Archived" : "Active"}</div></div>
            ${isArchived || machine.archived_at ? `<div class="meta-item"><div class="m-k">Archived At</div><div class="m-v">${machine.archived_at ? escapeHtml(formatTimestamp(machine.archived_at)) : "—"}</div></div>` : ""}
            <div class="meta-item"><div class="m-k">Machine Name (Editable)</div><div class="m-v">${escapeHtml(machine.name || "—")}</div></div>
            <div class="meta-item"><div class="m-k">Machine Type (Editable)</div><div class="m-v">${escapeHtml(machine.machine_type || "—")}</div></div>
            <div class="meta-item"><div class="m-k">Manufacturer (Editable)</div><div class="m-v">${escapeHtml(machine.manufacturer || "—")}</div></div>
            <div class="meta-item"><div class="m-k">Model Number (Editable)</div><div class="m-v">${escapeHtml(machine.model_number || "—")}</div></div>
            <div class="meta-item"><div class="m-k">Location (Editable)</div><div class="m-v">${escapeHtml(machine.location || "—")}</div></div>
            <div class="meta-item" style="grid-column:1 / -1;"><div class="m-k">Description (Editable)</div><div class="m-v">${escapeHtml(machine.description || "—")}</div></div>
          </div>
        </section>

        ${latestPredHtml}

        <section class="card" aria-label="Recent machine prediction history">
          <div class="card-header" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
            <h3>Recent Prediction History (${escapeHtml(String(historyRes?.total ?? historyItems.length))})</h3>
            <button type="button" class="btn btn-secondary btn-sm" id="md-full-history-btn">View Full History</button>
          </div>
          ${historyHtml}
        </section>
      `;

      const goPredict = () => {
        if (!canPredict) return;
        setState({
          pendingPredictionTarget: {
            machine_id: machine.machine_id,
            dataset: machine.dataset,
          },
        });
        navigateTo("#predictions");
      };

      const goHistory = () => {
        setState({ historyFilterMachine: machine.machine_id });
        navigateTo("#history");
      };

      bodyEl.querySelector("#md-predict-btn")?.addEventListener("click", goPredict);
      bodyEl.querySelector("#md-empty-predict-btn")?.addEventListener("click", goPredict);
      bodyEl.querySelector("#md-history-btn")?.addEventListener("click", goHistory);
      bodyEl.querySelector("#md-full-history-btn")?.addEventListener("click", goHistory);

      bodyEl.querySelector("#md-edit-btn")?.addEventListener("click", () => {
        openEditMachineDialog(machine, { onSuccess: () => loadDetail() });
      });
      bodyEl.querySelector("#md-archive-btn")?.addEventListener("click", () => {
        openArchiveConfirmDialog(machine, { onSuccess: () => loadDetail() });
      });
      bodyEl.querySelector("#md-restore-btn")?.addEventListener("click", () => {
        openRestoreConfirmDialog(machine, { onSuccess: () => loadDetail() });
      });
    } catch (err) {
      if (err?.name === "AbortError" || seq !== loadSeq || orgToken !== currentOrgToken()) {
        return;
      }
      if (err?.status === 404) {
        bodyEl.innerHTML = `
          <div class="card empty-state">
            <h2>Machine Not Found</h2>
            <p class="text-muted">The requested machine could not be found in ${escapeHtml(getState().currentOrg?.name || "this organization")}.</p>
            <a href="#machines" class="btn btn-secondary">Back to Machine Inventory</a>
          </div>
        `;
        return;
      }
      const msg = err?.message || "Failed to load machine details.";
      bodyEl.innerHTML = `
        <div class="card error-state">
          <p>${escapeHtml(msg)}</p>
          <button type="button" class="btn btn-secondary btn-sm" id="md-retry-btn">Retry</button>
        </div>
      `;
      bodyEl.querySelector("#md-retry-btn")?.addEventListener("click", loadDetail);
      announceToast(msg, "error");
    }
  }

  await loadDetail();
}
