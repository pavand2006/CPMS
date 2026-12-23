/** Stage 07E.2: Dedicated Prediction History Workspace (/dashboard#history). */
import { apiRequest } from "../api.js";
import { openDialog } from "../components/dialog.js";
import { renderPagination } from "../components/pagination.js";
import { renderShapAttribution } from "../components/shap_chart.js";
import { announceToast } from "../components/toast.js";
import { navigateTo } from "../router.js";
import {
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

function formatRulShort(item) {
  if (item.estimated_rul_cycles == null) return "—";
  const num = Number(item.estimated_rul_cycles).toFixed(1);
  if (isHeuristicRul(item)) return `${num} (heur.)`;
  return `${num} ${item.rul_unit || "cycles"}`;
}

function formatRulDetail(item) {
  if (item.estimated_rul_cycles == null) return "Unavailable";
  const num = Number(item.estimated_rul_cycles).toFixed(1);
  if (isHeuristicRul(item)) {
    return `${num} — Unvalidated heuristic estimate`;
  }
  return `${num} ${item.rul_unit || "cycles"}`;
}

function buildHistoryQuery(filters) {
  const params = new URLSearchParams();
  if (filters.machineId) params.set("machine_id", filters.machineId);
  if (filters.search.trim()) params.set("search", filters.search.trim());
  if (filters.dataset) params.set("dataset", filters.dataset);
  if (filters.healthStatus) params.set("health_status", filters.healthStatus);
  if (filters.isAnomaly === "true" || filters.isAnomaly === "false") {
    params.set("is_anomaly", filters.isAnomaly);
  }
  if (filters.predictedFailure === "true" || filters.predictedFailure === "false") {
    params.set("predicted_failure", filters.predictedFailure);
  }
  if (filters.modelVersion.trim()) {
    params.set("model_version", filters.modelVersion.trim());
  }
  if (filters.dateFrom) params.set("date_from", filters.dateFrom);
  if (filters.dateTo) params.set("date_to", filters.dateTo);
  params.set("sort_order", filters.sortOrder);
  params.set("page", String(filters.page));
  params.set("page_size", String(filters.pageSize));
  return `/history?${params.toString()}`;
}

export async function mountHistoryView(root) {
  const initialMachine = getState().historyFilterMachine || null;
  const filters = {
    machineId: initialMachine,
    search: "",
    dataset: "",
    healthStatus: "",
    isAnomaly: "",
    predictedFailure: "",
    modelVersion: "",
    dateFrom: "",
    dateTo: "",
    sortOrder: "desc",
    page: 1,
    pageSize: 25,
  };

  let loadSeq = 0;
  let searchTimer = null;
  let destroyed = false;

  root.innerHTML = `
    <div class="hist-header">
      <div>
        <h2>Prediction History</h2>
        <p>Read-only, organization-scoped prediction history and audit log.</p>
      </div>
      <div class="detail-actions">
        <button type="button" class="btn btn-secondary btn-sm" id="hist-refresh-btn">Refresh</button>
      </div>
    </div>

    <div id="hist-machine-banner"></div>

    <div class="kpi-grid" aria-label="Historical prediction summary">
      <div class="kpi-card">
        <div class="kpi-label">Matching Records</div>
        <div class="kpi-value" id="hist-kpi-total">—</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Anomaly-Flagged</div>
        <div class="kpi-value" id="hist-kpi-anom">—</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Distinct Equipment</div>
        <div class="kpi-value" id="hist-kpi-machines">—</div>
      </div>
    </div>

    <div class="hist-summary-meta">
      <span id="hist-scope-label">Scope: All Organization Records</span>
      <span>Note: Legacy records predating provenance capture show unavailable threshold/version metadata.</span>
    </div>

    <section class="card" aria-label="Prediction history filters and table">
      <div class="hist-toolbar">
        <div class="form-group" style="flex:1 1 200px;min-width:180px;">
          <label for="hist-search">Search Machine</label>
          <input id="hist-search" type="search" placeholder="Machine ID or name…" />
        </div>
        <div class="form-group">
          <label for="hist-dataset">Dataset</label>
          <select id="hist-dataset">
            <option value="">All Datasets</option>
            <option value="cmapss">C-MAPSS</option>
            <option value="ai4i">AI4I 2020</option>
          </select>
        </div>
        <div class="form-group">
          <label for="hist-health">Risk Tier</label>
          <select id="hist-health">
            <option value="">All Tiers</option>
            <option value="HIGH RISK">High Risk</option>
            <option value="MODERATE RISK">Moderate Risk</option>
            <option value="HEALTHY">Low Risk</option>
          </select>
        </div>
        <div class="form-group">
          <label for="hist-anomaly">Anomaly</label>
          <select id="hist-anomaly">
            <option value="">All States</option>
            <option value="true">Anomalous Only</option>
            <option value="false">Normal Only</option>
          </select>
        </div>
        <div class="form-group">
          <label for="hist-decision">Decision</label>
          <select id="hist-decision">
            <option value="">All Decisions</option>
            <option value="true">Failure Predicted</option>
            <option value="false">Below Threshold</option>
          </select>
        </div>
        <div class="form-group">
          <label for="hist-version">Model Version</label>
          <input id="hist-version" type="text" placeholder="e.g. stage05b-…" />
        </div>
        <div class="form-group">
          <label for="hist-date-from">From (UTC)</label>
          <input id="hist-date-from" type="date" />
        </div>
        <div class="form-group">
          <label for="hist-date-to">To (UTC)</label>
          <input id="hist-date-to" type="date" />
        </div>
        <div class="form-group">
          <label for="hist-sort">Sort Order</label>
          <select id="hist-sort">
            <option value="desc">Newest First</option>
            <option value="asc">Oldest First</option>
          </select>
        </div>
        <button type="button" class="btn btn-secondary btn-sm" id="hist-clear-btn">Clear Filters</button>
      </div>

      <div id="hist-error-banner" class="pred-validation-box" role="alert" style="display:none;margin-bottom:12px;"></div>

      <div id="hist-table-region">
        <div class="loading-state">Loading prediction history…</div>
      </div>
      <div id="hist-pagination-bar"></div>
    </section>
  `;

  const bannerEl = root.querySelector("#hist-machine-banner");
  const scopeLabel = root.querySelector("#hist-scope-label");
  const searchEl = root.querySelector("#hist-search");
  const datasetEl = root.querySelector("#hist-dataset");
  const healthEl = root.querySelector("#hist-health");
  const anomalyEl = root.querySelector("#hist-anomaly");
  const decisionEl = root.querySelector("#hist-decision");
  const versionEl = root.querySelector("#hist-version");
  const dateFromEl = root.querySelector("#hist-date-from");
  const dateToEl = root.querySelector("#hist-date-to");
  const sortEl = root.querySelector("#hist-sort");
  const clearBtn = root.querySelector("#hist-clear-btn");
  const refreshBtn = root.querySelector("#hist-refresh-btn");
  const errorBanner = root.querySelector("#hist-error-banner");
  const tableRegion = root.querySelector("#hist-table-region");
  const paginationBar = root.querySelector("#hist-pagination-bar");

  function hasAnyFilter() {
    return Boolean(
      filters.machineId ||
        filters.search.trim() ||
        filters.dataset ||
        filters.healthStatus ||
        filters.isAnomaly ||
        filters.predictedFailure ||
        filters.modelVersion.trim() ||
        filters.dateFrom ||
        filters.dateTo
    );
  }

  function renderMachineBanner() {
    if (!filters.machineId) {
      bannerEl.innerHTML = "";
      return;
    }
    bannerEl.innerHTML = `
      <div class="hist-scope-banner">
        <span>Showing prediction history for machine <strong class="mono">${escapeHtml(filters.machineId)}</strong> (including archived status if applicable).</span>
        <button type="button" class="btn btn-secondary btn-sm" id="hist-clear-machine-btn">Clear Machine Filter</button>
      </div>
    `;
    bannerEl.querySelector("#hist-clear-machine-btn")?.addEventListener("click", () => {
      filters.machineId = null;
      filters.page = 1;
      setState({ historyFilterMachine: null });
      renderMachineBanner();
      loadHistory();
    });
  }

  function resetAllFilters() {
    filters.machineId = null;
    filters.search = "";
    filters.dataset = "";
    filters.healthStatus = "";
    filters.isAnomaly = "";
    filters.predictedFailure = "";
    filters.modelVersion = "";
    filters.dateFrom = "";
    filters.dateTo = "";
    filters.sortOrder = "desc";
    filters.page = 1;
    setState({ historyFilterMachine: null });
    searchEl.value = "";
    datasetEl.value = "";
    healthEl.value = "";
    anomalyEl.value = "";
    decisionEl.value = "";
    versionEl.value = "";
    dateFromEl.value = "";
    dateToEl.value = "";
    sortEl.value = "desc";
    errorBanner.style.display = "none";
    renderMachineBanner();
    loadHistory();
  }

  async function openInspector(predictionId) {
    const orgToken = currentOrgToken();
    const signal = nextRequestSignal();
    try {
      const detail = await apiRequest(`/history/records/${encodeURIComponent(String(predictionId))}`, { signal });
      if (destroyed || orgToken !== currentOrgToken()) return;

      const tierText = formatTierLabel(detail.health_status);
      const tierCls = riskClass(detail.health_status);
      const isCmapss = (detail.dataset || "").toLowerCase() === "cmapss";
      const rulNote = isCmapss
        ? "Trained XGBRegressor RUL estimate (target capped at 130 cycles)."
        : "Unvalidated tool-wear heuristic (AI4I has no trained RUL regression target).";
      const inputsJson =
        detail.input_features && typeof detail.input_features === "object"
          ? JSON.stringify(detail.input_features, null, 2)
          : null;

      openDialog({
        title: `Prediction Record #${detail.id}`,
        description: `${detail.machine_name ? `${detail.machine_name} (${detail.machine_id})` : detail.machine_id} · ${formatTimestamp(detail.predicted_at)}`,
        bodyHtml: `
          <div class="hist-inspector-grid">
            <div class="meta-item">
              <div class="m-k">Machine</div>
              <div class="m-v">
                <span class="mono">${escapeHtml(detail.machine_id)}</span>
                ${detail.machine_is_archived ? `<span class="badge badge-muted" style="margin-left:6px;">ARCHIVED</span>` : ""}
              </div>
              <div class="text-muted" style="font-size:0.78rem;">${escapeHtml(detail.machine_name || "Unnamed")}</div>
            </div>
            <div class="meta-item">
              <div class="m-k">Model-Estimated Risk</div>
              <div class="m-v">
                <span class="badge ${tierCls}">${escapeHtml(tierText)}</span>
                <span class="mono" style="margin-left:6px;">${escapeHtml(formatRiskPct(detail.failure_probability))}</span>
              </div>
              <div class="text-muted" style="font-size:0.78rem;">Uncalibrated model score</div>
            </div>
            <div class="meta-item">
              <div class="m-k">Anomaly Status</div>
              <div class="m-v">
                ${
                  detail.is_anomaly
                    ? `<span class="badge badge-warning">ANOMALOUS</span>`
                    : `<span class="badge badge-muted">Normal</span>`
                }
                <span class="mono" style="margin-left:6px;">${escapeHtml(Number(detail.anomaly_score).toFixed(4))}</span>
              </div>
              <div class="text-muted" style="font-size:0.78rem;">Not a failure probability</div>
            </div>
            <div class="meta-item">
              <div class="m-k">RUL Estimate</div>
              <div class="m-v mono">${escapeHtml(formatRulDetail(detail))}</div>
              <div class="text-muted" style="font-size:0.78rem;">${escapeHtml(rulNote)}</div>
            </div>
            <div class="meta-item">
              <div class="m-k">Dataset &amp; Provenance</div>
              <div class="m-v">${escapeHtml((detail.dataset || "").toUpperCase())} · ${escapeHtml(detail.model_name || "Unavailable")}</div>
              <div class="text-muted" style="font-size:0.78rem;">
                Version: <span class="mono">${escapeHtml(detail.model_version || "Not stored")}</span> ·
                Threshold: <span class="mono">${detail.classification_threshold != null ? escapeHtml(formatRiskPct(detail.classification_threshold)) : "Not stored"}</span> ·
                Decision: ${detail.predicted_failure === true ? "Failure Predicted" : detail.predicted_failure === false ? "Below Threshold" : "Not stored"}
              </div>
            </div>
          </div>

          <div class="action-banner ${tierCls}" style="margin-bottom:14px;">
            <strong>Stored Guidance:</strong> ${escapeHtml(detail.recommended_action || "Unavailable")}
          </div>

          <div id="hist-inspector-shap"></div>

          <details style="margin-top:14px;">
            <summary style="cursor:pointer;font-size:0.84rem;color:var(--text-secondary);">Submitted Sensor Inputs / Engineered Features</summary>
            ${
              inputsJson
                ? `<pre class="hist-inputs-pre mono">${escapeHtml(inputsJson)}</pre>`
                : `<p class="text-muted" style="font-size:0.82rem;margin-top:6px;">No input features stored for this record.</p>`
            }
          </details>
        `,
        confirmLabel: "Inspect Machine",
        cancelLabel: "Close",
        onMount: ({ dialog }) => {
          renderShapAttribution(dialog.querySelector("#hist-inspector-shap"), {
            factors: detail.shap_factors || [],
            explanationMethod: detail.explanation_method || null,
          });
        },
        onConfirm: ({ close }) => {
          close();
          navigateTo(`#machine/${encodeURIComponent(detail.machine_id)}`);
        },
      });
    } catch (err) {
      if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
      announceToast(err?.message || "Failed to load prediction record.", "error");
    }
  }

  function renderTable(data) {
    const items = Array.isArray(data?.items) ? data.items : [];
    const total = Number(data?.total ?? items.length);
    const sum = data?.summary || {
      total_records: total,
      anomaly_flagged_records: items.filter((x) => x.is_anomaly).length,
      distinct_machines: new Set(items.map((x) => x.machine_id)).size,
    };

    root.querySelector("#hist-kpi-total").textContent = String(sum.total_records ?? total);
    root.querySelector("#hist-kpi-anom").textContent = String(sum.anomaly_flagged_records ?? 0);
    root.querySelector("#hist-kpi-machines").textContent = String(sum.distinct_machines ?? 0);
    scopeLabel.textContent = hasAnyFilter()
      ? "Scope: Current Filtered Records (organization-wide totals)"
      : "Scope: All Organization Records";

    if (total === 0) {
      paginationBar.innerHTML = "";
      if (!hasAnyFilter()) {
        tableRegion.innerHTML = `
          <div class="empty-state">
            <h3>No prediction history recorded yet</h3>
            <p class="text-muted">Predictions submitted from the Manual Prediction Workspace will appear here as an immutable audit log.</p>
            <a href="#predictions" class="btn btn-primary btn-sm">Go to Manual Predictions</a>
          </div>
        `;
      } else {
        tableRegion.innerHTML = `
          <div class="empty-state">
            <h3>No prediction records match the current filters</h3>
            <p class="text-muted">Try widening your date range or clearing active filters.</p>
            <button type="button" class="btn btn-secondary btn-sm" id="hist-empty-clear-btn">Clear Filters</button>
          </div>
        `;
        tableRegion.querySelector("#hist-empty-clear-btn")?.addEventListener("click", resetAllFilters);
      }
      return;
    }

    const rowsHtml = items
      .map((item) => {
        const tierText = formatTierLabel(item.health_status);
        const tierCls = riskClass(item.health_status);
        const archBadge = item.machine_is_archived
          ? ` <span class="badge badge-muted">ARCHIVED</span>`
          : "";
        return `
          <tr>
            <td class="mono">#${escapeHtml(String(item.id))}</td>
            <td>
              <a class="machine-link" href="#machine/${encodeURIComponent(item.machine_id)}">${escapeHtml(item.machine_name || item.machine_id)}</a>
              <span class="machine-id-sub">${escapeHtml(item.machine_id)} · ${escapeHtml((item.dataset || "").toUpperCase())}${archBadge}</span>
            </td>
            <td>
              <span class="badge ${tierCls}">${escapeHtml(tierText)}</span>
              <span class="mono" style="margin-left:4px;">${escapeHtml(formatRiskPct(item.failure_probability))}</span>
            </td>
            <td>${item.is_anomaly ? `<span class="badge badge-warning">ANOMALOUS</span>` : `<span class="badge badge-muted">Normal</span>`}</td>
            <td class="mono">${escapeHtml(formatRulShort(item))}</td>
            <td>${escapeHtml(formatTimestamp(item.predicted_at))}</td>
            <td>
              <button type="button" class="btn btn-secondary btn-sm" data-inspect-id="${escapeHtml(String(item.id))}">View Details</button>
            </td>
          </tr>
        `;
      })
      .join("");

    tableRegion.innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Record</th>
              <th>Machine</th>
              <th>Risk</th>
              <th>Anomaly</th>
              <th>RUL</th>
              <th>Timestamp</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;

    tableRegion.querySelectorAll("button[data-inspect-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.inspectId;
        if (id) openInspector(id);
      });
    });

    renderPagination(paginationBar, {
      page: Number(data.page ?? filters.page),
      pageSize: Number(data.page_size ?? filters.pageSize),
      total,
      onPageChange: (nextPage) => {
        filters.page = nextPage;
        loadHistory();
      },
      onPageSizeChange: (nextSize) => {
        filters.pageSize = nextSize;
        filters.page = 1;
        loadHistory();
      },
    });
  }

  async function loadHistory() {
    errorBanner.style.display = "none";
    errorBanner.textContent = "";

    if (filters.dateFrom && filters.dateTo && filters.dateFrom > filters.dateTo) {
      errorBanner.textContent = "Start date (From) must not be after end date (To).";
      errorBanner.style.display = "block";
      return;
    }

    const seq = ++loadSeq;
    const orgToken = currentOrgToken();
    const signal = nextRequestSignal();
    tableRegion.innerHTML = `<div class="loading-state">Loading prediction history…</div>`;

    try {
      const data = await apiRequest(buildHistoryQuery(filters), { signal });
      if (destroyed || seq !== loadSeq || orgToken !== currentOrgToken()) return;
      renderTable(data);
    } catch (err) {
      if (err?.name === "AbortError" || destroyed || seq !== loadSeq || orgToken !== currentOrgToken()) {
        return;
      }
      const msg = err?.message || "Failed to load prediction history.";
      tableRegion.innerHTML = `
        <div class="error-state">
          <p>${escapeHtml(msg)}</p>
          <button type="button" class="btn btn-secondary btn-sm" id="hist-retry-btn">Retry</button>
        </div>
      `;
      tableRegion.querySelector("#hist-retry-btn")?.addEventListener("click", loadHistory);
      announceToast(msg, "error");
    }
  }

  searchEl.addEventListener("input", () => {
    filters.search = searchEl.value;
    filters.page = 1;
    if (searchTimer) clearTimeout(searchTimer);
    searchTimer = setTimeout(loadHistory, 220);
  });

  datasetEl.addEventListener("change", () => {
    filters.dataset = datasetEl.value;
    filters.page = 1;
    loadHistory();
  });

  healthEl.addEventListener("change", () => {
    filters.healthStatus = healthEl.value;
    filters.page = 1;
    loadHistory();
  });

  anomalyEl.addEventListener("change", () => {
    filters.isAnomaly = anomalyEl.value;
    filters.page = 1;
    loadHistory();
  });

  decisionEl.addEventListener("change", () => {
    filters.predictedFailure = decisionEl.value;
    filters.page = 1;
    loadHistory();
  });

  versionEl.addEventListener("change", () => {
    filters.modelVersion = versionEl.value;
    filters.page = 1;
    loadHistory();
  });

  dateFromEl.addEventListener("change", () => {
    filters.dateFrom = dateFromEl.value;
    filters.page = 1;
    loadHistory();
  });

  dateToEl.addEventListener("change", () => {
    filters.dateTo = dateToEl.value;
    filters.page = 1;
    loadHistory();
  });

  sortEl.addEventListener("change", () => {
    filters.sortOrder = sortEl.value;
    filters.page = 1;
    loadHistory();
  });

  clearBtn.addEventListener("click", resetAllFilters);
  refreshBtn.addEventListener("click", loadHistory);

  renderMachineBanner();
  await loadHistory();

  return () => {
    destroyed = true;
    if (searchTimer) {
      clearTimeout(searchTimer);
      searchTimer = null;
    }
  };
}
