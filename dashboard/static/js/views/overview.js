/** Stage 07C Dedicated Fleet Overview Dashboard (/dashboard#overview). */
import { ApiError, apiRequest } from "../api.js";
import { computeRiskDistribution, renderEvaluationCoverage, renderRiskDonutSvg } from "../components/charts.js";
import { renderIconSvg } from "../components/icons.js";
import { announceToast } from "../components/toast.js";
import { navigateTo } from "../router.js";
import { canWrite, currentOrgToken, getState, nextRequestSignal, setState } from "../store.js";
import { escapeHtml, formatRiskPct, riskClass } from "../utils.js";

const RISK_TIER_RANK = { "HIGH RISK": 0, "MODERATE RISK": 1, HEALTHY: 2 };

function formatLocalTimestamp(isoStr) {
  if (!isoStr) return "None";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return isoStr;
  return d.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function prioritizeAttentionMachines(machines, limit = 6) {
  const seen = new Set();
  const candidates = [];
  for (const m of machines || []) {
    if (!m || m.is_archived || (m.prediction_count || 0) === 0) continue;
    if (seen.has(m.machine_id)) continue;
    const status = m.latest_health_status ?? m.health_status;
    const isAnom = Boolean(m.latest_is_anomaly ?? m.is_anomaly);
    if (status === "HIGH RISK" || status === "MODERATE RISK" || isAnom) {
      seen.add(m.machine_id);
      candidates.push(m);
    }
  }
  candidates.sort((a, b) => {
    const ra = RISK_TIER_RANK[a.latest_health_status ?? a.health_status] ?? 3;
    const rb = RISK_TIER_RANK[b.latest_health_status ?? b.health_status] ?? 3;
    if (ra !== rb) return ra - rb;
    const aa = (a.latest_is_anomaly ?? a.is_anomaly) ? 0 : 1;
    const ab = (b.latest_is_anomaly ?? b.is_anomaly) ? 0 : 1;
    if (aa !== ab) return aa - ab;
    const pa = Number(a.latest_failure_probability ?? a.failure_probability ?? -1);
    const pb = Number(b.latest_failure_probability ?? b.failure_probability ?? -1);
    if (pb !== pa) return pb - pa;
    const ta = String(a.latest_prediction_at || "");
    const tb = String(b.latest_prediction_at || "");
    if (tb !== ta) return tb.localeCompare(ta);
    return String(a.machine_id).localeCompare(String(b.machine_id));
  });
  return candidates.slice(0, limit);
}

export function mountOverviewView(root) {
  let destroyed = false;
  let isRefreshing = false;
  let lastData = null; // { summary, attentionList, historyItems, archivedIds, refreshedAt, errors }

  function renderLoadingSkeleton() {
    root.innerHTML = `
      <div class="overview-header">
        <div class="overview-title-block">
          <h2>Fleet Overview</h2>
          <p>Loading organization fleet summary and stored prediction telemetry...</p>
        </div>
      </div>
      <div class="kpi-grid" aria-busy="true">
        <div class="card"><div class="skeleton" style="height:68px;"></div></div>
        <div class="card"><div class="skeleton" style="height:68px;"></div></div>
        <div class="card"><div class="skeleton" style="height:68px;"></div></div>
        <div class="card"><div class="skeleton" style="height:68px;"></div></div>
      </div>
      <div class="overview-main-grid">
        <div class="overview-panel"><div class="skeleton" style="height:180px;"></div></div>
        <div class="overview-panel"><div class="skeleton" style="height:180px;"></div></div>
      </div>
    `;
  }

  function navigateToMachinesWithFilter(filterPatch) {
    setState({ pendingCompatFilter: filterPatch });
    navigateTo("#machines");
  }

  function renderQuickActionsHtml() {
    if (canWrite()) {
      return `
        <button type="button" class="btn btn-primary" id="btn-ov-register">Register Machine</button>
        <button type="button" class="btn btn-secondary" id="btn-ov-predict">Run Prediction</button>
        <button type="button" class="btn btn-secondary" id="btn-ov-fleet">View Fleet</button>
      `;
    }
    return `
      <button type="button" class="btn btn-primary" id="btn-ov-fleet">View Fleet</button>
      <button type="button" class="btn btn-secondary" id="btn-ov-history">View History</button>
      <button type="button" class="btn btn-secondary" id="btn-ov-analytics">ML Analytics</button>
    `;
  }

  function renderOverview() {
    if (destroyed || !lastData) return;
    const st = getState();
    const { summary, attentionList, historyItems, archivedIds, refreshedAt, errors, isStale } = lastData;
    const orgName = st.activeOrganization?.name || "Organization";

    const activeCount = summary ? summary.active_machines : null;
    const highCount = summary ? summary.active_high_risk : null;
    const modCount = summary ? summary.active_moderate_risk : null;
    const unevalCount = summary ? summary.active_not_evaluated : null;
    const lowCount = summary ? summary.active_low_risk : null;
    const archivedCount = summary ? summary.archived_machines : null;
    const anomCount = summary ? summary.active_anomaly_flagged : null;
    const totalPreds = summary ? summary.total_predictions : null;
    const evalCount = summary ? Math.max(0, summary.active_machines - summary.active_not_evaluated) : null;

    const distribution = summary ? computeRiskDistribution(summary) : null;
    const latestPredStr = summary?.latest_prediction_at
      ? formatLocalTimestamp(summary.latest_prediction_at)
      : "None";

    const staleHtml = isStale
      ? `<div class="stale-banner" role="status">
           <span>Refresh failed (${escapeHtml(errors.refresh || "network error")}). Displaying previously loaded organization data (stale).</span>
           <button type="button" class="btn btn-secondary" id="btn-ov-retry-stale">Retry</button>
         </div>`
      : "";

    // Empty fleet state
    if (summary && summary.total_machines === 0) {
      root.innerHTML = `
        <div class="overview-header">
          <div class="overview-title-block">
            <h2>Fleet Overview</h2>
            <p>Organization: <strong>${escapeHtml(orgName)}</strong> &bull; Stored prediction intelligence</p>
          </div>
          <div class="overview-controls">
            ${renderQuickActionsHtml()}
            <button type="button" class="btn btn-secondary" id="btn-ov-refresh" aria-label="Refresh overview">
              ${renderIconSvg("refresh", 14)}<span>Refresh</span>
            </button>
          </div>
        </div>
        ${staleHtml}
        <div class="empty-state">
          <h2>Welcome to CPMS</h2>
          <p>${canWrite()
            ? "Your organization has no registered machines yet. Register your first machine to begin tracking model-estimated risk and prediction history."
            : "Your organization has no registered machines yet. Ask an organization ADMIN or ENGINEER to register machines."
          }</p>
        </div>
        <div class="kpi-grid">
          <div class="kpi-card"><span class="kpi-label">Active Machines</span><span class="kpi-value">0</span><span class="kpi-sub">0 archived</span></div>
          <div class="kpi-card"><span class="kpi-label">High-Risk Machines</span><span class="kpi-value hi">0</span><span class="kpi-sub">Active fleet</span></div>
          <div class="kpi-card"><span class="kpi-label">Moderate-Risk Machines</span><span class="kpi-value mod">0</span><span class="kpi-sub">Active fleet</span></div>
          <div class="kpi-card"><span class="kpi-label">Not Evaluated</span><span class="kpi-value dim">0</span><span class="kpi-sub">Awaiting predictions</span></div>
        </div>
      `;
      bindEvents();
      return;
    }

    const summaryUnavailable = !summary;
    const valOrDash = (v) => (v == null ? "Unavailable" : String(v));

    root.innerHTML = `
      <div class="overview-header">
        <div class="overview-title-block">
          <h2>Fleet Overview</h2>
          <p>Organization: <strong>${escapeHtml(orgName)}</strong> &bull; Model-estimated risk &amp; stored telemetry</p>
        </div>
        <div class="overview-controls">
          ${renderQuickActionsHtml()}
          <button type="button" class="btn btn-secondary" id="btn-ov-refresh" ${isRefreshing ? "disabled" : ""} aria-label="Refresh overview">
            ${renderIconSvg("refresh", 14)}<span>${isRefreshing ? "Refreshing..." : "Refresh"}</span>
          </button>
        </div>
      </div>

      <div class="freshness-bar">
        <div class="freshness-items">
          <span>Last overview refresh: <strong class="mono">${escapeHtml(formatLocalTimestamp(refreshedAt))}</strong></span>
          <span>Latest stored prediction: <strong class="mono" title="${escapeHtml(summary?.latest_prediction_at || "")}">${escapeHtml(latestPredStr)}</strong></span>
        </div>
        <span>Stored prediction snapshots (not live streaming telemetry)</span>
      </div>

      ${staleHtml}

      <div class="kpi-grid">
        <button type="button" class="kpi-card is-interactive" id="kpi-active">
          <span class="kpi-label">Active Machines</span>
          <span class="kpi-value">${valOrDash(activeCount)}</span>
          <span class="kpi-sub">${archivedCount != null ? `${archivedCount} archived` : "Unavailable"}</span>
        </button>
        <button type="button" class="kpi-card is-interactive" id="kpi-high">
          <span class="kpi-label">High-Risk Machines</span>
          <span class="kpi-value hi">${valOrDash(highCount)}</span>
          <span class="kpi-sub">Active evaluated units</span>
        </button>
        <button type="button" class="kpi-card is-interactive" id="kpi-mod">
          <span class="kpi-label">Moderate-Risk Machines</span>
          <span class="kpi-value mod">${valOrDash(modCount)}</span>
          <span class="kpi-sub">Active evaluated units</span>
        </button>
        <button type="button" class="kpi-card is-interactive" id="kpi-uneval">
          <span class="kpi-label">Not Evaluated</span>
          <span class="kpi-value dim">${valOrDash(unevalCount)}</span>
          <span class="kpi-sub">Require sensor evaluation</span>
        </button>
      </div>

      <div class="secondary-metrics-strip">
        <span>Low Risk (Active): <strong>${valOrDash(lowCount)}</strong></span>
        <span>Evaluated (Active): <strong>${valOrDash(evalCount)}</strong></span>
        <span>Anomaly Flagged (Active): <strong>${valOrDash(anomCount)}</strong></span>
        <span>Archived: <strong>${valOrDash(archivedCount)}</strong></span>
        <span>Total Stored Predictions (incl. archived history): <strong>${valOrDash(totalPreds)}</strong></span>
      </div>

      <div class="overview-main-grid">
        <section class="overview-panel" aria-labelledby="riskDistHeading">
          <div class="panel-header">
            <h3 id="riskDistHeading">Active Fleet Risk Distribution</h3>
          </div>
          ${summaryUnavailable
            ? `<div class="error-state"><p>Fleet summary unavailable (${escapeHtml(errors.summary || "error")}).</p></div>`
            : `${renderRiskDonutSvg(distribution)}${renderEvaluationCoverage(summary)}`
          }
        </section>

        <section class="overview-panel" aria-labelledby="attentionHeading">
          <div class="panel-header">
            <h3 id="attentionHeading">Equipment Requiring Attention</h3>
            <button type="button" class="filter-btn" id="btn-att-fleet">View Fleet</button>
          </div>
          <div id="attentionBody"></div>
          <p class="disclaimer-note">
            Classifier risk scores are uncalibrated model estimates, not verified failure probabilities or safety guarantees.
            AI4I and C-MAPSS scores are produced by separate model families and are not directly cross-comparable.
          </p>
        </section>
      </div>

      <section class="overview-panel" aria-labelledby="recentPredHeading">
        <div class="panel-header">
          <h3 id="recentPredHeading">Recent Prediction Activity</h3>
          <button type="button" class="filter-btn" id="btn-rec-history">View History</button>
        </div>
        <div id="recentHistoryBody"></div>
      </section>
    `;

    renderAttentionBody(attentionList, summary, errors.attention);
    renderRecentHistoryBody(historyItems, archivedIds, errors.history);
    bindEvents();
  }

  function renderAttentionBody(attentionList, summary, errMsg) {
    const container = document.getElementById("attentionBody");
    if (!container) return;
    if (errMsg) {
      container.innerHTML = `<div class="error-state"><p>Could not load attention queue: ${escapeHtml(errMsg)}</p></div>`;
      return;
    }
    const uneval = summary?.active_not_evaluated ?? 0;
    if (!attentionList || attentionList.length === 0) {
      const unevalNote = uneval > 0
        ? ` ${uneval} active machine${uneval === 1 ? " has" : "s have"} not been evaluated yet.`
        : "";
      container.innerHTML = `
        <div class="empty-state" style="margin-bottom:0; padding:16px;">
          <p>No elevated-risk or anomalous equipment identified in the available predictions.${escapeHtml(unevalNote)}</p>
        </div>
      `;
      return;
    }

    const list = document.createElement("div");
    list.className = "attention-list";
    attentionList.forEach(m => {
      const status = m.latest_health_status ?? m.health_status;
      const rc = riskClass(status);
      const prob = m.latest_failure_probability ?? m.failure_probability;
      const isAnom = Boolean(m.latest_is_anomaly ?? m.is_anomaly);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "attention-item";
      btn.addEventListener("click", () => {
        navigateTo(`#machine/${encodeURIComponent(m.machine_id)}`);
      });

      const meta = document.createElement("div");
      meta.className = "attention-meta";
      const title = document.createElement("div");
      title.className = "attention-title";
      title.textContent = m.name ? `${m.name} (${m.machine_id})` : m.machine_id;
      const sub = document.createElement("div");
      sub.className = "attention-sub";
      const bits = [
        `Dataset: ${m.dataset}`,
        m.location ? `Location: ${m.location}` : null,
        m.latest_prediction_at ? `Updated: ${formatLocalTimestamp(m.latest_prediction_at)}` : null,
      ].filter(Boolean);
      sub.textContent = bits.join(" • ");
      meta.append(title, sub);

      const right = document.createElement("div");
      right.className = "attention-right";
      if (isAnom) {
        const anomPill = document.createElement("span");
        anomPill.className = "status-pill mod";
        anomPill.textContent = "Anomaly Flag";
        right.appendChild(anomPill);
      }
      const pill = document.createElement("span");
      pill.className = `status-pill ${rc}`;
      pill.textContent = `${status} (${formatRiskPct(prob)})`;
      right.appendChild(pill);

      btn.append(meta, right);
      list.appendChild(btn);
    });
    container.innerHTML = "";
    container.appendChild(list);
  }

  function renderRecentHistoryBody(historyItems, archivedIds, errMsg) {
    const container = document.getElementById("recentHistoryBody");
    if (!container) return;
    if (errMsg) {
      container.innerHTML = `<div class="error-state"><p>Could not load prediction history: ${escapeHtml(errMsg)}</p></div>`;
      return;
    }
    if (!historyItems || historyItems.length === 0) {
      container.innerHTML = `<div class="empty-state" style="margin-bottom:0; padding:16px;"><p>No prediction records stored yet.</p></div>`;
      return;
    }

    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    const table = document.createElement("table");
    table.className = "data-table";
    table.innerHTML = `<thead><tr><th>Time (Local)</th><th>Machine</th><th>Dataset</th><th>Risk Tier</th><th>Risk Score</th><th>Anomaly</th><th>Model</th></tr></thead>`;
    const tbody = document.createElement("tbody");

    historyItems.forEach(item => {
      const tr = document.createElement("tr");
      const isArch = archivedIds.has(item.machine_id);
      const tdTime = document.createElement("td");
      tdTime.className = "mono";
      tdTime.title = item.predicted_at || "";
      tdTime.textContent = formatLocalTimestamp(item.predicted_at);

      const tdMachine = document.createElement("td");
      tdMachine.className = "mono";
      tdMachine.textContent = isArch ? `${item.machine_id} [Archived]` : item.machine_id;

      const tdDataset = document.createElement("td");
      tdDataset.textContent = item.dataset;

      const tdTier = document.createElement("td");
      const pill = document.createElement("span");
      pill.className = `status-pill ${riskClass(item.health_status)}`;
      pill.textContent = item.health_status;
      tdTier.appendChild(pill);

      const tdProb = document.createElement("td");
      tdProb.className = "mono";
      tdProb.textContent = formatRiskPct(item.failure_probability);

      const tdAnom = document.createElement("td");
      tdAnom.textContent = item.is_anomaly ? "Flagged" : "Normal";

      const tdModel = document.createElement("td");
      tdModel.textContent = item.model_name || "—";

      tr.append(tdTime, tdMachine, tdDataset, tdTier, tdProb, tdAnom, tdModel);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    container.innerHTML = "";
    container.appendChild(wrap);
  }

  function bindEvents() {
    document.getElementById("btn-ov-refresh")?.addEventListener("click", () => fetchOverviewData({ isManual: true }));
    document.getElementById("btn-ov-retry-stale")?.addEventListener("click", () => fetchOverviewData({ isManual: true }));
    document.getElementById("btn-ov-register")?.addEventListener("click", () => navigateToMachinesWithFilter({ action: "register" }));
    document.getElementById("btn-ov-predict")?.addEventListener("click", () => navigateTo("#predictions"));
    document.getElementById("btn-ov-fleet")?.addEventListener("click", () => navigateTo("#machines"));
    document.getElementById("btn-ov-history")?.addEventListener("click", () => navigateTo("#history"));
    document.getElementById("btn-ov-analytics")?.addEventListener("click", () => navigateTo("#analytics"));
    document.getElementById("btn-att-fleet")?.addEventListener("click", () => navigateTo("#machines"));
    document.getElementById("btn-rec-history")?.addEventListener("click", () => navigateTo("#history"));

    document.getElementById("kpi-active")?.addEventListener("click", () => navigateToMachinesWithFilter({ status: "active" }));
    document.getElementById("kpi-high")?.addEventListener("click", () => navigateToMachinesWithFilter({ status: "active", health_status: "HIGH RISK" }));
    document.getElementById("kpi-mod")?.addEventListener("click", () => navigateToMachinesWithFilter({ status: "active", health_status: "MODERATE RISK" }));
    document.getElementById("kpi-uneval")?.addEventListener("click", () => navigateToMachinesWithFilter({ status: "active", health_status: "NOT_EVALUATED" }));
  }

  async function fetchOverviewData({ isManual = false } = {}) {
    if (isRefreshing) return;
    isRefreshing = true;
    if (lastData) {
      renderOverview();
    } else {
      renderLoadingSkeleton();
    }

    const orgToken = currentOrgToken();
    const signal = nextRequestSignal();
    const errors = {};

    try {
      const [sumRes, riskMachRes, anomMachRes, archMachRes, histRes] = await Promise.allSettled([
        apiRequest("/fleet/summary", { signal }),
        apiRequest("/machines?status=active&sort_by=latest_risk_score&sort_order=desc&page=1&page_size=200", { signal }),
        apiRequest("/machines?status=active&is_anomaly=true&page=1&page_size=50", { signal }),
        apiRequest("/machines?status=archived&page=1&page_size=200", { signal }),
        apiRequest("/history?page=1&page_size=8", { signal }),
      ]);

      if (destroyed || orgToken !== currentOrgToken()) return;

      const results = [sumRes, riskMachRes, anomMachRes, archMachRes, histRes];
      const aborted = results.some(r => r.status === "rejected" && r.reason?.isAborted);
      if (aborted) return;

      const forbidden = results.find(r => r.status === "rejected" && r.reason instanceof ApiError && r.reason.status === 403);
      if (forbidden) {
        root.innerHTML = `<div class="error-state"><h2>Access Denied (HTTP 403)</h2><p>${escapeHtml(forbidden.reason.message)}</p></div>`;
        return;
      }

      if (sumRes.status === "rejected" && riskMachRes.status === "rejected" && histRes.status === "rejected") {
        const msg = sumRes.reason?.message || "Failed to load fleet overview";
        if (lastData) {
          lastData = { ...lastData, isStale: true, errors: { ...lastData.errors, refresh: msg } };
          renderOverview();
          announceToast(`Refresh failed: ${msg}`, "error");
          return;
        }
        root.innerHTML = `
          <div class="error-state">
            <h2>Failed to load Fleet Overview</h2>
            <p>${escapeHtml(msg)}</p>
            <button type="button" class="btn btn-primary" id="btn-ov-err-retry" style="margin-top:12px;">Retry</button>
          </div>
        `;
        document.getElementById("btn-ov-err-retry")?.addEventListener("click", () => fetchOverviewData({ isManual: true }));
        return;
      }

      const summary = sumRes.status === "fulfilled" ? sumRes.value : null;
      if (sumRes.status === "rejected") errors.summary = sumRes.reason?.message || "Error";

      let attentionList = [];
      if (riskMachRes.status === "fulfilled" || anomMachRes.status === "fulfilled") {
        const mRisk = riskMachRes.status === "fulfilled" ? (riskMachRes.value?.machines || []) : [];
        const mAnom = anomMachRes.status === "fulfilled" ? (anomMachRes.value?.machines || []) : [];
        attentionList = prioritizeAttentionMachines([...mRisk, ...mAnom], 6);
      } else {
        errors.attention = riskMachRes.reason?.message || "Error";
      }

      const archivedIds = new Set(
        archMachRes.status === "fulfilled"
          ? (archMachRes.value?.machines || []).map(x => x.machine_id)
          : []
      );

      let historyItems = [];
      if (histRes.status === "fulfilled") {
        historyItems = (histRes.value?.items || []).slice().sort((a, b) => {
          const tc = String(b.predicted_at || "").localeCompare(String(a.predicted_at || ""));
          return tc !== 0 ? tc : Number(b.id || 0) - Number(a.id || 0);
        });
      } else {
        errors.history = histRes.reason?.message || "Error";
      }

      if (summary) {
        setState({ fleetSummary: summary });
      }
      lastData = {
        summary,
        attentionList,
        historyItems,
        archivedIds,
        refreshedAt: new Date().toISOString(),
        errors,
        isStale: false,
      };
      if (isManual) announceToast("Overview refreshed", "success");
    } finally {
      isRefreshing = false;
      if (!destroyed && lastData) renderOverview();
    }
  }

  fetchOverviewData();

  return () => {
    destroyed = true;
  };
}
