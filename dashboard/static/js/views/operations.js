/** Read-Only Alerts & Maintenance Views (/dashboard#alerts, /dashboard#maintenance). */
import { apiRequest } from "../api.js";
import { currentOrgToken, nextRequestSignal } from "../store.js";
import { escapeHtml, formatRiskPct, riskClass } from "../utils.js";

function tierLabel(status) {
  if (!status) return "Not Evaluated";
  return status === "HEALTHY" ? "Low Risk" : status;
}

export async function mountAlertsView(root) {
  let destroyed = false;
  root.innerHTML = `
    <div class="pred-header">
      <div>
        <h2>Fleet Alerts</h2>
        <p>Read-only operational view of high-risk, moderate-risk, and anomaly-flagged active equipment.</p>
      </div>
      <a href="#machines" class="btn btn-secondary btn-sm">Machine Inventory</a>
    </div>
    <div id="alerts-body"><div class="loading-state">Loading fleet alerts…</div></div>
  `;

  const bodyEl = root.querySelector("#alerts-body");
  const orgToken = currentOrgToken();
  const signal = nextRequestSignal();

  try {
    const [summary, attention] = await Promise.all([
      apiRequest("/fleet/summary", { signal }),
      apiRequest("/fleet/attention?limit=50", { signal }),
    ]);
    if (destroyed || orgToken !== currentOrgToken()) return;

    const list = Array.isArray(attention?.machines) ? attention.machines : [];
    const high = list.filter((m) => m.latest_health_status === "HIGH RISK");
    const mod = list.filter((m) => m.latest_health_status === "MODERATE RISK");
    const anom = list.filter((m) => m.latest_is_anomaly);

    const renderGroup = (title, items, emptyText) => `
      <section class="card" style="margin-bottom:16px;">
        <div class="card-header"><h3>${escapeHtml(title)} (${escapeHtml(String(items.length))})</h3></div>
        ${
          items.length === 0
            ? `<p class="text-muted">${escapeHtml(emptyText)}</p>`
            : `<div class="table-wrap">
                <table class="data-table">
                  <thead><tr><th>Machine</th><th>Dataset</th><th>Risk Tier</th><th>Risk Score</th><th>Anomaly</th><th>Action</th></tr></thead>
                  <tbody>
                    ${items
                      .map(
                        (m) => `
                      <tr>
                        <td>
                          <a class="machine-link" href="#machine/${encodeURIComponent(m.machine_id)}">${escapeHtml(m.name || m.machine_id)}</a>
                          <span class="machine-id-sub">${escapeHtml(m.machine_id)}</span>
                        </td>
                        <td><span class="badge badge-info">${escapeHtml((m.dataset || "").toUpperCase())}</span></td>
                        <td><span class="badge ${riskClass(m.latest_health_status)}">${escapeHtml(tierLabel(m.latest_health_status))}</span></td>
                        <td class="mono">${escapeHtml(formatRiskPct(m.latest_failure_probability))}</td>
                        <td>${m.latest_is_anomaly ? `<span class="badge badge-warning">ANOMALOUS</span>` : `<span class="badge badge-muted">Normal</span>`}</td>
                        <td><a class="btn btn-secondary btn-sm" href="#machine/${encodeURIComponent(m.machine_id)}">Inspect</a></td>
                      </tr>`
                      )
                      .join("")}
                  </tbody>
                </table>
              </div>`
        }
      </section>
    `;

    bodyEl.innerHTML = `
      <div class="kpi-grid" style="margin-bottom:18px;">
        <div class="kpi-card"><div class="kpi-label">High Risk</div><div class="kpi-value">${escapeHtml(String(summary.active_high_risk ?? high.length))}</div></div>
        <div class="kpi-card"><div class="kpi-label">Moderate Risk</div><div class="kpi-value">${escapeHtml(String(summary.active_moderate_risk ?? mod.length))}</div></div>
        <div class="kpi-card"><div class="kpi-label">Anomaly-Flagged</div><div class="kpi-value">${escapeHtml(String(summary.active_anomaly_flagged ?? anom.length))}</div></div>
      </div>
      ${renderGroup("High Risk Equipment", high, "No active equipment currently in High Risk tier.")}
      ${renderGroup("Moderate Risk Equipment", mod, "No active equipment currently in Moderate Risk tier.")}
      ${renderGroup("Anomaly-Flagged Equipment", anom, "No active equipment currently flagged for telemetry anomalies.")}
    `;
  } catch (err) {
    if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
    bodyEl.innerHTML = `<div class="card error-state"><p>${escapeHtml(err?.message || "Failed to load fleet alerts.")}</p></div>`;
  }

  return () => {
    destroyed = true;
  };
}

export async function mountMaintenanceView(root) {
  let destroyed = false;
  root.innerHTML = `
    <div class="pred-header">
      <div>
        <h2>Maintenance Guidance</h2>
        <p>Read-only decision-support recommendations derived from stored model predictions.</p>
      </div>
      <a href="#predictions" class="btn btn-secondary btn-sm">Run Inference</a>
    </div>
    <div id="maint-body"><div class="loading-state">Loading maintenance recommendations…</div></div>
  `;

  const bodyEl = root.querySelector("#maint-body");
  const orgToken = currentOrgToken();
  const signal = nextRequestSignal();

  try {
    const [attention, history] = await Promise.all([
      apiRequest("/fleet/attention?limit=50", { signal }),
      apiRequest("/history?page=1&page_size=100", { signal }),
    ]);
    if (destroyed || orgToken !== currentOrgToken()) return;

    const latestActionByMachine = new Map();
    for (const item of history?.items || []) {
      if (!latestActionByMachine.has(item.machine_id) && item.recommended_action) {
        latestActionByMachine.set(item.machine_id, item.recommended_action);
      }
    }

    const machines = Array.isArray(attention?.machines) ? attention.machines : [];
    bodyEl.innerHTML = `
      <div class="action-banner mod" style="margin-bottom:16px;">
        <strong>Decision-Support Disclaimer:</strong> Recommended actions are generated from uncalibrated predictive models and anomaly flags. They are not automated work orders or certified safety assessments.
      </div>
      <section class="card">
        <div class="card-header"><h3>Equipment Requiring Attention (${escapeHtml(String(machines.length))})</h3></div>
        ${
          machines.length === 0
            ? `<p class="text-muted">No active evaluated machines currently require elevated maintenance attention.</p>`
            : `<div class="table-wrap">
                <table class="data-table">
                  <thead><tr><th>Machine</th><th>Risk Tier</th><th>Anomaly</th><th>Recommended Action</th><th>Details</th></tr></thead>
                  <tbody>
                    ${machines
                      .map((m) => {
                        const action =
                          latestActionByMachine.get(m.machine_id) ||
                          "Inspect latest prediction details for recommended maintenance steps.";
                        return `
                          <tr>
                            <td>
                              <a class="machine-link" href="#machine/${encodeURIComponent(m.machine_id)}">${escapeHtml(m.name || m.machine_id)}</a>
                              <span class="machine-id-sub">${escapeHtml(m.machine_id)} · ${escapeHtml((m.dataset || "").toUpperCase())}</span>
                            </td>
                            <td><span class="badge ${riskClass(m.latest_health_status)}">${escapeHtml(tierLabel(m.latest_health_status))}</span></td>
                            <td>${m.latest_is_anomaly ? `<span class="badge badge-warning">ANOMALOUS</span>` : `<span class="badge badge-muted">Normal</span>`}</td>
                            <td>${escapeHtml(action)}</td>
                            <td><a class="btn btn-secondary btn-sm" href="#machine/${encodeURIComponent(m.machine_id)}">Inspect</a></td>
                          </tr>
                        `;
                      })
                      .join("")}
                  </tbody>
                </table>
              </div>`
        }
      </section>
    `;
  } catch (err) {
    if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
    bodyEl.innerHTML = `<div class="card error-state"><p>${escapeHtml(err?.message || "Failed to load maintenance guidance.")}</p></div>`;
  }

  return () => {
    destroyed = true;
  };
}
