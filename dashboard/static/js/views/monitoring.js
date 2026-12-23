/** Lightweight Client-Side Simulated AI4I Sensor Monitoring (/dashboard#monitoring). */
import { apiRequest } from "../api.js";
import { announceToast } from "../components/toast.js";
import { canWrite, currentOrgToken, getState, nextRequestSignal } from "../store.js";
import { escapeHtml, formatRiskPct, riskClass } from "../utils.js";

function renderTrendSvg(samples) {
  if (!Array.isArray(samples) || samples.length < 2) {
    return `<p class="text-muted" style="margin:8px 0 0;font-size:0.82rem;">Start simulation to view recent torque &amp; tool-wear trends.</p>`;
  }
  const w = 420;
  const h = 90;
  const pad = 8;
  const torques = samples.map((s) => s.torque_nm);
  const minT = Math.min(...torques, 20);
  const maxT = Math.max(...torques, 80);
  const spanT = Math.max(maxT - minT, 1);
  const pts = samples
    .map((s, idx) => {
      const x = pad + (idx / Math.max(samples.length - 1, 1)) * (w - pad * 2);
      const y = h - pad - ((s.torque_nm - minT) / spanT) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="90" role="img" aria-label="Simulated torque trend">
      <polyline fill="none" stroke="var(--brand-primary)" stroke-width="2.2" points="${pts}" />
    </svg>
  `;
}

export async function mountMonitoringView(root) {
  const writable = canWrite();
  let destroyed = false;
  let timerId = null;
  let machines = [];
  let selectedId = null;
  let currentReading = {
    air_temp_k: 300.2,
    process_temp_k: 310.1,
    rotational_speed_rpm: 1500,
    torque_nm: 42.0,
    tool_wear_min: 95,
    type: "M",
  };
  let historyTicks = [];
  let lastInference = null;
  let isPredicting = false;

  function stopSimulation() {
    if (timerId !== null) {
      window.clearInterval(timerId);
      timerId = null;
    }
  }

  root.innerHTML = `
    <div class="pred-header">
      <div>
        <h2>Simulated Sensor Monitoring</h2>
        <p>Client-side simulated AI4I telemetry demonstration (no external IoT hardware; does not auto-write to database).</p>
      </div>
      <span class="badge badge-warning">SIMULATED TELEMETRY</span>
    </div>
    <div id="mon-body">
      <div class="loading-state">Loading active AI4I equipment…</div>
    </div>
  `;

  const bodyEl = root.querySelector("#mon-body");

  function stepSimulation() {
    const drift = (Math.random() - 0.45) * 0.4;
    currentReading = {
      ...currentReading,
      air_temp_k: Number((300.0 + (Math.random() - 0.5) * 1.4).toFixed(1)),
      process_temp_k: Number((310.0 + (Math.random() - 0.5) * 1.8).toFixed(1)),
      rotational_speed_rpm: Math.round(1480 + (Math.random() - 0.5) * 140),
      torque_nm: Number(Math.max(15, Math.min(85, currentReading.torque_nm + drift * 4)).toFixed(1)),
      tool_wear_min: Number(Math.min(250, currentReading.tool_wear_min + 1).toFixed(0)),
    };
    historyTicks = [...historyTicks.slice(-7), { ...currentReading, ts: new Date().toLocaleTimeString() }];
    renderBody();
  }

  function renderBody() {
    if (destroyed) return;
    if (machines.length === 0) {
      bodyEl.innerHTML = `
        <section class="card empty-state">
          <h3>No Active AI4I Equipment Available</h3>
          <p class="text-muted">Register an active AI4I machine in Machine Inventory to run simulated sensor monitoring.</p>
          <a href="#machines" class="btn btn-primary btn-sm">Go to Machine Inventory</a>
        </section>
      `;
      return;
    }

    const selected = machines.find((m) => m.machine_id === selectedId) || machines[0];
    selectedId = selected.machine_id;
    const regType = (selected.machine_type || "").toUpperCase();
    if (["L", "M", "H"].includes(regType)) {
      currentReading.type = regType;
    }
    const running = timerId !== null;

    bodyEl.innerHTML = `
      <section class="card" style="margin-bottom:18px;" aria-label="Simulation controls">
        <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;">
          <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end;">
            <div class="form-group" style="margin:0;min-width:220px;">
              <label for="mon-machine-sel">Active AI4I Machine</label>
              <select id="mon-machine-sel">
                ${machines
                  .map(
                    (m) =>
                      `<option value="${escapeHtml(m.machine_id)}" ${m.machine_id === selectedId ? "selected" : ""}>${escapeHtml(m.machine_id)}${m.name ? ` — ${escapeHtml(m.name)}` : ""}</option>`
                  )
                  .join("")}
              </select>
            </div>
            <div class="form-group" style="margin:0;">
              <label for="mon-type-sel">Type (L/M/H)</label>
              <select id="mon-type-sel">
                <option value="L" ${currentReading.type === "L" ? "selected" : ""}>L</option>
                <option value="M" ${currentReading.type === "M" ? "selected" : ""}>M</option>
                <option value="H" ${currentReading.type === "H" ? "selected" : ""}>H</option>
              </select>
            </div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button type="button" class="btn btn-secondary btn-sm" id="mon-toggle-btn">${running ? "Stop Simulation" : "Start Simulation"}</button>
            ${
              writable
                ? `<button type="button" class="btn btn-primary btn-sm" id="mon-predict-btn" ${isPredicting ? "disabled" : ""}>${isPredicting ? "Running…" : "Run Prediction"}</button>`
                : `<span class="badge badge-muted">Read-Only (${escapeHtml(getState().currentRole || "VIEWER")})</span>`
            }
          </div>
        </div>
      </section>

      <div class="kpi-grid" style="margin-bottom:18px;" aria-label="Simulated sensor readings">
        <div class="kpi-card"><div class="kpi-label">Air Temp</div><div class="kpi-value mono">${escapeHtml(String(currentReading.air_temp_k))} K</div></div>
        <div class="kpi-card"><div class="kpi-label">Process Temp</div><div class="kpi-value mono">${escapeHtml(String(currentReading.process_temp_k))} K</div></div>
        <div class="kpi-card"><div class="kpi-label">Speed</div><div class="kpi-value mono">${escapeHtml(String(currentReading.rotational_speed_rpm))} rpm</div></div>
        <div class="kpi-card"><div class="kpi-label">Torque</div><div class="kpi-value mono">${escapeHtml(String(currentReading.torque_nm))} Nm</div></div>
        <div class="kpi-card"><div class="kpi-label">Tool Wear</div><div class="kpi-value mono">${escapeHtml(String(currentReading.tool_wear_min))} min</div></div>
      </div>

      <div class="pred-workspace-grid">
        <section class="card" aria-label="Recent simulated trend">
          <div class="card-header"><h3>Recent Simulated Torque Trend</h3></div>
          ${renderTrendSvg(historyTicks)}
          ${
            historyTicks.length > 0
              ? `<div class="table-wrap" style="margin-top:10px;">
                  <table class="data-table">
                    <thead><tr><th>Time</th><th>Speed</th><th>Torque</th><th>Tool Wear</th></tr></thead>
                    <tbody>
                      ${[...historyTicks]
                        .reverse()
                        .map(
                          (t) =>
                            `<tr><td>${escapeHtml(t.ts)}</td><td class="mono">${escapeHtml(String(t.rotational_speed_rpm))} rpm</td><td class="mono">${escapeHtml(String(t.torque_nm))} Nm</td><td class="mono">${escapeHtml(String(t.tool_wear_min))} min</td></tr>`
                        )
                        .join("")}
                    </tbody>
                  </table>
                </div>`
              : ""
          }
        </section>

        <section class="card" aria-label="Explicit prediction result">
          <div class="card-header"><h3>Explicit Inference Result</h3></div>
          ${
            !lastInference
              ? `<p class="text-muted">Click <strong>Run Prediction</strong> to evaluate the current simulated reading against the validated AI4I model.</p>`
              : `<div class="meta-grid">
                  <div class="meta-item">
                    <div class="m-k">Risk Tier &amp; Score</div>
                    <div class="m-v"><span class="badge ${riskClass(lastInference.health_status)}">${escapeHtml(lastInference.health_status === "HEALTHY" ? "Low Risk" : lastInference.health_status)}</span> <span class="mono">${escapeHtml(formatRiskPct(lastInference.failure_probability))}</span></div>
                  </div>
                  <div class="meta-item">
                    <div class="m-k">Anomaly Status</div>
                    <div class="m-v">${lastInference.is_anomaly ? `<span class="badge badge-warning">ANOMALOUS</span>` : `<span class="badge badge-muted">Normal</span>`} <span class="mono">${escapeHtml(Number(lastInference.anomaly_score).toFixed(4))}</span></div>
                  </div>
                </div>
                <div class="action-banner ${riskClass(lastInference.health_status)}" style="margin-top:12px;">
                  <strong>Guidance:</strong> ${escapeHtml(lastInference.recommended_action || "Continue routine checks.")}
                </div>`
          }
        </section>
      </div>
    `;

    bodyEl.querySelector("#mon-machine-sel")?.addEventListener("change", (e) => {
      selectedId = e.target.value;
      lastInference = null;
      renderBody();
    });
    bodyEl.querySelector("#mon-type-sel")?.addEventListener("change", (e) => {
      currentReading.type = e.target.value;
    });
    bodyEl.querySelector("#mon-toggle-btn")?.addEventListener("click", () => {
      if (timerId !== null) {
        stopSimulation();
        renderBody();
      } else {
        stepSimulation();
        timerId = window.setInterval(stepSimulation, 1500);
      }
    });
    bodyEl.querySelector("#mon-predict-btn")?.addEventListener("click", async () => {
      if (!writable || isPredicting) return;
      isPredicting = true;
      renderBody();
      const orgToken = currentOrgToken();
      const signal = nextRequestSignal();
      try {
        const res = await apiRequest("/predict/ai4i", {
          method: "POST",
          body: { machine_id: selectedId, ...currentReading },
          signal,
        });
        if (destroyed || orgToken !== currentOrgToken()) return;
        lastInference = res;
        announceToast(`Prediction recorded for ${selectedId}`, "success");
      } catch (err) {
        if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
        announceToast(err?.message || "Prediction failed", "error");
      } finally {
        isPredicting = false;
        if (!destroyed) renderBody();
      }
    });
  }

  const orgToken = currentOrgToken();
  const signal = nextRequestSignal();
  try {
    const res = await apiRequest("/machines?status=active&dataset=ai4i&page=1&page_size=200", { signal });
    if (destroyed || orgToken !== currentOrgToken()) return;
    machines = Array.isArray(res?.machines) ? res.machines : res?.items || [];
    renderBody();
  } catch (err) {
    if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
    bodyEl.innerHTML = `<div class="card error-state"><p>${escapeHtml(err?.message || "Failed to load AI4I machines.")}</p></div>`;
  }

  return () => {
    destroyed = true;
    stopSimulation();
  };
}
