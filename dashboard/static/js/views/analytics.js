/** Dedicated ML Analytics & Model Evaluation View (/dashboard#analytics). */
import { apiRequest } from "../api.js";
import { currentOrgToken, nextRequestSignal } from "../store.js";
import { escapeHtml } from "../utils.js";

function fmtMetric(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function renderConfusionMatrix(metrics) {
  if (!metrics || (metrics.tn == null && !Array.isArray(metrics.confusion_matrix))) {
    return `<p class="text-muted">Confusion matrix unavailable.</p>`;
  }
  const tn = metrics.tn ?? metrics.confusion_matrix?.[0]?.[0] ?? 0;
  const fp = metrics.fp ?? metrics.confusion_matrix?.[0]?.[1] ?? 0;
  const fn = metrics.fn ?? metrics.confusion_matrix?.[1]?.[0] ?? 0;
  const tp = metrics.tp ?? metrics.confusion_matrix?.[1]?.[1] ?? 0;
  return `
    <div class="ana-cm-grid" role="group" aria-label="Confusion matrix">
      <div class="ana-cm-cell"><div class="cm-lbl">True Negative (TN)</div><div class="cm-val mono">${escapeHtml(String(tn))}</div></div>
      <div class="ana-cm-cell"><div class="cm-lbl">False Positive (FP)</div><div class="cm-val mono">${escapeHtml(String(fp))}</div></div>
      <div class="ana-cm-cell"><div class="cm-lbl">False Negative (FN)</div><div class="cm-val mono">${escapeHtml(String(fn))}</div></div>
      <div class="ana-cm-cell"><div class="cm-lbl">True Positive (TP)</div><div class="cm-val mono">${escapeHtml(String(tp))}</div></div>
    </div>
  `;
}

function renderLeaderboardTable(rows, title) {
  if (!Array.isArray(rows) || rows.length === 0) {
    return `<p class="text-muted">No validation leaderboard entries available for ${escapeHtml(title)}.</p>`;
  }
  return `
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Candidate Model</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1</th>
            <th>ROC-AUC</th>
            <th>Visual F1</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((r) => {
              const name = r.model || r.classifier || r.name || "Model";
              const f1 = Number(r.f1 ?? r.val_f1 ?? 0);
              const pct = Math.min(Math.max(f1 * 100, 0), 100);
              return `
                <tr>
                  <td>${escapeHtml(String(name))}</td>
                  <td class="mono">${escapeHtml(fmtMetric(r.precision ?? r.val_precision))}</td>
                  <td class="mono">${escapeHtml(fmtMetric(r.recall ?? r.val_recall))}</td>
                  <td class="mono">${escapeHtml(fmtMetric(r.f1 ?? r.val_f1))}</td>
                  <td class="mono">${escapeHtml(fmtMetric(r.roc_auc ?? r.val_roc_auc))}</td>
                  <td style="min-width:110px;">
                    <div class="ana-bar-track" aria-hidden="true"><div class="ana-bar-fill" style="width:${pct.toFixed(1)}%;"></div></div>
                  </td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

export async function mountAnalyticsView(root) {
  let destroyed = false;
  root.innerHTML = `
    <div class="ana-header">
      <div>
        <h2>ML Analytics &amp; Model Evaluation</h2>
        <p>Verified Stage 05B model provenance, validation leaderboards, held-out test metrics, and known limitations.</p>
      </div>
    </div>
    <div id="ana-body">
      <div class="loading-state">Loading model evaluation metadata…</div>
    </div>
  `;

  const bodyEl = root.querySelector("#ana-body");
  const orgToken = currentOrgToken();
  const signal = nextRequestSignal();

  try {
    const info = await apiRequest("/models/info", { signal });
    if (destroyed || orgToken !== currentOrgToken()) return;

    const cm = info.cmapss || {};
    const ai = info.ai4i || {};
    const cmTest = cm.independent_test_metrics || {};
    const aiTest = ai.independent_test_metrics || {};
    const cmClfTest = cmTest.classification_terminal || {};
    const aiClfTest = aiTest.classifier_test || {};
    const cmRulCapped = cmTest.rul_terminal_capped_130 || {};

    bodyEl.innerHTML = `
      <div class="ana-families-grid">
        <section class="card" aria-label="NASA C-MAPSS FD001 evaluation">
          <div class="card-header" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
            <h3>${escapeHtml(cm.dataset_family || "NASA C-MAPSS FD001")}</h3>
            <span class="badge ${cm.ready ? "badge-info" : "badge-danger"}">${cm.ready ? "READY" : "UNAVAILABLE"}</span>
          </div>
          <div class="ana-meta-grid">
            <div class="meta-item"><div class="m-k">Selected Classifier</div><div class="m-v">${escapeHtml(cm.failure_classifier || "—")}</div></div>
            <div class="meta-item"><div class="m-k">Model Version</div><div class="m-v mono">${escapeHtml(cm.model_version || "Unavailable")}</div></div>
            <div class="meta-item"><div class="m-k">Threshold</div><div class="m-v mono">${cm.classification_threshold != null ? escapeHtml((Number(cm.classification_threshold) * 100).toFixed(0) + "%") : "Unavailable"}</div></div>
            <div class="meta-item"><div class="m-k">Feature Vector</div><div class="m-v mono">${escapeHtml(String(cm.feature_count ?? 108))} engineered</div></div>
          </div>
          <h4 style="margin:10px 0 6px;font-size:0.9rem;">Held-Out Official Test Set (Terminal Evaluation, n=${escapeHtml(String(cmTest.test_units ?? 100))} engines)</h4>
          <div class="ana-meta-grid">
            <div class="meta-item"><div class="m-k">Precision</div><div class="m-v mono">${escapeHtml(fmtMetric(cmClfTest.precision))}</div></div>
            <div class="meta-item"><div class="m-k">Recall</div><div class="m-v mono">${escapeHtml(fmtMetric(cmClfTest.recall))}</div></div>
            <div class="meta-item"><div class="m-k">F1 Score</div><div class="m-v mono">${escapeHtml(fmtMetric(cmClfTest.f1))}</div></div>
            <div class="meta-item"><div class="m-k">ROC-AUC</div><div class="m-v mono">${escapeHtml(fmtMetric(cmClfTest.roc_auc))}</div></div>
          </div>
          ${renderConfusionMatrix(cmClfTest)}
          <h4 style="margin:14px 0 6px;font-size:0.9rem;">Held-Out RUL Regression (${escapeHtml(cm.rul_regressor || "XGBRegressor")}, Capped 130 Cycles)</h4>
          <div class="ana-meta-grid">
            <div class="meta-item"><div class="m-k">MAE (cycles)</div><div class="m-v mono">${escapeHtml(fmtMetric(cmRulCapped.mae, 3))}</div></div>
            <div class="meta-item"><div class="m-k">RMSE (cycles)</div><div class="m-v mono">${escapeHtml(fmtMetric(cmRulCapped.rmse, 3))}</div></div>
            <div class="meta-item"><div class="m-k">R²</div><div class="m-v mono">${escapeHtml(fmtMetric(cmRulCapped.r2, 4))}</div></div>
          </div>
        </section>

        <section class="card" aria-label="AI4I 2020 evaluation">
          <div class="card-header" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
            <h3>${escapeHtml(ai.dataset_family || "AI4I 2020")}</h3>
            <span class="badge ${ai.ready ? "badge-info" : "badge-danger"}">${ai.ready ? "READY" : "UNAVAILABLE"}</span>
          </div>
          <div class="ana-meta-grid">
            <div class="meta-item"><div class="m-k">Selected Classifier</div><div class="m-v">${escapeHtml(ai.failure_classifier || "—")}</div></div>
            <div class="meta-item"><div class="m-k">Model Version</div><div class="m-v mono">${escapeHtml(ai.model_version || "Unavailable")}</div></div>
            <div class="meta-item"><div class="m-k">Threshold</div><div class="m-v mono">${ai.classification_threshold != null ? escapeHtml((Number(ai.classification_threshold) * 100).toFixed(0) + "%") : "Unavailable"}</div></div>
            <div class="meta-item"><div class="m-k">Input Sensors</div><div class="m-v mono">5 numeric + L/M/H</div></div>
          </div>
          <h4 style="margin:10px 0 6px;font-size:0.9rem;">Held-Out Reserved 15% Test Partition (n=${escapeHtml(String(aiTest.test_rows ?? 1500))} rows, ${escapeHtml(String(aiTest.test_positives ?? 51))} positives)</h4>
          <div class="ana-meta-grid">
            <div class="meta-item"><div class="m-k">Precision</div><div class="m-v mono">${escapeHtml(fmtMetric(aiClfTest.precision))}</div></div>
            <div class="meta-item"><div class="m-k">Recall</div><div class="m-v mono">${escapeHtml(fmtMetric(aiClfTest.recall))}</div></div>
            <div class="meta-item"><div class="m-k">F1 Score</div><div class="m-v mono">${escapeHtml(fmtMetric(aiClfTest.f1))}</div></div>
            <div class="meta-item"><div class="m-k">ROC-AUC</div><div class="m-v mono">${escapeHtml(fmtMetric(aiClfTest.roc_auc))}</div></div>
          </div>
          ${renderConfusionMatrix(aiClfTest)}
          <div class="action-banner mod" style="margin-top:14px;">
            <strong>RUL Limitation:</strong> AI4I 2020 has no time-series RUL regression target; displayed RUL values are unvalidated linear tool-wear heuristics, not a trained regression model.
          </div>
        </section>
      </div>

      <section class="card" aria-label="Validation leaderboards" style="margin-bottom:18px;">
        <div class="card-header"><h3>Validation Classifier Comparison (Outer Validation Partition)</h3></div>
        <h4 style="margin:0 0 8px;font-size:0.9rem;">NASA C-MAPSS FD001 Validation Leaderboard</h4>
        ${renderLeaderboardTable(cm.classifier_leaderboard, "C-MAPSS")}
        <h4 style="margin:16px 0 8px;font-size:0.9rem;">AI4I 2020 Validation Leaderboard</h4>
        ${renderLeaderboardTable(ai.classifier_leaderboard, "AI4I 2020")}
      </section>

      <section class="card" aria-label="Evaluation methodology and limitations">
        <div class="card-header"><h3>Evaluation Methodology &amp; Known Limitations</h3></div>
        <ul style="margin:0;padding-left:18px;line-height:1.6;color:var(--text-secondary);font-size:0.88rem;">
          <li><strong>Uncalibrated Risk Scores:</strong> Classifier probabilities are raw model scores and should not be interpreted as calibrated real-world failure probabilities.</li>
          <li><strong>Earlier AI4I Dataset Exposure:</strong> Earlier project experiments used the broader AI4I 2020 dataset prior to Stage 05A/05B strict stratified train/validation/test partitioning.</li>
          <li><strong>Proxy Anomaly Labels:</strong> Isolation Forest anomaly detectors are evaluated against failure proxy labels (C-MAPSS test proxy F1: ${escapeHtml(fmtMetric(cmTest.anomaly_trajectory_proxy?.f1))}, AI4I test proxy F1: ${escapeHtml(fmtMetric(aiTest.anomaly_detector_test_proxy?.f1))}); anomaly flags indicate unusual telemetry, not confirmed equipment faults.</li>
          <li><strong>Split Integrity:</strong> C-MAPSS uses engine-group-aware splitting (<code>unit_number</code>) with causal rolling features; AI4I uses stratified splitting with leakage-prone subtype labels excluded.</li>
        </ul>
      </section>
    `;
  } catch (err) {
    if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
    bodyEl.innerHTML = `
      <div class="card error-state">
        <p>${escapeHtml(err?.message || "Failed to load ML analytics.")}</p>
        <button type="button" class="btn btn-secondary btn-sm" id="ana-retry-btn">Retry</button>
      </div>
    `;
    bodyEl.querySelector("#ana-retry-btn")?.addEventListener("click", () => mountAnalyticsView(root));
  }

  return () => {
    destroyed = true;
  };
}
