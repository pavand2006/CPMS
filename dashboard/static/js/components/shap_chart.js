/** Reusable accessible SHAP / fallback feature attribution chart. */
import { escapeHtml } from "../utils.js";

const FEATURE_LABELS = {
  air_temp_k: "Air Temperature (K)",
  process_temp_k: "Process Temperature (K)",
  rotational_speed_rpm: "Rotational Speed (rpm)",
  torque_nm: "Torque (Nm)",
  tool_wear_min: "Tool Wear (min)",
  temp_diff_k: "Temperature Differential (K)",
  power_w: "Mechanical Power (W)",
  wear_torque_interaction: "Wear x Torque Interaction",
  type_L: "Type L Variant",
  type_M: "Type M Variant",
  type_H: "Type H Variant",
  op_setting_1: "Operating Setting 1",
  op_setting_2: "Operating Setting 2",
  op_setting_3: "Operating Setting 3",
};

function humanizeFeature(raw) {
  const key = String(raw || "unknown");
  if (FEATURE_LABELS[key]) return FEATURE_LABELS[key];
  return key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function renderShapAttribution(container, { factors = [], explanationMethod = null } = {}) {
  if (!container) return;
  const list = Array.isArray(factors) ? factors : [];

  const inferredMethod =
    explanationMethod ||
    (list.length > 0 ? list[0]?.method : null) ||
    (list.length > 0 ? "shap_tree_explainer" : "unavailable");

  const isFallback = inferredMethod === "fallback_feature_importance";
  const isShap = inferredMethod === "shap_tree_explainer";

  if (list.length === 0 || inferredMethod === "unavailable") {
    container.innerHTML = `
      <div class="empty-state" style="padding:18px;">
        <p class="text-muted" style="margin:0;">Feature attributions are unavailable for this prediction.</p>
      </div>
    `;
    return;
  }

  const normalized = list
    .map((item) => {
      const feature = String(item?.feature ?? item?.name ?? "feature");
      const rawVal = Number(item?.shap_value ?? item?.importance ?? item?.value ?? 0);
      const value = Number.isFinite(rawVal) ? rawVal : 0;
      return {
        feature,
        label: humanizeFeature(feature),
        value,
        absValue: Math.abs(value),
      };
    })
    .sort((a, b) => b.absValue - a.absValue || a.feature.localeCompare(b.feature));

  const maxAbs = Math.max(...normalized.map((x) => x.absValue), 1e-9);
  const badgeHtml = isFallback
    ? `<span class="badge badge-warning">Fallback Feature Importance (SHAP unavailable)</span>`
    : isShap
    ? `<span class="badge badge-info">SHAP TreeExplainer (Signed Attribution)</span>`
    : `<span class="badge badge-muted">${escapeHtml(inferredMethod)}</span>`;

  const barsHtml = normalized
    .map((item) => {
      const pct = Math.min((item.absValue / maxAbs) * (isFallback ? 96 : 48), isFallback ? 96 : 48);
      if (isFallback) {
        return `
          <div class="shap-bar-row">
            <div class="shap-feat-label" title="${escapeHtml(item.feature)}">
              <span>${escapeHtml(item.label)}</span>
              <span class="shap-feat-sub mono">${escapeHtml(item.feature)}</span>
            </div>
            <div class="shap-signed-track" aria-hidden="true">
              <div class="shap-bar-fill unsigned" style="width:${pct.toFixed(1)}%;"></div>
            </div>
            <div class="shap-val-cell mono">${escapeHtml(item.absValue.toFixed(4))}</div>
          </div>
        `;
      }
      const cls = item.value > 0 ? "pos" : item.value < 0 ? "neg" : "";
      const sign = item.value > 0 ? "+" : "";
      return `
        <div class="shap-bar-row">
          <div class="shap-feat-label" title="${escapeHtml(item.feature)}">
            <span>${escapeHtml(item.label)}</span>
            <span class="shap-feat-sub mono">${escapeHtml(item.feature)}</span>
          </div>
          <div class="shap-signed-track" aria-hidden="true">
            <div class="shap-zero-line"></div>
            ${cls ? `<div class="shap-bar-fill ${cls}" style="width:${pct.toFixed(1)}%;"></div>` : ""}
          </div>
          <div class="shap-val-cell mono">${escapeHtml(sign + item.value.toFixed(4))}</div>
        </div>
      `;
    })
    .join("");

  const tableRowsHtml = normalized
    .map((item) => {
      const dir = isFallback
        ? "Unsigned Importance"
        : item.value > 0
        ? "Increases Risk"
        : item.value < 0
        ? "Decreases Risk"
        : "Neutral (0)";
      const formatted = isFallback
        ? item.absValue.toFixed(4)
        : `${item.value > 0 ? "+" : ""}${item.value.toFixed(4)}`;
      return `
        <tr>
          <td>${escapeHtml(item.label)} <span class="text-muted mono">(${escapeHtml(item.feature)})</span></td>
          <td class="mono">${escapeHtml(formatted)}</td>
          <td>${escapeHtml(dir)}</td>
        </tr>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="shap-chart-header">
      ${badgeHtml}
      <button type="button" class="btn btn-secondary btn-sm" id="shap-toggle-table-btn" aria-expanded="false">
        View Table Alternative
      </button>
    </div>
    <div id="shap-visual-view" class="shap-bars" role="region" aria-label="Feature attribution chart">
      ${barsHtml}
    </div>
    <div id="shap-table-view" class="table-wrap" style="display:none; margin-top:10px;">
      <table class="data-table">
        <thead>
          <tr>
            <th>Feature</th>
            <th>${isFallback ? "Relative Importance" : "Signed Attribution"}</th>
            <th>Direction</th>
          </tr>
        </thead>
        <tbody>${tableRowsHtml}</tbody>
      </table>
    </div>
    <p class="text-muted" style="margin:10px 0 0; font-size:0.8rem;">
      Non-causal attribution disclaimer: Values reflect model associations for this input vector, not causal root-cause proof or percentage-point probability changes.
    </p>
  `;

  const toggleBtn = container.querySelector("#shap-toggle-table-btn");
  const visualEl = container.querySelector("#shap-visual-view");
  const tableEl = container.querySelector("#shap-table-view");
  toggleBtn?.addEventListener("click", () => {
    const showTable = tableEl.style.display === "none";
    tableEl.style.display = showTable ? "block" : "none";
    visualEl.style.display = showTable ? "none" : "flex";
    toggleBtn.setAttribute("aria-expanded", showTable ? "true" : "false");
    toggleBtn.textContent = showTable ? "View Chart" : "View Table Alternative";
  });
}
