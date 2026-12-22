/** Shared formatting, escaping, and ML provenance helpers. */

export function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function hasPredictions(m) {
  if (!m) return false;
  const count = Number(m.prediction_count ?? 0);
  const status = m.health_status ?? m.latest_health_status;
  const prob = m.failure_probability ?? m.latest_failure_probability;
  return (count > 0 || prob != null) && status != null;
}

export function riskClass(status) {
  if (!status || status === "NOT EVALUATED") return "dim";
  if (status === "HIGH RISK") return "hi";
  if (status === "MODERATE RISK") return "mod";
  return "ok";
}

export function formatRiskPct(probVal) {
  if (probVal == null) return "—";
  const num = Number(probVal);
  const pct = num * 100;
  if (num > 0 && pct < 0.01) return "<0.01%";
  if (pct < 1 && pct > 0) return `${pct.toFixed(2)}%`;
  return `${pct.toFixed(1)}%`;
}

export function isHeuristicRul(item) {
  return Boolean(item && (item.rul_method === "tool_wear_linear_heuristic" || item.dataset === "ai4i"));
}
