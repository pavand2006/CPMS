/** Native SVG & CSS visualizations for Fleet Overview (zero external chart libs). */
import { escapeHtml } from "../utils.js";

export function computeRiskDistribution(summary) {
  const low = Number(summary?.active_low_risk ?? 0);
  const mod = Number(summary?.active_moderate_risk ?? 0);
  const high = Number(summary?.active_high_risk ?? 0);
  const uneval = Number(summary?.active_not_evaluated ?? 0);
  const total = low + mod + high + uneval;

  const categories = [
    { key: "high", label: "High Risk", count: high, color: "var(--risk-high)", pill: "hi" },
    { key: "mod", label: "Moderate Risk", count: mod, color: "var(--risk-mod)", pill: "mod" },
    { key: "low", label: "Low Risk", count: low, color: "var(--risk-low)", pill: "ok" },
    { key: "uneval", label: "Not Evaluated", count: uneval, color: "var(--state-uneval)", pill: "dim" },
  ];

  if (total === 0) {
    return { total: 0, categories: categories.map(c => ({ ...c, pct: 0 })) };
  }

  // Largest-remainder rounding so category percentages reconcile to 100%
  const raw = categories.map(c => {
    const exact = (c.count / total) * 100;
    const floorVal = Math.floor(exact);
    return { ...c, pct: floorVal, rem: exact - floorVal };
  });
  let remainder = 100 - raw.reduce((acc, item) => acc + item.pct, 0);
  const sortedByRem = [...raw].sort((a, b) => b.rem - a.rem);
  for (let i = 0; i < sortedByRem.length && remainder > 0; i++) {
    sortedByRem[i].pct += 1;
    remainder -= 1;
  }
  const pctMap = new Map(sortedByRem.map(item => [item.key, item.pct]));
  return {
    total,
    categories: raw.map(({ rem: _r, ...rest }) => ({ ...rest, pct: pctMap.get(rest.key) ?? 0 })),
  };
}

export function renderRiskDonutSvg(distribution) {
  const { total, categories } = distribution;
  const r = 64;
  const cx = 90;
  const cy = 90;
  const circ = 2 * Math.PI * r;

  if (total === 0) {
    return `
      <div class="donut-wrap">
        <svg class="donut-svg" viewBox="0 0 180 180" role="img" aria-label="Fleet risk distribution: 0 active machines">
          <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--border-subtle)" stroke-width="18" stroke-dasharray="6 6"></circle>
          <text x="${cx}" y="${cy - 4}" text-anchor="middle" class="donut-total">0</text>
          <text x="${cx}" y="${cy + 16}" text-anchor="middle" class="donut-sub">Active Units</text>
        </svg>
        <div class="donut-legend">
          <p class="donut-empty-note">No active machines registered in this organization yet.</p>
        </div>
      </div>
    `;
  }

  let offset = 0;
  const segments = categories
    .filter(c => c.count > 0)
    .map(c => {
      const len = (c.count / total) * circ;
      const seg = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${c.color}" stroke-width="18" stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 ${cx} ${cy})"></circle>`;
      offset += len;
      return seg;
    })
    .join("");

  const ariaSummary = categories.map(c => `${c.label}: ${c.count} (${c.pct}%)`).join(", ");
  const legendItems = categories.map(c => `
    <div class="legend-row">
      <span class="legend-left">
        <span class="dot ${c.pill}" aria-hidden="true"></span>
        <span>${escapeHtml(c.label)}</span>
      </span>
      <span class="legend-right mono">${c.count} <span class="legend-pct">(${c.pct}%)</span></span>
    </div>
  `).join("");

  return `
    <div class="donut-wrap">
      <svg class="donut-svg" viewBox="0 0 180 180" role="img" aria-label="Active fleet risk distribution: ${escapeHtml(ariaSummary)}">
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--bg-elevated)" stroke-width="18"></circle>
        ${segments}
        <text x="${cx}" y="${cy - 4}" text-anchor="middle" class="donut-total">${total}</text>
        <text x="${cx}" y="${cy + 16}" text-anchor="middle" class="donut-sub">Active Units</text>
      </svg>
      <div class="donut-legend">${legendItems}</div>
    </div>
  `;
}

export function renderEvaluationCoverage(summary) {
  const active = Number(summary?.active_machines ?? 0);
  const uneval = Number(summary?.active_not_evaluated ?? 0);
  const evaluated = Math.max(0, active - uneval);

  if (active === 0) {
    return `
      <div class="coverage-empty">
        No active machines registered yet. Evaluation coverage will appear once machines are registered.
      </div>
    `;
  }

  const pct = Math.round((evaluated / active) * 100);
  return `
    <div class="coverage-wrap">
      <div class="coverage-top">
        <span class="coverage-headline">${evaluated} of ${active} active machines evaluated (${pct}%)</span>
        <span class="coverage-uneval">${uneval} not evaluated</span>
      </div>
      <div class="coverage-track" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100" aria-label="Active fleet evaluation coverage">
        <div class="coverage-fill" style="width:${pct}%"></div>
      </div>
      <p class="coverage-note">Measures stored prediction coverage only — not equipment uptime, health, or model accuracy.</p>
    </div>
  `;
}
