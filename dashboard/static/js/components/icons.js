/** Local crisp 16x16 stroke SVG icons (no external icon CDN). */

const SVG_PATHS = {
  overview: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  machines: '<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 12h4m4 0h4M8 6V4m8 2V4"/>',
  predictions: '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
  history: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  analytics: '<path d="M4 19V5m0 14h16M8 15v-4m4 4V8m4 7v-6"/>',
  monitoring: '<path d="M2 12h3l2.5-6L11 18l3-9 2.5 3H22"/>',
  alerts: '<path d="M12 3L2 20h20L12 3zm0 7v4m0 3h.01"/>',
  maintenance: '<path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L4 17l3 3 5.3-5.3a4 4 0 0 0 5.4-5.4l-2.2 2.2-2.2-2.2 2.4-2.0z"/>',
  organization: '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87m-4-12a4 4 0 0 1 0 7.75"/>',
  account: '<circle cx="12" cy="8" r="4"/><path d="M4 20a8 8 0 0 1 16 0"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-2.64-6.36"/><path d="M21 3v6h-6"/>',
};

export function renderIconSvg(name, size = 16) {
  const inner = SVG_PATHS[name] || SVG_PATHS.overview;
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${inner}</svg>`;
}
