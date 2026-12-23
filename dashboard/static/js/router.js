/** Native hash-based router for /dashboard#<view>. */

export const ROUTES = {
  overview: { title: "Fleet Overview", navId: "overview" },
  machines: { title: "Machines", navId: "machines" },
  machine: { title: "Machine Details", navId: "machines" },
  predictions: { title: "Predictions", navId: "predictions" },
  history: { title: "Prediction History", navId: "history" },
  analytics: { title: "ML Analytics", navId: "analytics" },
  monitoring: { title: "Simulated Monitoring", navId: "monitoring" },
  alerts: { title: "Fleet Alerts", navId: "alerts" },
  maintenance: { title: "Maintenance Guidance", navId: "maintenance" },
  organization: { title: "Organization Administration", navId: "organization", adminOnly: true },
  account: { title: "Account Settings", navId: "account" },
};

export function parseHash(hashStr = window.location.hash) {
  const raw = String(hashStr || "").replace(/^#\/?/, "").trim();
  if (!raw) {
    return { name: "overview", param: null, valid: true };
  }
  const parts = raw.split("/");
  const name = parts[0].toLowerCase();
  if (name === "machine" && parts.length >= 2 && parts[1]) {
    try {
      const decoded = decodeURIComponent(parts.slice(1).join("/"));
      return { name: "machine", param: decoded, valid: Boolean(decoded) };
    } catch {
      return { name: "overview", param: null, valid: false };
    }
  }
  if (Object.prototype.hasOwnProperty.call(ROUTES, name) && name !== "machine") {
    return { name, param: null, valid: true };
  }
  return { name: "unknown", param: raw, valid: false };
}

export function navigateTo(hash) {
  const normalized = hash.startsWith("#") ? hash : `#${hash}`;
  if (window.location.hash === normalized) {
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  } else {
    window.location.hash = normalized;
  }
}

export function createRouter(onRoute) {
  let cleanupFn = null;

  function handleRoute() {
    if (typeof cleanupFn === "function") {
      cleanupFn();
      cleanupFn = null;
    }
    const parsed = parseHash(window.location.hash);
    const meta = ROUTES[parsed.name] || { title: "View Not Found", navId: null };
    document.title = `${meta.title} — CPMS`;
    cleanupFn = onRoute({ ...parsed, meta }) || null;
  }

  window.addEventListener("hashchange", handleRoute);
  return {
    start: handleRoute,
    destroy: () => {
      window.removeEventListener("hashchange", handleRoute);
      if (typeof cleanupFn === "function") {
        cleanupFn();
        cleanupFn = null;
      }
    },
  };
}
