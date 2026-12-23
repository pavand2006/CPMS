/** CPMS Frontend Bootstrapper (Stage 07B Application Shell). */
import { ApiError, apiRequest, setCsrfProvider } from "./api.js";
import { closeActiveDialog } from "./components/dialog.js";
import { initShell } from "./components/shell.js";
import { announceToast } from "./components/toast.js";
import { createRouter, ROUTES } from "./router.js";
import { beginOrgSwitch, currentOrgToken, getState, nextRequestSignal, setState } from "./store.js";
import { escapeHtml } from "./utils.js";
import { mountAccountView } from "./views/account.js";
import { mountAnalyticsView } from "./views/analytics.js";
import { mountHistoryView } from "./views/history.js";
import { mountMachineDetailView } from "./views/machine_detail.js";
import { mountMachinesView } from "./views/machines.js";
import { mountMonitoringView } from "./views/monitoring.js";
import { mountAlertsView, mountMaintenanceView } from "./views/operations.js";
import { mountOrganizationView } from "./views/organization.js";
import { mountOverviewView } from "./views/overview.js";
import { mountPredictionsView } from "./views/predictions.js";

setCsrfProvider(() => getState().csrfToken);

function renderAppError(title, message, { showRetry = true } = {}) {
  const root = document.getElementById("appContent");
  if (!root) return;
  root.innerHTML = "";
  const panel = document.createElement("div");
  panel.className = "error-state";
  const h2 = document.createElement("h2");
  h2.textContent = title;
  const p = document.createElement("p");
  p.textContent = message;
  panel.append(h2, p);
  if (showRetry) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-primary";
    btn.style.marginTop = "14px";
    btn.textContent = "Retry Connection";
    btn.addEventListener("click", () => bootstrapSessionAndData());
    panel.appendChild(btn);
  }
  root.appendChild(panel);
}

async function handleSwitchOrg(orgId) {
  closeActiveDialog();
  const { orgToken, signal } = beginOrgSwitch();
  try {
    const me = await apiRequest("/auth/switch-org", {
      method: "POST",
      body: { organization_id: orgId },
      signal,
    });
    if (orgToken !== currentOrgToken()) return;
    setState({
      user: { id: me.user_id, full_name: me.full_name, email: me.email },
      activeOrganization: me.active_organization,
      currentRole: me.current_role,
      memberships: me.memberships || [],
      csrfToken: me.csrf_token,
    });
    announceToast(`Switched organization to ${me.active_organization.name}`, "success");
    await loadOrgOperationalData(orgToken, signal);
    if (orgToken === currentOrgToken()) {
      mountCurrentRoute();
    }
  } catch (err) {
    if (err.isAborted || orgToken !== currentOrgToken()) return;
    announceToast(err.message || "Failed to switch organization", "error");
  }
}

async function handleLogout() {
  try {
    await apiRequest("/auth/logout", { method: "POST", redirectOn401: false });
  } catch {
    // Redirect regardless so client leaves authenticated shell
  } finally {
    window.location.assign("/login");
  }
}

async function loadOrgOperationalData(orgToken, signal) {
  const [fleetData, summaryData] = await Promise.all([
    apiRequest("/machines?status=active&page=1&page_size=50", { signal }),
    apiRequest("/fleet/summary", { signal }).catch(() => null),
  ]);
  if (orgToken !== currentOrgToken()) return;
  const machines = Array.isArray(fleetData) ? fleetData : (Array.isArray(fleetData?.machines) ? fleetData.machines : []);
  setState({
    fleet: machines,
    fleetSummary: summaryData,
    activeMachineId: machines.length > 0 ? machines[0].machine_id : null,
    error: null,
  });
}

async function bootstrapSessionAndData() {
  const orgToken = currentOrgToken();
  const signal = nextRequestSignal();
  const root = document.getElementById("appContent");
  if (root) {
    root.innerHTML = `<div class="section"><div class="skeleton" style="height:28px; margin-bottom:12px;"></div><div class="skeleton" style="height:90px;"></div></div>`;
  }

  try {
    const [me, health] = await Promise.all([
      apiRequest("/auth/me", { signal }),
      apiRequest("/health", { signal, redirectOn401: false }),
    ]);
    if (orgToken !== currentOrgToken()) return;
    setState({
      user: { id: me.user_id, full_name: me.full_name, email: me.email },
      activeOrganization: me.active_organization,
      currentRole: me.current_role,
      memberships: me.memberships || [],
      csrfToken: me.csrf_token,
      apiConnected: Boolean(health && health.status === "ok"),
    });
    await loadOrgOperationalData(orgToken, signal);
    if (orgToken !== currentOrgToken()) return;
    mountCurrentRoute();
  } catch (err) {
    if (err.isAborted || orgToken !== currentOrgToken()) return;
    setState({ apiConnected: false });
    if (err instanceof ApiError && err.status === 403) {
      renderAppError("Access Denied (HTTP 403)", err.message, { showRetry: false });
    } else if (err instanceof ApiError && err.status >= 500) {
      renderAppError(`Server Error (HTTP ${err.status})`, err.message, { showRetry: true });
    } else {
      renderAppError("Failed to connect to Predictive Maintenance API", err.message, { showRetry: true });
    }
  }
}

let activeRouteState = { name: "overview", param: null, valid: true, meta: ROUTES.overview };

function mountCurrentRoute() {
  const st = getState();
  if (!st.user) return;
  const root = document.getElementById("appContent");
  if (!root) return;

  if (!activeRouteState.valid) {
    root.innerHTML = `
      <div class="empty-state">
        <h2>Unknown Route</h2>
        <p>The view <code>${escapeHtml(activeRouteState.param || "")}</code> does not exist. Return to <a href="#overview">Fleet Overview</a>.</p>
      </div>
    `;
    return null;
  }

  if (activeRouteState.meta?.adminOnly && st.currentRole !== "ADMIN") {
    root.innerHTML = `
      <div class="error-state">
        <h2>Administrator Access Required (HTTP 403)</h2>
        <p>Your current role (${escapeHtml(st.currentRole || "VIEWER")}) does not permit organization administration.</p>
      </div>
    `;
    return null;
  }

  if (activeRouteState.name === "overview") {
    return mountOverviewView(root);
  }
  if (activeRouteState.name === "machines") {
    return mountMachinesView(root);
  }
  if (activeRouteState.name === "machine") {
    return mountMachineDetailView(root, activeRouteState.param);
  }
  if (activeRouteState.name === "predictions") {
    return mountPredictionsView(root);
  }
  if (activeRouteState.name === "history") {
    return mountHistoryView(root);
  }
  if (activeRouteState.name === "analytics") {
    return mountAnalyticsView(root);
  }
  if (activeRouteState.name === "monitoring") {
    return mountMonitoringView(root);
  }
  if (activeRouteState.name === "alerts") {
    return mountAlertsView(root);
  }
  if (activeRouteState.name === "maintenance") {
    return mountMaintenanceView(root);
  }
  if (activeRouteState.name === "organization") {
    return mountOrganizationView(root);
  }
  if (activeRouteState.name === "account") {
    return mountAccountView(root, { onSwitchOrg: handleSwitchOrg, onLogout: handleLogout });
  }

  return mountOverviewView(root);
}

initShell({ onSwitchOrg: handleSwitchOrg, onLogout: handleLogout });

const router = createRouter((route) => {
  closeActiveDialog();
  activeRouteState = route;
  const meta = ROUTES[route.name] || { title: "View Not Found", navId: null };
  setState({ route: { name: route.name, param: route.param, title: meta.title, navId: meta.navId } });
  return mountCurrentRoute();
});

router.start();
bootstrapSessionAndData();
