/** Persistent CPMS Application Shell: Sidebar, Topbar, Org Switcher & Drawer. */
import { escapeHtml } from "../utils.js";
import { getState, isAdmin, subscribe } from "../store.js";
import { renderIconSvg } from "./icons.js";

const WORKSPACE_NAV = [
  { id: "overview", label: "Overview", hash: "#overview" },
  { id: "machines", label: "Machines", hash: "#machines" },
  { id: "predictions", label: "Predictions", hash: "#predictions" },
  { id: "history", label: "History", hash: "#history" },
  { id: "analytics", label: "ML Analytics", hash: "#analytics" },
];

const OPERATIONS_NAV = [
  { id: "monitoring", label: "Simulated Monitoring", hash: "#monitoring" },
  { id: "alerts", label: "Alerts", hash: "#alerts" },
  { id: "maintenance", label: "Maintenance", hash: "#maintenance" },
];

export function initShell({ onSwitchOrg, onLogout }) {
  const sidebar = document.getElementById("appSidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const toggleBtn = document.getElementById("sidebarToggle");
  const orgSwitcher = document.getElementById("orgSwitcher");
  const logoutBtn = document.getElementById("logoutBtn");

  function setDrawerOpen(open) {
    if (!sidebar || !backdrop || !toggleBtn) return;
    sidebar.classList.toggle("is-open", open);
    backdrop.classList.toggle("is-open", open);
    toggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      const firstLink = sidebar.querySelector(".nav-link");
      if (firstLink) firstLink.focus();
    } else if (document.activeElement && sidebar.contains(document.activeElement)) {
      toggleBtn.focus();
    }
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const isOpen = sidebar?.classList.contains("is-open");
      setDrawerOpen(!isOpen);
    });
  }
  if (backdrop) {
    backdrop.addEventListener("click", () => setDrawerOpen(false));
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && sidebar?.classList.contains("is-open")) {
      setDrawerOpen(false);
    }
  });

  if (orgSwitcher) {
    orgSwitcher.addEventListener("change", () => {
      const orgId = Number(orgSwitcher.value);
      if (Number.isFinite(orgId) && orgId > 0) {
        onSwitchOrg(orgId);
      }
    });
  }

  if (logoutBtn) {
    logoutBtn.addEventListener("click", onLogout);
  }

  const navRoot = document.getElementById("sidebarNav");
  if (navRoot) {
    navRoot.addEventListener("click", (e) => {
      const link = e.target.closest(".nav-link");
      if (link && window.innerWidth < 1024) {
        setDrawerOpen(false);
      }
    });
  }

  function renderNav(st) {
    const activeNavId = st.route?.navId || "overview";
    const workspaceItems = WORKSPACE_NAV.map(item => `
      <li>
        <a class="nav-link" href="${item.hash}" ${activeNavId === item.id ? 'aria-current="page"' : ""}>
          <span style="display:inline-flex; align-items:center; gap:9px;">${renderIconSvg(item.id, 15)}<span>${escapeHtml(item.label)}</span></span>
        </a>
      </li>
    `).join("");

    const operationsItems = OPERATIONS_NAV.map(item => `
      <li>
        <a class="nav-link" href="${item.hash}" ${activeNavId === item.id ? 'aria-current="page"' : ""}>
          <span style="display:inline-flex; align-items:center; gap:9px;">${renderIconSvg(item.id, 15)}<span>${escapeHtml(item.label)}</span></span>
        </a>
      </li>
    `).join("");

    const adminItems = isAdmin()
      ? `<li>
          <a class="nav-link" href="#organization" ${activeNavId === "organization" ? 'aria-current="page"' : ""}>
            <span style="display:inline-flex; align-items:center; gap:9px;">${renderIconSvg("organization", 15)}<span>Organization Admin</span></span>
          </a>
        </li>`
      : "";

    const accountItem = `
      <li>
        <a class="nav-link" href="#account" ${activeNavId === "account" ? 'aria-current="page"' : ""}>
          <span style="display:inline-flex; align-items:center; gap:9px;">${renderIconSvg("account", 15)}<span>Account Settings</span></span>
        </a>
      </li>
    `;

    if (navRoot) {
      navRoot.innerHTML = `
        <div>
          <div class="nav-group-title">Workspace</div>
          <ul class="nav-list">${workspaceItems}</ul>
        </div>
        <div>
          <div class="nav-group-title">Operations</div>
          <ul class="nav-list">${operationsItems}</ul>
        </div>
        <div>
          <div class="nav-group-title">Administration</div>
          <ul class="nav-list">${adminItems}${accountItem}</ul>
        </div>
      `;
    }
  }

  function renderShell(st) {
    const orgNameEl = document.getElementById("orgName");
    const roleBadgeEl = document.getElementById("roleBadge");
    const userNameEl = document.getElementById("userName");
    const userEmailEl = document.getElementById("userEmail");
    const topbarTitleEl = document.getElementById("topbarTitle");
    const topbarOrgEl = document.getElementById("topbarOrg");
    const apiDotEl = document.getElementById("apiStatusDot");
    const apiTextEl = document.getElementById("apiStatusText");

    if (orgNameEl) {
      orgNameEl.textContent = st.activeOrganization?.name || "Loading organization...";
    }
    if (roleBadgeEl) {
      roleBadgeEl.textContent = st.currentRole || "—";
    }
    if (userNameEl) {
      userNameEl.textContent = st.user?.full_name || "Loading...";
    }
    if (userEmailEl) {
      userEmailEl.textContent = st.user?.email || "";
    }
    if (topbarTitleEl) {
      const routeTitle = st.route?.title || "Fleet Overview";
      topbarTitleEl.textContent = st.route?.param && st.route?.name === "machine"
        ? `Machines / ${st.route.param}`
        : routeTitle;
    }
    if (topbarOrgEl) {
      topbarOrgEl.textContent = st.activeOrganization?.name || "";
    }
    if (apiDotEl && apiTextEl) {
      apiDotEl.className = `dot ${st.apiConnected ? "ok" : "dim"}`;
      apiTextEl.textContent = st.apiConnected ? "API Connected" : "Checking API";
    }

    if (orgSwitcher) {
      if (Array.isArray(st.memberships) && st.memberships.length > 1) {
        orgSwitcher.style.display = "block";
        orgSwitcher.innerHTML = "";
        st.memberships.forEach(mem => {
          const opt = document.createElement("option");
          opt.value = String(mem.organization_id);
          opt.textContent = `${mem.organization_name} (${mem.role})`;
          if (mem.organization_id === st.activeOrganization?.id) {
            opt.selected = true;
          }
          orgSwitcher.appendChild(opt);
        });
      } else {
        orgSwitcher.style.display = "none";
      }
    }

    renderNav(st);
  }

  const unsub = subscribe(renderShell);
  renderShell(getState());
  return () => unsub();
}
