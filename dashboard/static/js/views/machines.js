import { apiRequest } from "../api.js";
import { renderIconSvg } from "../components/icons.js";
import {
  openArchiveConfirmDialog,
  openEditMachineDialog,
  openRegisterMachineDialog,
  openRestoreConfirmDialog,
} from "../components/machine_form.js";
import { renderPagination } from "../components/pagination.js";
import { announceToast } from "../components/toast.js";
import { navigateTo } from "../router.js";
import {
  canWrite,
  currentOrgToken,
  getState,
  nextRequestSignal,
  setState,
} from "../store.js";
import {
  escapeHtml,
  formatRiskPct,
  hasPredictions,
  riskClass,
} from "../utils.js";

function formatTimestamp(iso) {
  if (!iso) return "Never";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function buildMachinesQuery(filters) {
  const params = new URLSearchParams();
  if (filters.search.trim()) params.set("search", filters.search.trim());
  if (filters.status) params.set("status", filters.status);
  if (filters.dataset) params.set("dataset", filters.dataset);
  if (filters.healthFilter === "NOT_EVALUATED") {
    params.set("not_evaluated", "true");
  } else if (filters.healthFilter) {
    params.set("health_status", filters.healthFilter);
  }
  if (filters.isAnomaly === "true" || filters.isAnomaly === "false") {
    params.set("is_anomaly", filters.isAnomaly);
  }
  params.set("sort_by", filters.sortBy);
  params.set("sort_order", filters.sortOrder);
  params.set("page", String(filters.page));
  params.set("page_size", String(filters.pageSize));
  return `/machines?${params.toString()}`;
}

export async function mountMachinesView(root) {
  const writable = canWrite();
  const filters = {
    search: "",
    dataset: "",
    status: "active",
    healthFilter: "",
    isAnomaly: "",
    sortBy: "created_at",
    sortOrder: "desc",
    page: 1,
    pageSize: 25,
  };

  let openRegisterOnLoad = false;
  const pending = getState().pendingCompatFilter;
  if (pending && typeof pending === "object") {
    setState({ pendingCompatFilter: null });
    if (pending.action === "register" && writable) {
      openRegisterOnLoad = true;
    }
    if (typeof pending.dataset === "string") filters.dataset = pending.dataset.toLowerCase();
    if (typeof pending.status === "string") filters.status = pending.status;
    if (pending.not_evaluated) {
      filters.healthFilter = "NOT_EVALUATED";
    } else if (typeof pending.health_status === "string") {
      filters.healthFilter = pending.health_status;
    }
    if (pending.is_anomaly === true) filters.isAnomaly = "true";
    if (pending.is_anomaly === false) filters.isAnomaly = "false";
  }

  root.innerHTML = `
    <div class="inv-header">
      <div>
        <h2>Machine Inventory</h2>
        <p>Organization-scoped equipment registry, health tiers, and lifecycle controls.</p>
      </div>
      <div class="detail-actions">
        ${
          writable
            ? `<button type="button" class="btn btn-primary" id="inv-register-btn">
                ${renderIconSvg("plus", 15)} Register Machine
              </button>`
            : `<span class="badge badge-muted">Read-Only (${escapeHtml(getState().currentOrg?.role || "VIEWER")})</span>`
        }
      </div>
    </div>

    <div class="kpi-grid" id="inv-summary-strip" aria-label="Fleet summary metrics">
      <div class="kpi-card"><div class="kpi-label">Active Equipment</div><div class="kpi-value" id="inv-kpi-active">—</div></div>
      <div class="kpi-card"><div class="kpi-label">High Risk</div><div class="kpi-value" id="inv-kpi-high">—</div></div>
      <div class="kpi-card"><div class="kpi-label">Moderate Risk</div><div class="kpi-value" id="inv-kpi-mod">—</div></div>
      <div class="kpi-card"><div class="kpi-label">Not Evaluated</div><div class="kpi-value" id="inv-kpi-uneval">—</div></div>
      <div class="kpi-card"><div class="kpi-label">Archived</div><div class="kpi-value" id="inv-kpi-arch">—</div></div>
    </div>

    <section class="card" aria-label="Machine inventory filters and table">
      <div class="inv-toolbar">
        <div class="form-group" style="flex:1 1 220px;min-width:200px;">
          <label for="inv-search">Search</label>
          <input id="inv-search" type="search" placeholder="Search ID, name, type, location…" value="${escapeHtml(filters.search)}" />
        </div>
        <div class="form-group">
          <label for="inv-dataset">Dataset</label>
          <select id="inv-dataset">
            <option value="">All Datasets</option>
            <option value="cmapss">C-MAPSS</option>
            <option value="ai4i">AI4I 2020</option>
          </select>
        </div>
        <div class="form-group">
          <label for="inv-status">Lifecycle</label>
          <select id="inv-status">
            <option value="active">Active</option>
            <option value="archived">Archived</option>
            <option value="all">All</option>
          </select>
        </div>
        <div class="form-group">
          <label for="inv-health">Health Tier</label>
          <select id="inv-health">
            <option value="">All Tiers</option>
            <option value="HIGH RISK">High Risk</option>
            <option value="MODERATE RISK">Moderate Risk</option>
            <option value="HEALTHY">Healthy</option>
            <option value="NOT_EVALUATED">Not Evaluated</option>
          </select>
        </div>
        <div class="form-group">
          <label for="inv-anomaly">Anomaly</label>
          <select id="inv-anomaly">
            <option value="">All States</option>
            <option value="true">Anomalous Only</option>
            <option value="false">Normal Only</option>
          </select>
        </div>
        <button type="button" class="btn btn-secondary btn-sm" id="inv-clear-btn">Clear Filters</button>
      </div>

      <div id="inv-table-region">
        <div class="loading-state">Loading machine inventory…</div>
      </div>
      <div id="inv-pagination-bar"></div>
    </section>
  `;

  const searchInput = root.querySelector("#inv-search");
  const datasetSelect = root.querySelector("#inv-dataset");
  const statusSelect = root.querySelector("#inv-status");
  const healthSelect = root.querySelector("#inv-health");
  const anomalySelect = root.querySelector("#inv-anomaly");
  const clearBtn = root.querySelector("#inv-clear-btn");
  const registerBtn = root.querySelector("#inv-register-btn");
  const tableRegion = root.querySelector("#inv-table-region");
  const paginationBar = root.querySelector("#inv-pagination-bar");

  datasetSelect.value = filters.dataset;
  statusSelect.value = filters.status;
  healthSelect.value = filters.healthFilter;
  anomalySelect.value = filters.isAnomaly;

  let searchTimer = null;
  let loadSeq = 0;
  let lastMachines = [];
  let lastSummary = null;

  function hasActiveFilters() {
    return Boolean(
      filters.search.trim() ||
        filters.dataset ||
        filters.status !== "active" ||
        filters.healthFilter ||
        filters.isAnomaly
    );
  }

  function resetFilters() {
    filters.search = "";
    filters.dataset = "";
    filters.status = "active";
    filters.healthFilter = "";
    filters.isAnomaly = "";
    filters.page = 1;
    searchInput.value = "";
    datasetSelect.value = "";
    statusSelect.value = "active";
    healthSelect.value = "";
    anomalySelect.value = "";
    loadInventory();
  }

  function sortIndicator(col) {
    if (filters.sortBy !== col) return "";
    return filters.sortOrder === "asc" ? " ▲" : " ▼";
  }

  function renderSummary(summary) {
    if (!summary) return;
    root.querySelector("#inv-kpi-active").textContent = String(summary.active_machines ?? 0);
    root.querySelector("#inv-kpi-high").textContent = String(summary.active_high_risk ?? 0);
    root.querySelector("#inv-kpi-mod").textContent = String(summary.active_moderate_risk ?? 0);
    root.querySelector("#inv-kpi-uneval").textContent = String(summary.active_not_evaluated ?? 0);
    root.querySelector("#inv-kpi-arch").textContent = String(summary.archived_machines ?? 0);
  }

  function renderTable(data) {
    const machines = Array.isArray(data?.items)
      ? data.items
      : Array.isArray(data?.machines)
      ? data.machines
      : [];
    const total = Number(data?.total ?? machines.length);
    lastMachines = machines;

    const totalOrgMachines =
      (lastSummary?.active_machines ?? 0) + (lastSummary?.archived_machines ?? 0);

    if (total === 0) {
      paginationBar.innerHTML = "";
      if (totalOrgMachines === 0 && !hasActiveFilters()) {
        tableRegion.innerHTML = `
          <div class="empty-state">
            <h3>Your organization has no registered machines yet</h3>
            <p class="text-muted">Register your first C-MAPSS or AI4I 2020 asset to begin running predictive maintenance evaluations.</p>
            ${
              writable
                ? `<button type="button" class="btn btn-primary" id="inv-empty-register-btn">
                    ${renderIconSvg("plus", 15)} Register Machine
                  </button>`
                : `<p class="text-muted">Contact an organization Administrator or Engineer to register equipment.</p>`
            }
          </div>
        `;
        const emptyBtn = tableRegion.querySelector("#inv-empty-register-btn");
        if (emptyBtn) {
          emptyBtn.addEventListener("click", () => {
            openRegisterMachineDialog({ onSuccess: () => loadInventory() });
          });
        }
        return;
      }

      tableRegion.innerHTML = `
        <div class="empty-state">
          <h3>No machines match the current filters</h3>
          <p class="text-muted">Try adjusting your search query, lifecycle filter, or health tier selection.</p>
          <button type="button" class="btn btn-secondary" id="inv-empty-clear-btn">Clear Filters</button>
        </div>
      `;
      tableRegion.querySelector("#inv-empty-clear-btn")?.addEventListener("click", resetFilters);
      return;
    }

    const rowsHtml = machines
      .map((m) => {
        const evaluated = hasPredictions(m);
        const healthBadge = evaluated
          ? `<span class="badge ${riskClass(m.latest_health_status)}">${escapeHtml(m.latest_health_status)}</span>`
          : `<span class="badge badge-muted">NOT EVALUATED</span>`;
        const riskText = evaluated ? formatRiskPct(m.latest_failure_probability) : "—";
        const anomBadge = evaluated
          ? m.latest_is_anomaly
            ? `<span class="badge badge-warning">ANOMALOUS</span>`
            : `<span class="badge badge-muted">Normal</span>`
          : `<span class="text-muted">—</span>`;
        const lifecycleBadge =
          m.is_archived
            ? `<span class="badge badge-muted">ARCHIVED</span>`
            : `<span class="badge badge-info">ACTIVE</span>`;

        const writeActions = writable
          ? `<button type="button" class="btn btn-secondary btn-sm" data-action="edit" data-id="${escapeHtml(m.machine_id)}">Edit</button>
             ${
               m.is_archived
                 ? `<button type="button" class="btn btn-secondary btn-sm" data-action="restore" data-id="${escapeHtml(m.machine_id)}">Restore</button>`
                 : `<button type="button" class="btn btn-secondary btn-sm" data-action="archive" data-id="${escapeHtml(m.machine_id)}">Archive</button>`
             }`
          : "";

        return `
          <tr>
            <td>
              <a class="machine-link" href="#machine/${encodeURIComponent(m.machine_id)}">${escapeHtml(m.name || m.machine_id)}</a>
              <span class="machine-id-sub">${escapeHtml(m.machine_id)}${m.machine_type ? ` · ${escapeHtml(m.machine_type)}` : ""}</span>
            </td>
            <td><span class="badge badge-info">${escapeHtml((m.dataset || "cmapss").toUpperCase())}</span></td>
            <td>${escapeHtml(m.location || "—")}</td>
            <td>${lifecycleBadge}</td>
            <td>${healthBadge}</td>
            <td class="mono">${escapeHtml(riskText)}</td>
            <td>${anomBadge}</td>
            <td>${escapeHtml(formatTimestamp(m.latest_prediction_at))}</td>
            <td>
              <div class="row-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-action="inspect" data-id="${escapeHtml(m.machine_id)}">Inspect</button>
                ${writeActions}
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    tableRegion.innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th><button type="button" class="sort-btn" data-sort="name">Machine${sortIndicator("name")}</button></th>
              <th>Dataset</th>
              <th>Location</th>
              <th>Lifecycle</th>
              <th>Health Tier</th>
              <th><button type="button" class="sort-btn" data-sort="latest_risk_score">Risk Score${sortIndicator("latest_risk_score")}</button></th>
              <th>Anomaly</th>
              <th><button type="button" class="sort-btn" data-sort="latest_prediction_at">Last Evaluated${sortIndicator("latest_prediction_at")}</button></th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;

    tableRegion.querySelectorAll(".sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.dataset.sort;
        if (!col) return;
        if (filters.sortBy === col) {
          filters.sortOrder = filters.sortOrder === "asc" ? "desc" : "asc";
        } else {
          filters.sortBy = col;
          filters.sortOrder = col === "name" ? "asc" : "desc";
        }
        filters.page = 1;
        loadInventory();
      });
    });

    tableRegion.querySelectorAll("button[data-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const action = btn.dataset.action;
        const machineId = btn.dataset.id;
        const machine = lastMachines.find((item) => item.machine_id === machineId);
        if (!machineId) return;

        if (action === "inspect") {
          navigateTo(`#machine/${encodeURIComponent(machineId)}`);
          return;
        }
        if (!machine) return;
        if (action === "edit") {
          openEditMachineDialog(machine, { onSuccess: () => loadInventory() });
        } else if (action === "archive") {
          openArchiveConfirmDialog(machine, { onSuccess: () => loadInventory() });
        } else if (action === "restore") {
          openRestoreConfirmDialog(machine, { onSuccess: () => loadInventory() });
        }
      });
    });

    renderPagination(paginationBar, {
      page: Number(data.page ?? filters.page),
      pageSize: Number(data.page_size ?? filters.pageSize),
      total,
      onPageChange: (nextPage) => {
        filters.page = nextPage;
        loadInventory();
      },
      onPageSizeChange: (nextSize) => {
        filters.pageSize = nextSize;
        filters.page = 1;
        loadInventory();
      },
    });
  }

  async function loadInventory() {
    const seq = ++loadSeq;
    const orgToken = currentOrgToken();
    const signal = nextRequestSignal();
    tableRegion.innerHTML = `<div class="loading-state">Loading machine inventory…</div>`;

    try {
      const [summaryRes, listRes] = await Promise.all([
        apiRequest("/fleet/summary", { signal }),
        apiRequest(buildMachinesQuery(filters), { signal }),
      ]);
      if (seq !== loadSeq || orgToken !== currentOrgToken()) return;
      lastSummary = summaryRes;
      setState({ fleetSummary: summaryRes });
      renderSummary(summaryRes);
      renderTable(listRes);
    } catch (err) {
      if (err?.name === "AbortError" || seq !== loadSeq || orgToken !== currentOrgToken()) {
        return;
      }
      const msg = err?.message || "Failed to load machine inventory.";
      tableRegion.innerHTML = `
        <div class="error-state">
          <p>${escapeHtml(msg)}</p>
          <button type="button" class="btn btn-secondary btn-sm" id="inv-retry-btn">Retry</button>
        </div>
      `;
      tableRegion.querySelector("#inv-retry-btn")?.addEventListener("click", loadInventory);
      announceToast(msg, "error");
    }
  }

  if (registerBtn) {
    registerBtn.addEventListener("click", () => {
      openRegisterMachineDialog({ onSuccess: () => loadInventory() });
    });
  }

  searchInput.addEventListener("input", () => {
    filters.search = searchInput.value;
    filters.page = 1;
    if (searchTimer) clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      loadInventory();
    }, 220);
  });

  datasetSelect.addEventListener("change", () => {
    filters.dataset = datasetSelect.value;
    filters.page = 1;
    loadInventory();
  });

  statusSelect.addEventListener("change", () => {
    filters.status = statusSelect.value;
    filters.page = 1;
    loadInventory();
  });

  healthSelect.addEventListener("change", () => {
    filters.healthFilter = healthSelect.value;
    filters.page = 1;
    loadInventory();
  });

  anomalySelect.addEventListener("change", () => {
    filters.isAnomaly = anomalySelect.value;
    filters.page = 1;
    loadInventory();
  });

  clearBtn.addEventListener("click", resetFilters);

  await loadInventory();
  if (openRegisterOnLoad && writable) {
    openRegisterMachineDialog({ onSuccess: () => loadInventory() });
  }

  return () => {
    if (searchTimer) {
      clearTimeout(searchTimer);
      searchTimer = null;
    }
  };
}
