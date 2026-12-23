/** Dedicated Account Settings View (/dashboard#account). */
import { apiRequest } from "../api.js";
import { announceToast } from "../components/toast.js";
import { getState } from "../store.js";
import { escapeHtml } from "../utils.js";

export async function mountAccountView(root, { onSwitchOrg, onLogout } = {}) {
  const st = getState();
  const user = st.user || {};
  const orgs = Array.isArray(st.organizations) ? st.organizations : [];
  const currentOrgId = st.currentOrg?.id;

  root.innerHTML = `
    <div class="pred-header">
      <div>
        <h2>Account Settings</h2>
        <p>Authenticated user profile, active organization context, and session controls.</p>
      </div>
    </div>

    <section class="card" style="margin-bottom:18px;" aria-label="User profile">
      <div class="card-header"><h3>Profile &amp; Session</h3></div>
      <div class="meta-grid">
        <div class="meta-item"><div class="m-k">Full Name</div><div class="m-v">${escapeHtml(user.full_name || "—")}</div></div>
        <div class="meta-item"><div class="m-k">Email</div><div class="m-v mono">${escapeHtml(user.email || "—")}</div></div>
        <div class="meta-item"><div class="m-k">Active Organization</div><div class="m-v">${escapeHtml(st.currentOrg?.name || "—")}</div></div>
        <div class="meta-item"><div class="m-k">Organization Role</div><div class="m-v"><span class="badge badge-info">${escapeHtml(st.currentRole || "VIEWER")}</span></div></div>
      </div>
      <div style="margin-top:14px;">
        <button type="button" class="btn btn-secondary btn-sm" id="acct-logout-btn">Sign Out</button>
      </div>
    </section>

    <section class="card" aria-label="Organization memberships">
      <div class="card-header"><h3>Organization Memberships (${escapeHtml(String(orgs.length))})</h3></div>
      ${
        orgs.length === 0
          ? `<p class="text-muted">No organization memberships found.</p>`
          : `<div class="table-wrap">
              <table class="data-table">
                <thead><tr><th>Organization</th><th>Slug</th><th>Role</th><th>Action</th></tr></thead>
                <tbody>
                  ${orgs
                    .map(
                      (o) => `
                    <tr>
                      <td>${escapeHtml(o.name)}</td>
                      <td class="mono">${escapeHtml(o.slug)}</td>
                      <td><span class="badge badge-info">${escapeHtml(o.role)}</span></td>
                      <td>
                        ${
                          o.id === currentOrgId
                            ? `<span class="badge badge-muted">Active</span>`
                            : `<button type="button" class="btn btn-secondary btn-sm acct-switch-btn" data-org-id="${escapeHtml(String(o.id))}">Switch</button>`
                        }
                      </td>
                    </tr>`
                    )
                    .join("")}
                </tbody>
              </table>
            </div>`
      }
    </section>
  `;

  root.querySelector("#acct-logout-btn")?.addEventListener("click", async () => {
    if (typeof onLogout === "function") {
      await onLogout();
      return;
    }
    try {
      await apiRequest("/auth/logout", { method: "POST" });
      window.location.href = "/login";
    } catch (err) {
      announceToast(err?.message || "Logout failed", "error");
    }
  });

  root.querySelectorAll(".acct-switch-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const orgId = Number(btn.dataset.orgId);
      if (typeof onSwitchOrg === "function" && Number.isFinite(orgId)) {
        await onSwitchOrg(orgId);
      }
    });
  });
}
