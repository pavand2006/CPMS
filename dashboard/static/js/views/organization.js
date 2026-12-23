/** Dedicated Organization Administration View (/dashboard#organization, ADMIN only). */
import { apiRequest } from "../api.js";
import { announceToast } from "../components/toast.js";
import { currentOrgToken, getState, nextRequestSignal } from "../store.js";
import { escapeHtml } from "../utils.js";

function fmtDate(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString(undefined, { year: "numeric", month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

export async function mountOrganizationView(root) {
  if (getState().currentRole !== "ADMIN") {
    root.innerHTML = `
      <div class="error-state">
        <h2>Administrator Access Required (HTTP 403)</h2>
        <p>Your current role (${escapeHtml(getState().currentRole || "VIEWER")}) does not permit organization administration.</p>
      </div>
    `;
    return;
  }

  let destroyed = false;
  root.innerHTML = `
    <div class="pred-header">
      <div>
        <h2>Organization Administration</h2>
        <p>Manage organization members, pending invitations, and security audit events.</p>
      </div>
      <div class="detail-actions">
        <button type="button" class="btn btn-secondary btn-sm" id="org-refresh-btn">Refresh</button>
      </div>
    </div>
    <div id="org-body">
      <div class="loading-state">Loading organization administration…</div>
    </div>
  `;

  const bodyEl = root.querySelector("#org-body");

  async function loadAll() {
    const orgToken = currentOrgToken();
    const signal = nextRequestSignal();
    bodyEl.innerHTML = `<div class="loading-state">Loading organization administration…</div>`;
    try {
      const [org, membersRes, invRes, auditRes] = await Promise.all([
        apiRequest("/orgs/current", { signal }),
        apiRequest("/orgs/members", { signal }),
        apiRequest("/orgs/invitations", { signal }),
        apiRequest("/audit-events?page=1&page_size=20", { signal }),
      ]);
      if (destroyed || orgToken !== currentOrgToken()) return;

      const members = Array.isArray(membersRes) ? membersRes : membersRes?.members || [];
      const invitations = Array.isArray(invRes) ? invRes : invRes?.invitations || [];
      const events = Array.isArray(auditRes) ? auditRes : auditRes?.items || auditRes?.events || [];

      bodyEl.innerHTML = `
        <section class="card" style="margin-bottom:18px;" aria-label="Organization profile">
          <div class="card-header"><h3>Active Organization</h3></div>
          <div class="meta-grid">
            <div class="meta-item"><div class="m-k">Organization Name</div><div class="m-v">${escapeHtml(org.name)}</div></div>
            <div class="meta-item"><div class="m-k">Slug</div><div class="m-v mono">${escapeHtml(org.slug)}</div></div>
            <div class="meta-item"><div class="m-k">Organization ID</div><div class="m-v mono">${escapeHtml(String(org.id))}</div></div>
            <div class="meta-item"><div class="m-k">Members</div><div class="m-v mono">${escapeHtml(String(members.length))}</div></div>
          </div>
        </section>

        <section class="card" style="margin-bottom:18px;" aria-label="Organization members">
          <div class="card-header"><h3>Members &amp; Roles</h3></div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr><th>User</th><th>Email</th><th>Role</th><th>Joined</th><th>Actions</th></tr>
              </thead>
              <tbody>
                ${members
                  .map(
                    (m) => `
                  <tr>
                    <td>${escapeHtml(m.full_name || "—")}</td>
                    <td class="mono">${escapeHtml(m.email)}</td>
                    <td>
                      <select class="org-role-select" data-user-id="${escapeHtml(String(m.user_id))}" aria-label="Role for ${escapeHtml(m.email)}">
                        <option value="ADMIN" ${m.role === "ADMIN" ? "selected" : ""}>ADMIN</option>
                        <option value="ENGINEER" ${m.role === "ENGINEER" ? "selected" : ""}>ENGINEER</option>
                        <option value="VIEWER" ${m.role === "VIEWER" ? "selected" : ""}>VIEWER</option>
                      </select>
                    </td>
                    <td>${escapeHtml(fmtDate(m.created_at))}</td>
                    <td>
                      <button type="button" class="btn btn-secondary btn-sm org-remove-btn" data-user-id="${escapeHtml(String(m.user_id))}" data-email="${escapeHtml(m.email)}">Remove</button>
                    </td>
                  </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </section>

        <section class="card" style="margin-bottom:18px;" aria-label="Invitations">
          <div class="card-header"><h3>Pending Invitations</h3></div>
          <p class="text-muted" style="margin:0 0 12px;font-size:0.84rem;">
            Invitations are hashed and recorded, but public invitation acceptance remains disabled (HTTP 503) until email ownership verification is enabled.
          </p>
          <form id="org-invite-form" style="display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end;margin-bottom:14px;">
            <div class="form-group" style="flex:1 1 220px;margin:0;">
              <label for="org-inv-email">Invite Email</label>
              <input id="org-inv-email" type="email" placeholder="engineer@company.com" required />
            </div>
            <div class="form-group" style="margin:0;">
              <label for="org-inv-role">Role</label>
              <select id="org-inv-role">
                <option value="ENGINEER" selected>ENGINEER</option>
                <option value="VIEWER">VIEWER</option>
                <option value="ADMIN">ADMIN</option>
              </select>
            </div>
            <button type="submit" class="btn btn-primary btn-sm">Create Invitation</button>
          </form>
          ${
            invitations.length === 0
              ? `<p class="text-muted">No pending invitations.</p>`
              : `<div class="table-wrap">
                  <table class="data-table">
                    <thead><tr><th>Email</th><th>Role</th><th>Status</th><th>Expires</th><th>Action</th></tr></thead>
                    <tbody>
                      ${invitations
                        .map(
                          (inv) => `
                        <tr>
                          <td class="mono">${escapeHtml(inv.email)}</td>
                          <td><span class="badge badge-info">${escapeHtml(inv.role)}</span></td>
                          <td>${escapeHtml(inv.status || "pending")}</td>
                          <td>${escapeHtml(fmtDate(inv.expires_at))}</td>
                          <td><button type="button" class="btn btn-secondary btn-sm org-revoke-inv" data-inv-id="${escapeHtml(String(inv.id))}">Revoke</button></td>
                        </tr>`
                        )
                        .join("")}
                    </tbody>
                  </table>
                </div>`
          }
        </section>

        <section class="card" aria-label="Security audit log">
          <div class="card-header"><h3>Recent Security Audit Events</h3></div>
          ${
            events.length === 0
              ? `<p class="text-muted">No security audit events recorded.</p>`
              : `<div class="table-wrap">
                  <table class="data-table">
                    <thead><tr><th>Timestamp</th><th>Event</th><th>Outcome</th><th>Details</th></tr></thead>
                    <tbody>
                      ${events
                        .map(
                          (ev) => `
                        <tr>
                          <td>${escapeHtml(fmtDate(ev.created_at))}</td>
                          <td class="mono">${escapeHtml(ev.event_type)}</td>
                          <td><span class="badge ${ev.outcome === "success" ? "badge-info" : "badge-warning"}">${escapeHtml(ev.outcome || "—")}</span></td>
                          <td>${escapeHtml(ev.detail || ev.target || "—")}</td>
                        </tr>`
                        )
                        .join("")}
                    </tbody>
                  </table>
                </div>`
          }
        </section>
      `;

      bodyEl.querySelectorAll(".org-role-select").forEach((sel) => {
        sel.addEventListener("change", async () => {
          const uid = sel.dataset.userId;
          try {
            await apiRequest(`/orgs/members/${encodeURIComponent(uid)}`, {
              method: "PATCH",
              body: { role: sel.value },
            });
            announceToast("Member role updated", "success");
            loadAll();
          } catch (err) {
            announceToast(err?.message || "Failed to update role", "error");
            loadAll();
          }
        });
      });

      bodyEl.querySelectorAll(".org-remove-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const uid = btn.dataset.userId;
          const email = btn.dataset.email;
          if (!window.confirm(`Remove ${email} from this organization?`)) return;
          try {
            await apiRequest(`/orgs/members/${encodeURIComponent(uid)}`, { method: "DELETE" });
            announceToast(`Removed ${email}`, "success");
            loadAll();
          } catch (err) {
            announceToast(err?.message || "Failed to remove member", "error");
          }
        });
      });

      bodyEl.querySelector("#org-invite-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const email = (bodyEl.querySelector("#org-inv-email")?.value || "").trim();
        const role = bodyEl.querySelector("#org-inv-role")?.value || "ENGINEER";
        if (!email) return;
        try {
          await apiRequest("/orgs/invitations", {
            method: "POST",
            body: { email, role },
          });
          announceToast(`Created invitation for ${email}`, "success");
          loadAll();
        } catch (err) {
          announceToast(err?.message || "Failed to create invitation", "error");
        }
      });

      bodyEl.querySelectorAll(".org-revoke-inv").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = btn.dataset.invId;
          try {
            await apiRequest(`/orgs/invitations/${encodeURIComponent(id)}`, { method: "DELETE" });
            announceToast("Invitation revoked", "success");
            loadAll();
          } catch (err) {
            announceToast(err?.message || "Failed to revoke invitation", "error");
          }
        });
      });
    } catch (err) {
      if (err?.name === "AbortError" || destroyed || orgToken !== currentOrgToken()) return;
      bodyEl.innerHTML = `<div class="card error-state"><p>${escapeHtml(err?.message || "Failed to load organization details.")}</p></div>`;
    }
  }

  root.querySelector("#org-refresh-btn")?.addEventListener("click", loadAll);
  await loadAll();
  return () => {
    destroyed = true;
  };
}
