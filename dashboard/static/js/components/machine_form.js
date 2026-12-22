/** Accessible Register, Edit, Archive, and Restore dialogs for machines. */
import { apiRequest } from "../api.js";
import { currentOrgToken } from "../store.js";
import { escapeHtml } from "../utils.js";
import { openDialog } from "./dialog.js";
import { announceToast } from "./toast.js";

function validateMachineIdClient(raw) {
  const cleaned = (raw || "").trim();
  if (!cleaned) return "Machine ID is required.";
  if (cleaned.length > 64) return "Machine ID must be 64 characters or fewer.";
  if (/[\/\\?#%]/.test(cleaned)) return "Machine ID cannot contain /, \\, ?, #, or % characters.";
  return null;
}

export function openRegisterMachineDialog({ onSuccess }) {
  const bodyHtml = `
    <div class="modal-form-grid">
      <div class="form-group">
        <label for="dlg-reg-id">Machine ID <span aria-hidden="true">*</span></label>
        <input type="text" id="dlg-reg-id" maxlength="64" placeholder="e.g. M-MILL-01" required>
      </div>
      <div class="form-group">
        <label for="dlg-reg-dataset">Dataset Profile <span aria-hidden="true">*</span></label>
        <select id="dlg-reg-dataset">
          <option value="ai4i" selected>ai4i (Tool Wear / Milling)</option>
          <option value="cmapss">cmapss (Turbofan Engine)</option>
        </select>
      </div>
      <div class="form-group">
        <label for="dlg-reg-name">Machine Name</label>
        <input type="text" id="dlg-reg-name" maxlength="120" placeholder="e.g. Primary CNC Mill">
      </div>
      <div class="form-group" id="dlg-reg-type-wrap">
        <label for="dlg-reg-type">Machine Type (AI4I: L, M, or H)</label>
        <select id="dlg-reg-type">
          <option value="">Unspecified (selected per inference)</option>
          <option value="L">L (Low)</option>
          <option value="M">M (Medium)</option>
          <option value="H">H (High)</option>
        </select>
      </div>
      <div class="form-group">
        <label for="dlg-reg-mfr">Manufacturer</label>
        <input type="text" id="dlg-reg-mfr" maxlength="128" placeholder="Optional">
      </div>
      <div class="form-group">
        <label for="dlg-reg-model">Model Number</label>
        <input type="text" id="dlg-reg-model" maxlength="128" placeholder="Optional">
      </div>
      <div class="form-group">
        <label for="dlg-reg-loc">Physical Location</label>
        <input type="text" id="dlg-reg-loc" maxlength="128" placeholder="e.g. Plant A — Bay 3">
      </div>
      <div class="form-group modal-span-2">
        <label for="dlg-reg-desc">Description</label>
        <textarea id="dlg-reg-desc" rows="2" maxlength="1000" placeholder="Optional equipment notes"></textarea>
      </div>
    </div>
  `;

  openDialog({
    title: "Register New Machine",
    description: "New machines start in Not Evaluated state until sensor telemetry is submitted.",
    bodyHtml,
    confirmLabel: "Register Machine",
    onMount: ({ dialog }) => {
      const dsEl = dialog.querySelector("#dlg-reg-dataset");
      const typeWrap = dialog.querySelector("#dlg-reg-type-wrap");
      dsEl?.addEventListener("change", () => {
        if (!typeWrap) return;
        if (dsEl.value === "ai4i") {
          typeWrap.innerHTML = `
            <label for="dlg-reg-type">Machine Type (AI4I: L, M, or H)</label>
            <select id="dlg-reg-type">
              <option value="">Unspecified (selected per inference)</option>
              <option value="L">L (Low)</option>
              <option value="M">M (Medium)</option>
              <option value="H">H (High)</option>
            </select>
          `;
        } else {
          typeWrap.innerHTML = `
            <label for="dlg-reg-type">Machine Type (Optional)</label>
            <input type="text" id="dlg-reg-type" maxlength="64" placeholder="e.g. FD001">
          `;
        }
      });
    },
    onConfirm: async ({ dialog, setError, setBusy, close, isClosed }) => {
      const machineIdRaw = dialog.querySelector("#dlg-reg-id")?.value || "";
      const idErr = validateMachineIdClient(machineIdRaw);
      if (idErr) {
        setError(idErr);
        dialog.querySelector("#dlg-reg-id")?.focus();
        return;
      }
      const orgToken = currentOrgToken();
      setBusy(true, "Registering...");
      try {
        const created = await apiRequest("/machines", {
          method: "POST",
          body: {
            machine_id: machineIdRaw.trim(),
            dataset: dialog.querySelector("#dlg-reg-dataset")?.value || "ai4i",
            name: (dialog.querySelector("#dlg-reg-name")?.value || "").trim() || null,
            machine_type: (dialog.querySelector("#dlg-reg-type")?.value || "").trim() || null,
            manufacturer: (dialog.querySelector("#dlg-reg-mfr")?.value || "").trim() || null,
            model_number: (dialog.querySelector("#dlg-reg-model")?.value || "").trim() || null,
            location: (dialog.querySelector("#dlg-reg-loc")?.value || "").trim() || null,
            description: (dialog.querySelector("#dlg-reg-desc")?.value || "").trim() || null,
          },
        });
        if (isClosed() || orgToken !== currentOrgToken()) return;
        close();
        announceToast(`Registered machine ${created.machine_id} (Not Evaluated)`, "success");
        if (typeof onSuccess === "function") await onSuccess(created);
      } catch (err) {
        if (isClosed() || orgToken !== currentOrgToken()) return;
        setBusy(false);
        setError(err.message || "Failed to register machine");
      }
    },
  });
}

export function openEditMachineDialog(machine, { onSuccess }) {
  const isAi4i = machine.dataset === "ai4i";
  const typeFieldHtml = isAi4i
    ? `<select id="dlg-edit-type">
         <option value="" ${!machine.machine_type ? "selected" : ""}>Unspecified</option>
         <option value="L" ${machine.machine_type === "L" ? "selected" : ""}>L (Low)</option>
         <option value="M" ${machine.machine_type === "M" ? "selected" : ""}>M (Medium)</option>
         <option value="H" ${machine.machine_type === "H" ? "selected" : ""}>H (High)</option>
       </select>`
    : `<input type="text" id="dlg-edit-type" maxlength="64" value="${escapeHtml(machine.machine_type || "")}">`;

  const bodyHtml = `
    <div class="modal-form-grid">
      <div class="form-group">
        <label>Machine ID (Immutable)</label>
        <input type="text" class="mono" value="${escapeHtml(machine.machine_id)}" disabled>
      </div>
      <div class="form-group">
        <label>Dataset Profile (Immutable)</label>
        <input type="text" value="${escapeHtml(machine.dataset)}" disabled>
      </div>
      <div class="form-group">
        <label for="dlg-edit-name">Machine Name</label>
        <input type="text" id="dlg-edit-name" maxlength="120" value="${escapeHtml(machine.name || "")}">
      </div>
      <div class="form-group">
        <label for="dlg-edit-type">Machine Type</label>
        ${typeFieldHtml}
      </div>
      <div class="form-group">
        <label for="dlg-edit-mfr">Manufacturer</label>
        <input type="text" id="dlg-edit-mfr" maxlength="128" value="${escapeHtml(machine.manufacturer || "")}">
      </div>
      <div class="form-group">
        <label for="dlg-edit-model">Model Number</label>
        <input type="text" id="dlg-edit-model" maxlength="128" value="${escapeHtml(machine.model_number || "")}">
      </div>
      <div class="form-group">
        <label for="dlg-edit-loc">Physical Location</label>
        <input type="text" id="dlg-edit-loc" maxlength="128" value="${escapeHtml(machine.location || "")}">
      </div>
      <div class="form-group modal-span-2">
        <label for="dlg-edit-desc">Description</label>
        <textarea id="dlg-edit-desc" rows="2" maxlength="1000">${escapeHtml(machine.description || "")}</textarea>
      </div>
    </div>
  `;

  openDialog({
    title: `Edit Metadata — ${machine.machine_id}`,
    description: "Machine ID, dataset profile, and organization ownership are immutable.",
    bodyHtml,
    confirmLabel: "Save Changes",
    onConfirm: async ({ dialog, setError, setBusy, close, isClosed }) => {
      const orgToken = currentOrgToken();
      setBusy(true, "Saving...");
      try {
        const updated = await apiRequest(`/machines/${encodeURIComponent(machine.machine_id)}`, {
          method: "PATCH",
          body: {
            name: (dialog.querySelector("#dlg-edit-name")?.value || "").trim() || null,
            machine_type: (dialog.querySelector("#dlg-edit-type")?.value || "").trim() || null,
            manufacturer: (dialog.querySelector("#dlg-edit-mfr")?.value || "").trim() || null,
            model_number: (dialog.querySelector("#dlg-edit-model")?.value || "").trim() || null,
            location: (dialog.querySelector("#dlg-edit-loc")?.value || "").trim() || null,
            description: (dialog.querySelector("#dlg-edit-desc")?.value || "").trim() || null,
          },
        });
        if (isClosed() || orgToken !== currentOrgToken()) return;
        close();
        announceToast(`Updated ${updated.machine_id}`, "success");
        if (typeof onSuccess === "function") await onSuccess(updated);
      } catch (err) {
        if (isClosed() || orgToken !== currentOrgToken()) return;
        setBusy(false);
        setError(err.message || "Failed to update machine metadata");
      }
    },
  });
}

export function openArchiveConfirmDialog(machine, { onSuccess }) {
  const bodyHtml = `
    <ul class="confirm-bullets">
      <li>The machine will be excluded from the default active inventory and fleet risk totals.</li>
      <li>All existing prediction history will be retained and remains inspectable.</li>
      <li>New prediction submissions and metadata edits will be blocked until restoration.</li>
    </ul>
  `;
  openDialog({
    title: `Archive Machine ${machine.machine_id}?`,
    description: "Archived machines are preserved for auditability and can be restored later.",
    bodyHtml,
    confirmLabel: "Archive Machine",
    confirmVariant: "danger",
    onConfirm: async ({ setError, setBusy, close, isClosed }) => {
      const orgToken = currentOrgToken();
      setBusy(true, "Archiving...");
      try {
        const res = await apiRequest(`/machines/${encodeURIComponent(machine.machine_id)}/archive`, {
          method: "POST",
        });
        if (isClosed() || orgToken !== currentOrgToken()) return;
        close();
        announceToast(`Archived ${res.machine_id}`, "info");
        if (typeof onSuccess === "function") await onSuccess(res);
      } catch (err) {
        if (isClosed() || orgToken !== currentOrgToken()) return;
        setBusy(false);
        setError(err.message || "Failed to archive machine");
      }
    },
  });
}

export function openRestoreConfirmDialog(machine, { onSuccess }) {
  const bodyHtml = `
    <ul class="confirm-bullets">
      <li>The machine will return to the active equipment inventory.</li>
      <li>Existing historical predictions remain available.</li>
      <li>Restoration does not automatically generate a new prediction.</li>
    </ul>
  `;
  openDialog({
    title: `Restore Machine ${machine.machine_id}?`,
    description: "Restoring makes this machine active again for telemetry predictions.",
    bodyHtml,
    confirmLabel: "Restore Machine",
    onConfirm: async ({ setError, setBusy, close, isClosed }) => {
      const orgToken = currentOrgToken();
      setBusy(true, "Restoring...");
      try {
        const res = await apiRequest(`/machines/${encodeURIComponent(machine.machine_id)}/restore`, {
          method: "POST",
        });
        if (isClosed() || orgToken !== currentOrgToken()) return;
        close();
        announceToast(`Restored ${res.machine_id}`, "success");
        if (typeof onSuccess === "function") await onSuccess(res);
      } catch (err) {
        if (isClosed() || orgToken !== currentOrgToken()) return;
        setBusy(false);
        setError(err.message || "Failed to restore machine");
      }
    },
  });
}
