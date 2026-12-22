/** Accessible native modal dialog infrastructure (focus trap, Escape, scroll lock). */
import { escapeHtml } from "../utils.js";

let activeCleanup = null;

export function closeActiveDialog() {
  if (typeof activeCleanup === "function") {
    activeCleanup(true);
  }
}

export function openDialog({
  title,
  description = "",
  bodyHtml = "",
  confirmLabel = "Confirm",
  confirmVariant = "primary",
  cancelLabel = "Cancel",
  onMount = null,
  onConfirm = null,
}) {
  closeActiveDialog();

  const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  const previousOverflow = document.body.style.overflow;
  document.body.style.overflow = "hidden";

  const backdrop = document.createElement("div");
  backdrop.className = "cpms-modal-backdrop";

  const dialog = document.createElement("div");
  dialog.className = "cpms-modal";
  dialog.setAttribute("role", "dialog");
  dialog.setAttribute("aria-modal", "true");
  dialog.setAttribute("aria-labelledby", "cpmsDialogTitle");
  if (description) {
    dialog.setAttribute("aria-describedby", "cpmsDialogDesc");
  }

  const btnClass = confirmVariant === "danger" ? "btn btn-danger" : "btn btn-primary";
  dialog.innerHTML = `
    <div class="cpms-modal-header">
      <h2 id="cpmsDialogTitle">${escapeHtml(title)}</h2>
      <button type="button" class="btn-icon cpms-modal-close" aria-label="Close dialog">&times;</button>
    </div>
    ${description ? `<p class="cpms-modal-desc" id="cpmsDialogDesc">${escapeHtml(description)}</p>` : ""}
    <div class="cpms-modal-body" id="cpmsDialogBody">${bodyHtml}</div>
    <div class="cpms-modal-error" id="cpmsDialogError" role="alert" aria-live="assertive" style="display:none;"></div>
    <div class="cpms-modal-footer">
      <button type="button" class="btn btn-secondary" id="cpmsDialogCancel">${escapeHtml(cancelLabel)}</button>
      <button type="button" class="${btnClass}" id="cpmsDialogConfirm">${escapeHtml(confirmLabel)}</button>
    </div>
  `;

  backdrop.appendChild(dialog);
  document.body.appendChild(backdrop);

  let isBusy = false;
  let closed = false;

  const confirmBtn = dialog.querySelector("#cpmsDialogConfirm");
  const cancelBtn = dialog.querySelector("#cpmsDialogCancel");
  const closeBtn = dialog.querySelector(".cpms-modal-close");
  const errEl = dialog.querySelector("#cpmsDialogError");

  function setError(msg) {
    if (!errEl) return;
    if (!msg) {
      errEl.style.display = "none";
      errEl.textContent = "";
    } else {
      errEl.textContent = msg;
      errEl.style.display = "block";
    }
  }

  function setBusy(busy, busyText = "Saving...") {
    isBusy = busy;
    if (confirmBtn) {
      confirmBtn.disabled = busy;
      confirmBtn.textContent = busy ? busyText : confirmLabel;
    }
    if (cancelBtn) cancelBtn.disabled = busy;
    if (closeBtn) closeBtn.disabled = busy;
  }

  function close(force = false) {
    if (closed || (isBusy && !force)) return;
    closed = true;
    document.removeEventListener("keydown", handleKeyDown);
    backdrop.remove();
    document.body.style.overflow = previousOverflow;
    if (activeCleanup === close) activeCleanup = null;
    if (previousFocus && document.contains(previousFocus)) {
      previousFocus.focus();
    }
  }

  activeCleanup = close;

  function getFocusable() {
    return Array.from(
      dialog.querySelectorAll('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')
    );
  }

  function handleKeyDown(e) {
    if (e.key === "Escape") {
      e.preventDefault();
      close(false);
      return;
    }
    if (e.key === "Tab") {
      const items = getFocusable();
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  }

  document.addEventListener("keydown", handleKeyDown);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) close(false);
  });
  closeBtn?.addEventListener("click", () => close(false));
  cancelBtn?.addEventListener("click", () => close(false));

  if (confirmBtn && typeof onConfirm === "function") {
    confirmBtn.addEventListener("click", async () => {
      if (isBusy) return;
      setError("");
      await onConfirm({
        dialog,
        setError,
        setBusy,
        close: () => close(true),
        isClosed: () => closed,
      });
    });
  }

  if (typeof onMount === "function") {
    onMount({ dialog, setError, setBusy, close: () => close(true) });
  }

  const firstInput = dialog.querySelector("input, select, textarea");
  if (firstInput instanceof HTMLElement) {
    firstInput.focus();
  } else if (confirmBtn instanceof HTMLElement) {
    confirmBtn.focus();
  }

  return { close: () => close(true) };
}
