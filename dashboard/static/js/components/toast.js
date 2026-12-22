/** Accessible live-region toast notifications. */

export function announceToast(message, type = "info") {
  const region = document.getElementById("toastRegion");
  if (!region) return;
  const item = document.createElement("div");
  item.className = `toast ${type}`;
  item.setAttribute("role", type === "error" ? "alert" : "status");
  item.textContent = message;
  region.appendChild(item);
  window.setTimeout(() => {
    item.remove();
  }, 4500);
}
