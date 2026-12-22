/** Reusable server-side pagination bar. */

export function renderPagination(container, { page, pageSize, total, onPageChange, onPageSizeChange }) {
  if (!container) return;
  const totalPages = Math.max(1, Math.ceil((total || 0) / pageSize));
  const start = total === 0 ? 0 : (page - 1) * pageSize + 1;
  const end = Math.min(total, page * pageSize);

  container.innerHTML = `
    <div class="pagination-bar">
      <span class="pagination-info">
        ${total === 0 ? "0 results" : `Showing ${start}–${end} of ${total} (Page ${page} of ${totalPages})`}
      </span>
      <div class="pagination-controls">
        <label class="pagination-size-label">
          <span>Rows</span>
          <select class="pagination-size" aria-label="Rows per page">
            ${[10, 25, 50, 100].map(sz => `<option value="${sz}" ${sz === pageSize ? "selected" : ""}>${sz}</option>`).join("")}
          </select>
        </label>
        <button type="button" class="btn btn-secondary pagination-prev" ${page <= 1 ? "disabled" : ""}>Previous</button>
        <button type="button" class="btn btn-secondary pagination-next" ${page >= totalPages ? "disabled" : ""}>Next</button>
      </div>
    </div>
  `;

  container.querySelector(".pagination-prev")?.addEventListener("click", () => {
    if (page > 1) onPageChange(page - 1);
  });
  container.querySelector(".pagination-next")?.addEventListener("click", () => {
    if (page < totalPages) onPageChange(page + 1);
  });
  container.querySelector(".pagination-size")?.addEventListener("change", (e) => {
    const nextSize = Number(e.target.value);
    if (Number.isFinite(nextSize) && nextSize > 0) {
      onPageSizeChange(nextSize);
    }
  });
}
