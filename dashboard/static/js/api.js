/** Centralized same-origin API client with CSRF and HTTP error normalization. */

export class ApiError extends Error {
  constructor(message, { status = 0, retryAfter = null, isNetwork = false, isAborted = false } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfter = retryAfter;
    this.isNetwork = isNetwork;
    this.isAborted = isAborted;
  }
}

let csrfProvider = () => null;

export function setCsrfProvider(fn) {
  csrfProvider = typeof fn === "function" ? fn : () => null;
}

export async function apiRequest(path, { method = "GET", body = undefined, signal = undefined, redirectOn401 = true } = {}) {
  const upperMethod = method.toUpperCase();
  const isMutation = upperMethod !== "GET" && upperMethod !== "HEAD" && upperMethod !== "OPTIONS";

  const headers = {};
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (isMutation) {
    const csrf = csrfProvider();
    if (csrf) {
      headers["X-CSRF-Token"] = csrf;
    }
  }

  let response;
  try {
    response = await fetch(path, {
      method: upperMethod,
      credentials: "same-origin",
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw new ApiError("Request cancelled", { isAborted: true });
    }
    throw new ApiError(err?.message || "Network connection failed", { isNetwork: true });
  }

  if (response.status === 401) {
    if (redirectOn401) {
      window.location.assign("/login");
    }
    throw new ApiError("Authentication required", { status: 401 });
  }

  let parsed = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    try {
      parsed = await response.json();
    } catch {
      if (response.ok) {
        throw new ApiError("Invalid JSON response from server", { status: response.status });
      }
    }
  }

  if (!response.ok) {
    const retryAfter = response.headers.get("retry-after");
    let detail = parsed?.detail;
    if (Array.isArray(detail)) {
      detail = detail.map(d => d.msg || JSON.stringify(d)).join("; ");
    }
    if (response.status === 429) {
      const waitMsg = retryAfter ? ` Retry after ${retryAfter}s.` : "";
      throw new ApiError(detail || `Rate limit exceeded.${waitMsg}`, { status: 429, retryAfter });
    }
    throw new ApiError(detail || `HTTP ${response.status}`, { status: response.status, retryAfter });
  }

  return parsed;
}
