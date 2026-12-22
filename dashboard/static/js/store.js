/** Centralized in-memory application state and organization-switch race guard. */

const initialState = {
  user: null,
  activeOrganization: null,
  currentRole: null,
  memberships: [],
  csrfToken: null,
  route: { name: "overview", param: null },
  fleet: [],
  fleetSummary: null,
  activeMachineId: null,
  historyFilterMachine: null,
  pendingCompatFilter: null,
  pendingPredictionTarget: null,
  apiConnected: false,
  loading: false,
  error: null,
  activeOrgToken: 0,
};

const state = { ...initialState };
const listeners = new Set();
let activeAbortController = null;

export function getState() {
  return state;
}

export function setState(patch) {
  Object.assign(state, patch);
  listeners.forEach(fn => fn(state));
}

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function canWrite() {
  return state.currentRole === "ADMIN" || state.currentRole === "ENGINEER";
}

export function isAdmin() {
  return state.currentRole === "ADMIN";
}

export function nextRequestSignal() {
  if (!activeAbortController || activeAbortController.signal.aborted) {
    activeAbortController = new AbortController();
  }
  return activeAbortController.signal;
}

export function beginOrgSwitch() {
  if (activeAbortController) {
    activeAbortController.abort();
  }
  activeAbortController = new AbortController();
  const nextToken = state.activeOrgToken + 1;
  setState({
    activeOrgToken: nextToken,
    fleet: [],
    fleetSummary: null,
    activeMachineId: null,
    historyFilterMachine: null,
    pendingCompatFilter: null,
    pendingPredictionTarget: null,
    error: null,
  });
  return { orgToken: nextToken, signal: activeAbortController.signal };
}

export function currentOrgToken() {
  return state.activeOrgToken;
}
