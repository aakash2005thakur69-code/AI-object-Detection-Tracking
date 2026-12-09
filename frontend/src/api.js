// Thin client for the FastAPI backend. Every call either returns JSON or throws
// an Error whose message is the backend's human-readable explanation.
async function request(path, { method = "GET", body, form } = {}) {
  const init = { method, headers: {} };
  if (form) init.body = form;
  else if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(`/api${path}`, init);
  } catch {
    throw new Error("Cannot reach the backend. Is it running on port 8000?");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => d.msg).join("; ")
      : data.detail;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return data;
}

export const api = {
  status: () => request("/status"),
  stats: () => request("/stats"),
  start: (body) => request("/start", { method: "POST", body }),
  stop: () => request("/stop", { method: "POST" }),
  reset: () => request("/reset", { method: "POST" }),
  upload: (kind, file) => {
    const form = new FormData();
    form.append("kind", kind);
    form.append("file", file);
    return request("/upload", { method: "POST", form });
  },
  detectImage: (file) => request("/image/detect", { method: "POST", body: { file } }),
  selectTarget: (x, y) => request("/target/select", { method: "POST", body: { x, y } }),
  selectTargetId: (track_id) => request("/target/select-id", { method: "POST", body: { track_id } }),
  clearTarget: () => request("/target", { method: "DELETE" }),
  getLine: () => request("/line"),
  setLine: (p1, p2) => request("/line", { method: "PUT", body: { p1, p2 } }),
  clearLine: () => request("/line", { method: "DELETE" }),
  getZones: () => request("/zones"),
  setZones: (zones, save = false) => request("/zones", { method: "PUT", body: { zones, save } }),
  saveZones: () => request("/zones/save", { method: "POST" }),
  clearZones: () => request("/zones", { method: "DELETE" }),
  getSettings: () => request("/settings"),
  updateSettings: (body) => request("/settings", { method: "PATCH", body }),
  screenshot: () => request("/screenshot", { method: "POST" }),
  events: () => request("/events?limit=40"),
  outputs: () => request("/outputs"),
};

export const outputUrl = (path, download = false) =>
  `/api/outputs/${path}${download ? "?download=true" : ""}`;
