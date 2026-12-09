import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "../api.js";
import { useApp } from "../store.jsx";

// Interactive editing state shared by the Live page and the Zones page.
// The server is the source of truth: every edit is pushed to it immediately, so
// the processed video (which draws zones and the counting line itself) updates live.
const Ctx = createContext(null);
export const useEditor = () => useContext(Ctx);

export function EditorProvider({ children }) {
  const { status, act, toast } = useApp();
  const [mode, setMode] = useState("select");      // select | line | zone
  const [zones, setZonesLocal] = useState([]);
  const [draft, setDraft] = useState([]);          // polygon being drawn
  const [linePts, setLinePts] = useState([]);      // 0..1 points of a line being drawn
  const [line, setLine] = useState(null);
  const ready = status?.model_state === "ready";

  const reload = useCallback(async () => {
    try {
      const [z, l] = await Promise.all([api.getZones(), api.getLine()]);
      setZonesLocal(z.zones);
      setLine(l.line);
    } catch { /* model still loading */ }
  }, []);

  useEffect(() => { if (ready) reload(); }, [ready, reload]);

  const push = useCallback(async (next, save = false) => {
    setZonesLocal(next);
    const res = await act(() => api.setZones(next, save), save ? "Zones saved" : undefined);
    if (res) setZonesLocal(res.zones);
  }, [act]);

  const finishDraft = useCallback(async () => {
    if (draft.length < 3) { toast("A zone needs at least 3 points.", "error"); return; }
    const n = zones.length + 1;
    let id = `zone_${n}`;
    while (zones.some((z) => z.id === id)) id = `${id}_b`;
    const next = [...zones, { id, name: id, points: draft }];
    setDraft([]);
    await push(next);
  }, [draft, zones, push, toast]);

  const value = {
    mode, setMode: (m) => { setMode(m); setDraft([]); setLinePts([]); },
    zones, setZonesLocal, push, draft, setDraft, finishDraft,
    linePts, setLinePts, line,
    async commitLine(p1, p2) {
      const r = await act(() => api.setLine(p1, p2), "Counting line set");
      if (r) setLine(r.line);
      setLinePts([]);
      setMode("select");
    },
    async clearLine() {
      const r = await act(() => api.clearLine(), "Counting line removed");
      if (r) setLine(r.line);
    },
    async deleteZone(id) { await push(zones.filter((z) => z.id !== id)); },
    async clearZones() {
      const r = await act(() => api.clearZones(), "All zones cleared");
      if (r) setZonesLocal(r.zones);
    },
    async renameZone(id, name) { await push(zones.map((z) => (z.id === id ? { ...z, name } : z))); },
    reload,
  };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
