import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api.js";

const Ctx = createContext(null);
export const useApp = () => useContext(Ctx);

export function AppProvider({ children }) {
  const [status, setStatus] = useState(null);
  const [stats, setStats] = useState({});
  const [settings, setSettings] = useState(null);
  const [offline, setOffline] = useState(false);
  const [toasts, setToasts] = useState([]);
  const [streamKey, setStreamKey] = useState(0); // bump to (re)open the MJPEG connection
  const lastState = useRef("stopped");

  const toast = useCallback((message, kind = "info") => {
    const id = Math.random().toString(36).slice(2);
    setToasts((t) => [...t.slice(-3), { id, message, kind }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), kind === "error" ? 7000 : 3500);
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const s = await api.status();
      setStatus(s);
      setOffline(false);
      return s;
    } catch {
      setOffline(true);
    }
  }, []);

  const refreshSettings = useCallback(async () => {
    try { setSettings(await api.getSettings()); } catch { /* model may still be loading */ }
  }, []);

  // Status: slow poll. Stats: fast poll while something is running.
  useEffect(() => {
    refreshStatus();
    const id = setInterval(refreshStatus, 1000);
    return () => clearInterval(id);
  }, [refreshStatus]);

  useEffect(() => {
    const id = setInterval(async () => {
      if (!["running", "starting"].includes(lastState.current) && lastState.current !== "ended") return;
      try { setStats(await api.stats()); } catch { /* ignore one missed tick */ }
    }, 250);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    lastState.current = status?.state ?? "stopped";
    if (status?.model_state === "ready" && !settings) refreshSettings();
  }, [status, settings, refreshSettings]);

  // Run an API call; show errors as toasts instead of failing silently.
  const act = useCallback(async (fn, okMessage) => {
    try {
      const result = await fn();
      if (okMessage) toast(okMessage, "ok");
      return result;
    } catch (e) {
      toast(e.message, "error");
      return undefined;
    } finally {
      refreshStatus();
    }
  }, [toast, refreshStatus]);

  const start = useCallback(async (body) => {
    const s = await act(() => api.start(body));
    if (s) { setStreamKey((k) => k + 1); setStats({}); setStatus(s); }
    return s;
  }, [act]);

  const stop = useCallback(() => act(() => api.stop()), [act]);

  const value = useMemo(() => ({
    status, stats, settings, setSettings, offline, toast, act, start, stop,
    refreshStatus, refreshSettings, streamKey,
    running: status?.state === "running" || status?.state === "starting",
  }), [status, stats, settings, offline, toast, act, start, stop, refreshStatus, refreshSettings, streamKey]);

  return (
    <Ctx.Provider value={value}>
      {children}
      <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2">
        {toasts.map((t) => (
          <div key={t.id}
            className={`pointer-events-auto rounded-md border px-3 py-2 text-sm shadow-lg backdrop-blur ${
              t.kind === "error" ? "border-alert/40 bg-[#2a1517]/95 text-[#ffb3b3]"
              : t.kind === "ok" ? "border-ok/30 bg-[#12241c]/95 text-[#b6efd2]"
              : "border-line bg-panel/95 text-fg"}`}>
            {t.message}
          </div>
        ))}
      </div>
    </Ctx.Provider>
  );
}
