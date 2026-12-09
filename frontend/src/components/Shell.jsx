import { Activity, BarChart3, Gauge, Image as ImageIcon, Radio, Settings, Shield, Film } from "lucide-react";
import { useApp } from "../store.jsx";

export const NAV = [
  { id: "overview", label: "Overview", icon: Gauge },
  { id: "live", label: "Live Detection", icon: Radio },
  { id: "video", label: "Video Analysis", icon: Film },
  { id: "image", label: "Image Detection", icon: ImageIcon },
  { id: "analytics", label: "Tracking Analytics", icon: BarChart3 },
  { id: "zones", label: "Restricted Zones", icon: Shield },
  { id: "settings", label: "Settings", icon: Settings },
];

export function Sidebar({ page, go }) {
  return (
    <aside className="flex w-16 shrink-0 flex-col border-r border-line bg-panel/60 lg:w-60">
      <div className="flex h-14 items-center gap-2.5 border-b border-line px-4">
        <svg viewBox="0 0 32 32" className="h-6 w-6 shrink-0" fill="none" stroke="#7cc4ff" strokeWidth="2">
          <path d="M6 11V6h5M26 11V6h-5M6 21v5h5M26 21v5h-5" /><circle cx="16" cy="16" r="3" fill="#7cc4ff" stroke="none" />
        </svg>
        <div className="hidden leading-tight lg:block">
          <div className="text-sm font-semibold">Sentinel</div>
          <div className="text-xs text-dim">Detection & tracking</div>
        </div>
      </div>
      <nav className="flex-1 space-y-0.5 p-2">
        {NAV.map(({ id, label, icon: Icon }) => (
          <button key={id} onClick={() => go(id)} title={label} aria-current={page === id ? "page" : undefined}
            className={`group flex w-full items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors ${
              page === id ? "bg-signal/12 text-signal shadow-[inset_2px_0_0_#7cc4ff]" : "text-dim hover:bg-raised hover:text-fg"}`}>
            <Icon className="h-[18px] w-[18px] shrink-0" strokeWidth={1.75} />
            <span className="hidden lg:inline">{label}</span>
          </button>
        ))}
      </nav>
    </aside>
  );
}

function Chip({ label, value, tone }) {
  const dot = tone === "ok" ? "bg-ok" : tone === "alert" ? "bg-alert" : tone === "amber" ? "bg-amber" : "bg-dim";
  return (
    <div className="flex items-center gap-2 whitespace-nowrap rounded-md border border-line bg-raised/50 px-2.5 py-1 text-xs">
      {tone ? <span className={`h-1.5 w-1.5 rounded-full ${dot}`} /> : null}
      <span className="text-dim">{label}</span><span className="font-medium">{value}</span>
    </div>
  );
}

export function StatusBar() {
  const { status, stats, offline, running } = useApp();
  const state = offline ? "Backend offline" : running ? "Running" : status?.state === "error" ? "Error" : "Stopped";
  const tone = offline || status?.state === "error" ? "alert" : running ? "ok" : undefined;
  const loading = status?.model_state === "loading" || (status && status.model_state === "idle");
  const device = loading ? "Loading model…" : status?.device ?? "–";
  return (
    <header className="flex h-14 shrink-0 items-center gap-2 overflow-x-auto border-b border-line bg-panel/60 px-4">
      <Chip label="Status" value={state} tone={tone} />
      <Chip label="Model" value={status?.model ?? "YOLO11n"} />
      <Chip label="Tracker" value={status?.tracker ?? "ByteTrack"} />
      <Chip label="Device" value={device} tone={status?.device === "GPU" ? "ok" : status?.device === "CPU" ? "amber" : undefined} />
      {status?.gpu_name ? <Chip label="GPU" value={status.gpu_name} /> : null}
      <div className="ml-auto" />
      <Chip label="FPS" value={running && stats?.fps != null ? stats.fps.toFixed(1) : "–"} />
      {status?.model_state === "error" ? (
        <Chip label="Model error" value={status.model_error?.slice(0, 60)} tone="alert" />
      ) : null}
    </header>
  );
}
