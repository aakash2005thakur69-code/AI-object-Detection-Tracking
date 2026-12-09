import { useEffect, useState } from "react";
import { Download, ImageIcon, Lock, Trash2 } from "lucide-react";
import { api, outputUrl } from "../api.js";
import { useApp } from "../store.jsx";
import LiveStage from "../components/LiveStage.jsx";
import { AnalyticsPanel, ControlsPanel, SourcePanel, VideoControls } from "../components/panels.jsx";
import { useEditor } from "../components/editor.jsx";
import { DropZone, Empty, Slider, Stat, Toggle } from "../components/ui.jsx";

const Title = ({ children, sub }) => (
  <div className="mb-5"><h1 className="text-xl font-semibold">{children}</h1>
    {sub ? <p className="mt-1 max-w-2xl text-sm text-dim">{sub}</p> : null}</div>
);

// ---------------------------------------------------------------- Live
export function LivePage({ go }) {
  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
      <div><LiveStage className="w-full" /></div>
      <div className="space-y-4"><SourcePanel go={go} /><AnalyticsPanel /><ControlsPanel /></div>
    </div>
  );
}

// ---------------------------------------------------------------- Overview
export function OverviewPage({ go }) {
  const { status, stats, running } = useApp();
  const [events, setEvents] = useState([]);
  useEffect(() => {
    if (status?.model_state !== "ready") return;
    const load = () => api.events().then(setEvents).catch(() => {});
    load(); const id = setInterval(load, 2000); return () => clearInterval(id);
  }, [status?.model_state]);
  return (
    <div className="space-y-4">
      <Title sub="Everything below is read live from the Python detection pipeline.">Overview</Title>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <div className="space-y-3">
          <LiveStage className="w-full" />
          {!running ? <button className="btn btn-primary" onClick={() => go("live")}>Open live detection</button> : null}
        </div>
        <div className="space-y-4"><AnalyticsPanel />
          <div className="card p-4">
            <h3 className="card-title mb-2">Recent events</h3>
            {events.length === 0 ? <p className="text-sm text-dim">Target, line and zone events appear here.</p> : (
              <ul className="max-h-56 space-y-1 overflow-auto text-sm">
                {events.slice(0, 12).map((e, i) => (
                  <li key={i} className="flex justify-between gap-3 border-b border-line/60 py-1">
                    <span>{e.type.replaceAll("_", " ")}{e.track_id != null ? ` · ID ${e.track_id}` : ""}{e.zone_id ? ` · ${e.zone_id}` : ""}</span>
                    <span className="text-dim">{new Date(e.timestamp * 1000).toLocaleTimeString()}</span></li>))}
              </ul>)}
          </div>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- Video
export function VideoPage() {
  const { status } = useApp();
  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
      <div className="space-y-3">
        <Title sub="Upload a clip; the real pipeline processes it frame by frame and you watch the annotated result.">Video analysis</Title>
        <LiveStage className="w-full" />
        {status?.state === "ended" && status?.source?.kind === "video" ? (
          <div className="card px-4 py-3 text-sm">Processing finished.
            {status.last_output ? " Your annotated video is ready to download on the right." : " Turn on “Save annotated video” before starting if you want a file."}</div>) : null}
      </div>
      <div className="space-y-4"><div className="card p-4"><h3 className="card-title mb-3">Video file</h3><VideoControls /></div><AnalyticsPanel /></div>
    </div>
  );
}

// ---------------------------------------------------------------- Image
export function ImagePage() {
  const { act, running } = useApp();
  const [file, setFile] = useState(null);
  const [uploaded, setUploaded] = useState(null);
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState(null);
  const [preview, setPreview] = useState(null);
  const pick = async (f) => {
    setFile(f); setRes(null); setUploaded(null); setPreview(URL.createObjectURL(f)); setBusy(true);
    const r = await act(() => api.upload("image", f));
    setBusy(false); if (r) setUploaded(r.file);
  };
  const run = async () => { setBusy(true); const r = await act(() => api.detectImage(uploaded)); setBusy(false); if (r) setRes(r); };
  return (
    <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)]">
      <div className="space-y-4">
        <Title sub="One-shot detection on a single picture (no tracking IDs: there is no motion to track).">Image detection</Title>
        <DropZone accept="image/*" onFile={pick} file={file} busy={busy} label="Upload an image" />
        <button className="btn btn-primary w-full" disabled={!uploaded || busy || running} onClick={run}>Run detection</button>
        {running ? <p className="text-xs text-amber">Stop the running source first — only one pipeline job runs at a time.</p> : null}
        {res ? (<div className="card space-y-3 p-4">
          <div className="grid grid-cols-2 gap-2"><Stat label="Objects" value={res.objects} /><Stat label="Inference" value={`${res.inference_ms.toFixed(1)} ms`} /></div>
          <ul className="max-h-48 space-y-1 overflow-auto text-sm">
            {res.detections.map((d, i) => <li key={i} className="flex justify-between border-b border-line/60 py-1"><span>{d.cls}</span><span className="text-dim">{(d.conf * 100).toFixed(0)}%</span></li>)}
          </ul>
          <a className="btn w-full" href={outputUrl(res.output, true)}><Download className="h-4 w-4" />Download annotated image</a>
        </div>) : null}
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <figure className="card overflow-hidden"><figcaption className="border-b border-line px-3 py-2 text-sm text-dim">Original</figcaption>
          {preview ? <img src={preview} alt="Original" className="w-full" /> : <Empty icon={ImageIcon} title="No image yet">Choose an image to begin.</Empty>}</figure>
        <figure className="card overflow-hidden"><figcaption className="border-b border-line px-3 py-2 text-sm text-dim">Detected</figcaption>
          {res ? <img src={outputUrl(res.output)} alt="Annotated result" className="w-full" /> : <Empty title="Result appears here">Run detection to see boxes, labels and confidence.</Empty>}</figure>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- Analytics
export function AnalyticsPage() {
  const { stats, running, act, status } = useApp();
  const live = running || status?.state === "ended";
  const classes = Object.entries(stats?.by_class ?? {}).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...classes.map(([, n]) => n));
  const tracks = stats?.tracks ?? [];
  const zones = Object.entries(stats?.zones ?? {});
  return (
    <div className="space-y-4">
      <Title sub="Live numbers from the tracker, counter and zone modules.">Tracking analytics</Title>
      <div className="grid gap-4 lg:grid-cols-2"><AnalyticsPanel />
        <div className="card p-4"><h3 className="card-title mb-3">Objects by class</h3>
          {!live || classes.length === 0 ? <p className="text-sm text-dim">Nothing detected yet.</p> :
            <ul className="space-y-2">{classes.map(([c, n]) => (<li key={c} className="text-sm"><div className="mb-1 flex justify-between"><span>{c}</span><span className="text-dim">{n}</span></div>
              <div className="h-1.5 rounded-full bg-raised"><div className="h-full rounded-full bg-signal" style={{ width: `${(n / max) * 100}%` }} /></div></li>))}</ul>}
        </div></div>
      <div className="card overflow-hidden"><div className="border-b border-line px-4 py-3"><h3 className="card-title">Active tracks</h3></div>
        {!live || tracks.length === 0 ? <Empty title="No active tracks">Start a source to see tracked objects.</Empty> : (
          <table className="w-full text-sm"><thead className="text-left text-dim"><tr><th className="px-4 py-2 font-normal">ID</th><th className="font-normal">Class</th><th className="font-normal">Confidence</th><th /></tr></thead>
            <tbody>{tracks.map((t, i) => (<tr key={i} className="border-t border-line/60 hover:bg-raised/50"><td className="px-4 py-2">{t.id ?? "–"}</td><td>{t.cls}</td><td>{(t.conf * 100).toFixed(0)}%</td>
              <td className="pr-4 text-right">{t.cls === "person" && t.id != null ? (
                <button className={`btn px-2 py-1 text-xs ${stats.target_id === t.id ? "btn-on" : ""}`} onClick={() => act(() => api.selectTargetId(t.id))}><Lock className="h-3.5 w-3.5" />{stats.target_id === t.id ? "Locked" : "Lock"}</button>) : null}</td></tr>))}</tbody></table>)}
      </div>
      <div className="card p-4"><h3 className="card-title mb-3">Zone occupancy</h3>
        {zones.length === 0 ? <p className="text-sm text-dim">No zones defined. Draw one on the Restricted Zones page.</p> :
          <div className="grid gap-2 sm:grid-cols-3">{zones.map(([id, z]) => <Stat key={id} label={id} value={z.occupancy} tone={z.alert ? "alert" : undefined} hint={`${z.total_entries} entries total`} />)}</div>}</div>
    </div>
  );
}

// ---------------------------------------------------------------- Zones
export function ZonesPage({ go }) {
  const ed = useEditor();
  const { running, act } = useApp();
  useEffect(() => { ed.setMode("zone"); return () => ed.setMode("select"); /* eslint-disable-next-line */ }, []);
  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
      <div className="space-y-3"><Title sub="Click the video to place corners; click the first point to close the zone. Drag handles to reshape, right-click a handle to remove it.">Restricted zones</Title>
        <LiveStage className="w-full" />
        {!running ? <p className="text-sm text-dim">Start a source on <button className="text-signal underline" onClick={() => go("live")}>Live Detection</button> to draw on the real video.</p> : null}</div>
      <div className="space-y-4">
        <div className="card p-4"><div className="mb-3 flex items-center justify-between"><h3 className="card-title">Zones</h3>
          <div className="flex gap-1.5"><button className="btn px-2 py-1 text-xs" onClick={() => ed.push(ed.zones, true)} disabled={!ed.zones.length}>Save</button>
            <button className="btn px-2 py-1 text-xs" onClick={ed.clearZones} disabled={!ed.zones.length}>Clear</button></div></div>
          {ed.zones.length === 0 ? <p className="text-sm text-dim">No zones yet.</p> : (
            <ul className="space-y-2">{ed.zones.map((z) => (<li key={z.id} className="flex items-center gap-2">
              <input className="field py-1.5" defaultValue={z.name} onBlur={(e) => e.target.value !== z.name && ed.renameZone(z.id, e.target.value)} aria-label={`Name of ${z.id}`} />
              <span className="text-xs text-dim">{z.points.length} pts</span>
              <button className="btn px-2 py-1.5" onClick={() => ed.deleteZone(z.id)} aria-label={`Delete ${z.name}`}><Trash2 className="h-4 w-4" /></button></li>))}</ul>)}
        </div>
        <div className="card space-y-3 p-4"><h3 className="card-title">Entry / exit line</h3>
          <p className="text-sm text-dim">{ed.line ? `Line from (${ed.line.point1.join(", ")}) to (${ed.line.point2.join(", ")}). Left→right counts as entry.` : "No line set."}</p>
          <div className="grid grid-cols-2 gap-2"><button className="btn" onClick={() => ed.setMode("line")}>Draw line</button>
            <button className="btn" disabled={!ed.line} onClick={ed.clearLine}>Remove line</button></div>
          <button className="btn w-full" onClick={() => act(() => api.reset(), "Counts reset")}>Reset counts</button></div>
        <ControlsPanel />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- Settings
export function SettingsPage() {
  const { settings, setSettings, act, status } = useApp();
  const [local, setLocal] = useState(null);
  useEffect(() => { if (settings) setLocal(settings); }, [settings]);
  if (status?.model_state === "error") return <Empty title="The model failed to load">{status.model_error}</Empty>;
  if (!local) return <Empty title="Loading settings">Waiting for the detection model to finish loading…</Empty>;
  const apply = async (patch) => { setLocal({ ...local, ...patch }); const s = await act(() => api.updateSettings(patch)); if (s) setSettings(s); };
  const toggleClass = (c) => { const cur = local.class_filter; apply({ class_filter: cur.includes(c) ? cur.filter((x) => x !== c) : [...cur, c] }); };
  return (
    <div className="max-w-3xl space-y-4">
      <Title sub="Changes apply to the running pipeline immediately. Persistent defaults stay in configs/config.yaml.">Settings</Title>
      <div className="card space-y-5 p-5"><h3 className="card-title">Detection</h3>
        <Slider label="Confidence threshold" min={0.05} max={0.95} step={0.05} value={local.confidence} format={(v) => v.toFixed(2)} onChange={(v) => setLocal({ ...local, confidence: v })} />
        <button className="btn w-fit" onClick={() => apply({ confidence: local.confidence })}>Apply confidence</button>
        <Slider label="NMS IoU threshold" min={0.1} max={0.95} step={0.05} value={local.iou} format={(v) => v.toFixed(2)} onChange={(v) => setLocal({ ...local, iou: v })} />
        <button className="btn w-fit" onClick={() => apply({ iou: local.iou })}>Apply IoU</button>
        <Toggle label="ByteTrack tracking (off = plain detection)" checked={local.tracking_enabled} onChange={(v) => apply({ tracking_enabled: v })} />
      </div>
      <div className="card space-y-4 p-5"><h3 className="card-title">Display</h3>
        <Toggle label="Motion trails" checked={local.trails_enabled} onChange={(v) => apply({ trails_enabled: v })} />
        <Toggle label="Tracking IDs" checked={local.show_tracking_id} onChange={(v) => apply({ show_tracking_id: v })} />
        <Toggle label="Class names" checked={local.show_class_name} onChange={(v) => apply({ show_class_name: v })} />
        <Toggle label="Confidence scores" checked={local.show_confidence} onChange={(v) => apply({ show_confidence: v })} />
        <Toggle label="Desktop-style HUD text on video" checked={local.show_hud} onChange={(v) => apply({ show_hud: v })} />
      </div>
      <div className="card p-5"><h3 className="card-title mb-1">Classes to detect</h3>
        <p className="mb-3 text-sm text-dim">{local.class_filter.length ? `Only: ${local.class_filter.join(", ")}` : "All 80 classes (none selected)."}</p>
        <div className="flex max-h-56 flex-wrap gap-1.5 overflow-auto">{local.classes.map((c) => (
          <button key={c} onClick={() => toggleClass(c)} aria-pressed={local.class_filter.includes(c)}
            className={`rounded-full border px-2.5 py-1 text-xs ${local.class_filter.includes(c) ? "border-signal/60 bg-signal/20 text-signal" : "border-line text-dim hover:text-fg"}`}>{c}</button>))}</div>
      </div>
    </div>
  );
}
