import { useState } from "react";
import { Camera, Crosshair, Eraser, Link2, Lock, MousePointer2, Pentagon, RotateCcw, Save, Spline, Square, Play, Unlock, Unplug, Webcam } from "lucide-react";
import { api } from "../api.js";
import { useApp } from "../store.jsx";
import { useEditor } from "./editor.jsx";
import { DropZone, Stat, Toggle } from "./ui.jsx";

export function AnalyticsPanel() {
  const { stats, running, status } = useApp();
  const live = running || status?.state === "ended";
  const v = (k, d = 0) => (live && stats?.[k] != null ? (typeof stats[k] === "number" && !Number.isInteger(stats[k]) ? stats[k].toFixed(d || 1) : stats[k]) : "–");
  const target = live && stats?.target_id != null ? `#${stats.target_id}` : "None";
  return (
    <div className="card p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="card-title">Tracking analytics</h3>
        {live && stats?.target_status === "lost" ? <span className="text-xs text-amber">Target lost</span> : null}
      </div>
      <div className="grid grid-cols-2 gap-2">
        <Stat label="Objects detected" value={v("objects")} />
        <Stat label="Active track IDs" value={v("active_ids")} />
        <Stat label="People" value={v("people")} />
        <Stat label="Selected target" value={live ? target : "–"} tone={stats?.target_status === "lost" ? "amber" : undefined} />
        <Stat label="Entries" value={v("entry")} />
        <Stat label="Exits" value={v("exit")} />
        <Stat label="FPS" value={v("fps", 1)} />
        <Stat label="Inference" value={live && stats?.inference_ms != null ? `${stats.inference_ms.toFixed(1)} ms` : "–"} />
      </div>
    </div>
  );
}

export function ControlsPanel() {
  const { stats, running, act, settings, setSettings } = useApp();
  const ed = useEditor();
  const modes = [
    { id: "select", label: "Select person", icon: MousePointer2 },
    { id: "line", label: "Counting line", icon: Spline },
    { id: "zone", label: "Draw zone", icon: Pentagon },
  ];
  const hint = {
    select: "Click a person in the video to lock onto them.",
    line: ed.linePts.length ? "Click the second point of the line." : "Click two points on the video to place the line.",
    zone: ed.draft.length ? "Keep clicking to add corners. Click the first point or press Finish zone." : "Click on the video to start a zone.",
  }[ed.mode];
  const setTrails = async (on) => {
    const s = await act(() => api.updateSettings({ trails_enabled: on }));
    if (s) setSettings(s);
  };
  return (
    <div className="card space-y-4 p-4">
      <h3 className="card-title">Controls</h3>
      <div className="grid grid-cols-3 gap-1.5">
        {modes.map(({ id, label, icon: Icon }) => (
          <button key={id} onClick={() => ed.setMode(id)} aria-pressed={ed.mode === id}
            className={`btn flex-col gap-1 px-1 py-2 text-xs ${ed.mode === id ? "btn-on" : ""}`}>
            <Icon className="h-4 w-4" strokeWidth={1.75} />{label}
          </button>
        ))}
      </div>
      <p className="text-xs text-dim">{hint}</p>

      {ed.mode === "zone" ? (
        <div className="grid grid-cols-2 gap-1.5">
          <button className="btn btn-primary" disabled={ed.draft.length < 3} onClick={ed.finishDraft}>Finish zone</button>
          <button className="btn" disabled={!ed.draft.length} onClick={() => ed.setDraft(ed.draft.slice(0, -1))}>Undo point</button>
        </div>
      ) : null}

      <div className="grid grid-cols-2 gap-1.5">
        <button className="btn" disabled={!running || stats?.target_id == null} onClick={() => act(() => api.clearTarget())}>
          <Unlock className="h-4 w-4" />Unlock target</button>
        <button className="btn" disabled={ed.line == null} onClick={ed.clearLine}><Eraser className="h-4 w-4" />Clear line</button>
        <button className="btn" onClick={() => act(() => api.saveZones(), "Zones saved to disk")}><Save className="h-4 w-4" />Save zones</button>
        <button className="btn" disabled={!ed.zones.length} onClick={ed.clearZones}><Eraser className="h-4 w-4" />Clear zones</button>
        <button className="btn" onClick={() => act(() => api.reset(), "Statistics reset")}><RotateCcw className="h-4 w-4" />Reset stats</button>
        <button className="btn" disabled={!running && !(stats?.processed_frames > 0)} onClick={() => act(() => api.screenshot(), "Screenshot saved")}>
          <Camera className="h-4 w-4" />Screenshot</button>
      </div>
      {settings ? <Toggle label="Motion trails" checked={settings.trails_enabled} onChange={setTrails} /> : null}
    </div>
  );
}

export function VideoControls({ compact }) {
  const { status, running, start, stop, act, toast } = useApp();
  const [file, setFile] = useState(null);
  const [uploaded, setUploaded] = useState(null);
  const [busy, setBusy] = useState(false);
  const [save, setSave] = useState(false);

  const pick = async (f) => {
    setFile(f); setUploaded(null); setBusy(true);
    const r = await act(() => api.upload("video", f));
    setBusy(false);
    if (r) setUploaded(r.file);
  };
  const [done, total] = status?.video_progress ?? [0, 0];
  const isVideo = status?.source?.kind === "video";
  return (
    <div className="space-y-3">
      <DropZone accept="video/*,.mkv,.avi,.mov,.mp4,.webm" onFile={pick} file={file} busy={busy} label="Upload a video to analyse" />
      <Toggle label="Save annotated video" checked={save} onChange={setSave} disabled={running} />
      <div className="grid grid-cols-2 gap-2">
        <button className="btn btn-primary" disabled={!uploaded || running}
          onClick={() => start({ source: "video", file: uploaded, save_output: save })}><Play className="h-4 w-4" />Start processing</button>
        <button className="btn btn-danger" disabled={!running || !isVideo} onClick={stop}><Square className="h-4 w-4" />Stop</button>
      </div>
      {isVideo && total > 0 ? (
        <div>
          <div className="h-1.5 overflow-hidden rounded-full bg-raised">
            <div className="h-full bg-signal transition-all" style={{ width: `${Math.min(100, (done / total) * 100)}%` }} />
          </div>
          <div className="mt-1 text-xs text-dim">{done} / {total} frames</div>
        </div>
      ) : null}
      {!compact && status?.last_output?.startsWith("videos/") ? (
        <a className="btn" href={`/api/outputs/${status.last_output}?download=true`}>Download annotated video</a>
      ) : null}
    </div>
  );
}

export function SourcePanel({ go }) {
  const { status, running, start, stop } = useApp();
  const [tab, setTab] = useState("webcam");
  const [index, setIndex] = useState(0);
  const [url, setUrl] = useState("");
  const [save, setSave] = useState(false);
  const tabs = [["webcam", "Webcam"], ["phone", "Phone camera"], ["video", "Video"], ["image", "Image"]];
  const cam = status?.camera;
  const isPhone = status?.source?.kind === "ip_camera";
  const connState = !isPhone ? "Not connected" : cam?.state === "streaming" ? "Connected" : cam?.state === "reconnecting" ? `Reconnecting (${cam.reconnect_attempt})` : running ? "Connecting…" : "Not connected";

  return (
    <div className="card p-4">
      <h3 className="card-title mb-3">Input source</h3>
      <div role="tablist" className="mb-4 grid grid-cols-4 gap-1 rounded-md bg-raised p-1 text-xs">
        {tabs.map(([id, label]) => (
          <button key={id} role="tab" aria-selected={tab === id} onClick={() => setTab(id)}
            className={`rounded px-1 py-1.5 transition-colors ${tab === id ? "bg-panel text-fg shadow-inset1" : "text-dim hover:text-fg"}`}>{label}</button>
        ))}
      </div>

      {tab === "webcam" ? (
        <div className="space-y-3">
          <label className="block text-sm">Camera index
            <input type="number" min="0" className="field mt-1" value={index} disabled={running}
              onChange={(e) => setIndex(Math.max(0, parseInt(e.target.value || "0", 10)))} /></label>
          <Toggle label="Save annotated video" checked={save} onChange={setSave} disabled={running} />
          <div className="grid grid-cols-2 gap-2">
            <button className="btn btn-primary" disabled={running} onClick={() => start({ source: "webcam", webcam_index: index, save_output: save })}>
              <Webcam className="h-4 w-4" />Start</button>
            <button className="btn btn-danger" disabled={!running} onClick={stop}><Square className="h-4 w-4" />Stop</button>
          </div>
        </div>
      ) : null}

      {tab === "phone" ? (
        <div className="space-y-3">
          <label className="block text-sm">Stream URL
            <input className="field mt-1" placeholder="http://192.168.1.25:8080/video" value={url} disabled={running}
              onChange={(e) => setUrl(e.target.value)} spellCheck={false} /></label>
          <p className="text-xs text-dim">HTTP/MJPEG or RTSP, exactly as your camera app shows it. Phone and laptop must be on the same Wi-Fi.</p>
          <div className="flex items-center gap-2 text-xs">
            <span className={`h-1.5 w-1.5 rounded-full ${connState === "Connected" ? "bg-ok" : connState.startsWith("Reconn") ? "bg-amber" : "bg-dim"}`} />
            {connState}
          </div>
          <div className="grid grid-cols-2 gap-2">
            <button className="btn btn-primary" disabled={running || !url.trim()} onClick={() => start({ source: "ip_camera", url, save_output: save })}>
              <Link2 className="h-4 w-4" />{status?.state === "starting" ? "Connecting…" : "Connect"}</button>
            <button className="btn btn-danger" disabled={!running || !isPhone} onClick={stop}><Unplug className="h-4 w-4" />Disconnect</button>
          </div>
          <Toggle label="Save annotated video" checked={save} onChange={setSave} disabled={running} />
        </div>
      ) : null}

      {tab === "video" ? <VideoControls compact /> : null}

      {tab === "image" ? (
        <div className="space-y-3 text-sm text-dim">
          <p>Single images are analysed on their own page, where the annotated result can be compared and downloaded.</p>
          <button className="btn btn-primary w-full" onClick={() => go("image")}><Crosshair className="h-4 w-4" />Open image detection</button>
        </div>
      ) : null}
    </div>
  );
}
