import { useRef, useState } from "react";
import { Video } from "lucide-react";
import { api } from "../api.js";
import { useApp } from "../store.jsx";
import { useEditor } from "./editor.jsx";

const COLORS = { zone: "#f2a93b", line: "#7cc4ff" };

// The processed MJPEG feed from the Python pipeline, with an SVG overlay in *frame
// pixel* coordinates (viewBox = frame size) used for clicking people and drawing.
export default function LiveStage({ className = "" }) {
  const { status, stats, streamKey, running, act } = useApp();
  const ed = useEditor();
  const svgRef = useRef(null);
  const [hover, setHover] = useState(null);
  const [cursor, setCursor] = useState(null);
  const [drag, setDrag] = useState(null); // {zoneIdx, ptIdx}

  const [fw, fh] = status?.frame_size?.[0] ? status.frame_size : [1280, 720];
  const hasFeed = streamKey > 0 || running || status?.state === "ended" || status?.state === "error";
  const hasFrame = (stats?.processed_frames ?? 0) > 0 || status?.frame_size?.[0] > 0;

  const toFrame = (e) => {
    const r = svgRef.current.getBoundingClientRect();
    return [Math.round(((e.clientX - r.left) / r.width) * fw), Math.round(((e.clientY - r.top) / r.height) * fh)];
  };
  const r = Math.max(fw, fh) / 120; // handle radius scales with frame size

  const onClick = async (e) => {
    if (drag) return;
    const [x, y] = toFrame(e);
    if (ed.mode === "select") {
      if (!running) return;
      await act(() => api.selectTarget(x, y));
    } else if (ed.mode === "line") {
      if (ed.linePts.length === 0) ed.setLinePts([[x, y]]);
      else await ed.commitLine(ed.linePts[0], [x, y]);
    } else if (ed.mode === "zone") {
      const first = ed.draft[0];
      if (first && ed.draft.length >= 3 && Math.hypot(first[0] - x, first[1] - y) < r * 2) await ed.finishDraft();
      else ed.setDraft([...ed.draft, [x, y]]);
    }
  };

  const onMove = (e) => {
    const p = toFrame(e);
    setCursor(p);
    if (drag) {
      const next = ed.zones.map((z, zi) => zi !== drag.zoneIdx ? z
        : { ...z, points: z.points.map((pt, pi) => (pi === drag.ptIdx ? p : pt)) });
      ed.setZonesLocal(next);
    }
    if (ed.mode === "select") {
      const hit = (stats?.tracks ?? []).find((t) => t.cls === "person" && t.id != null
        && p[0] >= t.bbox[0] && p[0] <= t.bbox[2] && p[1] >= t.bbox[1] && p[1] <= t.bbox[3]);
      setHover(hit?.id ?? null);
    }
  };

  const endDrag = async () => {
    if (!drag) return;
    setDrag(null);
    await ed.push(ed.zones);
  };

  const cursorClass = ed.mode === "select" ? (hover != null ? "cursor-pointer" : "cursor-default") : "cursor-crosshair";
  const label = status?.source?.label;

  return (
    <div className={`relative overflow-hidden rounded-lg border border-line bg-black ${className}`}
      style={{ aspectRatio: `${fw} / ${fh}` }}>
      {hasFeed ? (
        <img src={`/api/stream?k=${streamKey}`} alt="Processed video feed"
          className="absolute inset-0 h-full w-full select-none object-fill" draggable={false} />
      ) : (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-dim">
          <Video className="h-9 w-9" strokeWidth={1.25} />
          <div className="text-sm">No source running</div>
          <div className="text-xs">Choose a source and press Start.</div>
        </div>
      )}

      {/* viewfinder corners */}
      {[["left-3 top-3", "border-l border-t"], ["right-3 top-3", "border-r border-t"],
        ["left-3 bottom-3", "border-l border-b"], ["right-3 bottom-3", "border-r border-b"]].map(([pos, b]) => (
        <span key={pos} className={`pointer-events-none absolute h-5 w-5 border-signal/70 ${pos} ${b}`} />
      ))}

      {/* state pill */}
      <div className="pointer-events-none absolute left-9 top-3 flex items-center gap-2 rounded-full border border-line bg-black/60 px-2.5 py-1 text-xs backdrop-blur">
        <span className={`h-1.5 w-1.5 rounded-full ${running ? "animate-pulse bg-ok" : status?.state === "error" ? "bg-alert" : "bg-dim"}`} />
        {running ? (label ?? "Live") : status?.state === "ended" ? "Finished" : status?.state === "error" ? "Error" : "Idle"}
      </div>

      {status?.state === "error" && status.error ? (
        <div className="absolute inset-x-6 bottom-6 rounded-md border border-alert/40 bg-[#2a1517]/90 px-3 py-2 text-sm text-[#ffb3b3]">
          {status.error}
        </div>
      ) : null}
      {status?.camera?.state === "reconnecting" ? (
        <div className="absolute inset-x-6 top-12 rounded-md border border-amber/40 bg-[#2a2113]/90 px-3 py-2 text-sm text-amber">
          Camera connection lost — reconnecting (attempt {status.camera.reconnect_attempt})…
        </div>
      ) : null}

      {hasFrame ? (
        <svg ref={svgRef} viewBox={`0 0 ${fw} ${fh}`} preserveAspectRatio="none"
          className={`absolute inset-0 h-full w-full ${cursorClass}`}
          onClick={onClick} onPointerMove={onMove} onPointerUp={endDrag} onPointerLeave={() => { setCursor(null); endDrag(); }}>
          <rect width={fw} height={fh} fill="transparent" />

          {ed.mode === "select" && hover != null
            ? (stats.tracks ?? []).filter((t) => t.id === hover).map((t) => (
              <rect key={t.id} x={t.bbox[0]} y={t.bbox[1]} width={t.bbox[2] - t.bbox[0]} height={t.bbox[3] - t.bbox[1]}
                fill="#7cc4ff22" stroke="#7cc4ff" strokeWidth={r / 4} strokeDasharray={`${r} ${r / 2}`} />)) : null}

          {/* zone handles (editing) */}
          {ed.mode === "zone" ? ed.zones.map((z, zi) => z.points.map((pt, pi) => (
            <circle key={`${z.id}-${pi}`} cx={pt[0]} cy={pt[1]} r={r} fill="#14171c" stroke={COLORS.zone} strokeWidth={r / 3}
              className="cursor-grab"
              onPointerDown={(e) => { e.stopPropagation(); e.currentTarget.setPointerCapture?.(e.pointerId); setDrag({ zoneIdx: zi, ptIdx: pi }); }}
              onClick={(e) => e.stopPropagation()}
              onContextMenu={(e) => {
                e.preventDefault(); e.stopPropagation();
                if (z.points.length <= 3) return;
                ed.push(ed.zones.map((zz, i) => (i === zi ? { ...zz, points: zz.points.filter((_, k) => k !== pi) } : zz)));
              }} />))) : null}

          {/* polygon being drawn */}
          {ed.mode === "zone" && ed.draft.length > 0 ? (
            <g>
              <polyline fill="none" stroke={COLORS.zone} strokeWidth={r / 3}
                points={[...ed.draft, ...(cursor ? [cursor] : [])].map((p) => p.join(",")).join(" ")} />
              {ed.draft.map((p, i) => (
                <circle key={i} cx={p[0]} cy={p[1]} r={i === 0 && ed.draft.length >= 3 ? r * 1.4 : r * 0.7} fill={COLORS.zone} />))}
            </g>
          ) : null}

          {/* line being drawn */}
          {ed.mode === "line" && ed.linePts.length === 1 ? (
            <g>
              <circle cx={ed.linePts[0][0]} cy={ed.linePts[0][1]} r={r} fill={COLORS.line} />
              {cursor ? <line x1={ed.linePts[0][0]} y1={ed.linePts[0][1]} x2={cursor[0]} y2={cursor[1]}
                stroke={COLORS.line} strokeWidth={r / 3} strokeDasharray={`${r} ${r}`} /> : null}
            </g>
          ) : null}
        </svg>
      ) : null}
    </div>
  );
}
