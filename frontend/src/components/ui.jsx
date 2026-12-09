export function Stat({ label, value, hint, tone }) {
  const color = tone === "alert" ? "text-alert" : tone === "amber" ? "text-amber" : "text-fg";
  return (
    <div className="rounded-md border border-line bg-raised/60 px-3 py-2.5">
      <div className="text-xs text-dim">{label}</div>
      <div className={`mt-0.5 text-2xl font-semibold leading-none ${color}`}>{value ?? "–"}</div>
      {hint ? <div className="mt-1 text-xs text-dim">{hint}</div> : null}
    </div>
  );
}

export function Toggle({ checked, onChange, label, disabled }) {
  return (
    <label className={`flex items-center justify-between gap-3 text-sm ${disabled ? "opacity-40" : "cursor-pointer"}`}>
      <span>{label}</span>
      <button type="button" role="switch" aria-checked={checked} disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative h-5 w-9 shrink-0 rounded-full border transition-colors ${
          checked ? "border-signal/60 bg-signal/30" : "border-line bg-raised"}`}>
        <span className={`absolute top-0.5 h-3.5 w-3.5 rounded-full transition-all ${
          checked ? "left-[18px] bg-signal" : "left-0.5 bg-dim"}`} />
      </button>
    </label>
  );
}

export function Slider({ label, value, min, max, step, onChange, format }) {
  return (
    <label className="block text-sm">
      <div className="mb-1 flex justify-between"><span>{label}</span>
        <span className="text-dim">{format ? format(value) : value}</span></div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full accent-[#7cc4ff]" />
    </label>
  );
}

export function Empty({ icon: Icon, title, children }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-12 text-center">
      {Icon ? <Icon className="h-8 w-8 text-dim" strokeWidth={1.25} /> : null}
      <div className="font-medium">{title}</div>
      <div className="max-w-sm text-sm text-dim">{children}</div>
    </div>
  );
}

export function DropZone({ accept, onFile, label, file, busy }) {
  return (
    <label className="flex cursor-pointer flex-col items-center justify-center gap-1 rounded-lg border border-dashed border-line
      bg-raised/40 px-4 py-8 text-center transition-colors hover:border-signal/50 hover:bg-raised">
      <input type="file" accept={accept} className="sr-only"
        onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
      <span className="text-sm font-medium">{busy ? "Uploading…" : file ? file.name : label}</span>
      <span className="text-xs text-dim">{file ? `${(file.size / 1048576).toFixed(1)} MB · click to replace` : "Click to choose a file"}</span>
    </label>
  );
}
