# Web Dashboard (React + FastAPI)

A browser dashboard for the existing YOLO11n + ByteTrack project. The desktop CLI
(`python src/main.py ...`) is **unchanged**; nothing under `src/` was modified.

## How it works

```
Browser (React, localhost:5173)
   │  /api/*  (Vite dev-proxy)           MJPEG stream  /api/stream   (annotated frames)
   ▼                                      JSON polling  /api/stats    (real pipeline numbers)
FastAPI  (backend/app.py, :8000)
   ▼
PipelineManager (backend/manager.py)  ── one worker thread, one active source at a time
   ▼
src/core/pipeline.py  ProcessingPipeline.process_frame()   ← the same object the CLI uses
   ├─ YOLODetector + ByteTracker   (one model, loaded once, reused across start/stop)
   ├─ TrailManager, EntryExitCounter, ZoneManager, TargetTracker, EventLogger
   └─ Visualizer (HUD-free subclass in backend/web_visualizer.py)
```

* The desktop `_frame_loop` is tied to `cv2.imshow`/keyboard, so the backend runs the
  equivalent read → `process_frame` → publish loop. Everything inside `process_frame` is yours.
* The webcam is opened with your `_open_capture` / `_configure_webcam`; phone cameras use your
  `validate_stream_url` + `IPCameraCapture` (timeouts, reconnects, error diagnosis).
* Keyboard shortcuts became buttons: target lock/unlock, trails, line, zones (draw/drag/save/clear),
  reset stats, screenshot.

## Requirements

* Python environment that already runs the project (PyTorch + CUDA + Ultralytics) — **not touched**.
* Node.js 18+ (20 or 22 recommended).

## Setup (Windows, from the project root)

```bat
venv\Scripts\activate
pip install -r backend\requirements.txt      :: adds only fastapi, uvicorn, python-multipart

cd frontend
npm install
cd ..
```

## Run (two terminals, project root)

```bat
:: terminal 1
python run_backend.py          :: or start_backend.bat

:: terminal 2
cd frontend
npm run dev                    :: or start_frontend.bat
```

Open **http://localhost:5173**. The top bar shows "Loading model…" until YOLO11n is ready,
then Device = GPU and your GPU name (e.g. RTX 3060 Laptop).

Single-port option: `cd frontend && npm run build`, then restart the backend and open
**http://localhost:8000**.

## Using it

| Goal | Where |
|---|---|
| Webcam / phone camera | Live Detection → Input source. Phone: paste the stream URL, **Connect** |
| Video file | Video Analysis → upload → **Start processing** (tick *Save annotated video* first to get a file) |
| Image | Image Detection → upload → **Run detection** → **Download annotated image** |
| Lock a person | Live Detection → *Select person* → click them (or **Lock** in Tracking Analytics) |
| Counting line | *Counting line* → click two points (left→right = entry) |
| Restricted zones | Restricted Zones → click corners, click first point to close; drag handles; **Save** |

Outputs go to `outputs/videos`, `outputs/frames`, `outputs/screenshots`; uploads to `outputs/uploads`.

## API (http://127.0.0.1:8000/docs for the interactive list)

`POST /api/start` `{source: webcam|ip_camera|video, ...}` · `POST /api/stop` · `GET /api/stream` (MJPEG) ·
`GET /api/stats` · `GET /api/status` · `POST /api/upload` · `POST /api/image/detect` ·
`POST /api/target/select` · `DELETE /api/target` · `PUT|DELETE /api/line` · `PUT|DELETE /api/zones` ·
`POST /api/zones/save` · `PATCH /api/settings` · `POST /api/reset` · `POST /api/screenshot` · `GET /api/outputs`

## Behaviour notes & limitations (read these)

* **One source at a time.** Starting a second returns "already running" (HTTP 409).
* **Image detection is detect-only** (ByteTrack off for that one call) because a single image has no
  motion; boxes show class and confidence but no track ID.
* **Annotated videos are `mp4v`** (what your CLI writes). They download and play in VLC/Windows
  players but most browsers won't play `mp4v` inline — the live preview is the MJPEG stream.
* **Zone/line drawing needs a running source** (coordinates are in the video's pixel space).
* Detection settings (confidence, IoU, tracking on/off, class filter) change at runtime and apply to the
  next frame; they are not written back to `config.yaml`.
* Relative paths in `config.yaml` resolve from the project root; `yolo11n.pt` is also found in `src/`
  or `models/`. Zones saved from the web app go to `configs/zones.json` (project root).
* Tested here only with stand-in neural parts (see below). **Not yet run against a real GPU/YOLO.**

## Tests

`pytest tests/test_backend_manager.py` runs the manager against your real `ProcessingPipeline` and
feature modules with a fake detector/tracker (same technique as `tests/test_pipeline_ip_camera.py`),
including a real local MJPEG "phone".

## Troubleshooting

* *Top bar says "Backend offline"* → backend not running, or not on port 8000.
* *Device shows CPU* → `torch.cuda.is_available()` is False in the environment running the backend.
* *Webcam fails* → another app holds it, or try index 1.
* *Phone camera fails* → same Wi-Fi, app is streaming, URL is the **video** endpoint (often `/video`).
