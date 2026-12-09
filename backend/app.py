"""
FastAPI backend for the AI Object Detection & Tracking dashboard.

Run from the project root:
    uvicorn backend.app:app --host 127.0.0.1 --port 8000

All detection / tracking / analytics work is done by the existing
ProcessingPipeline (see backend/manager.py). This file only exposes it over HTTP.
"""

from __future__ import annotations

import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.manager import (
    IMAGE_EXT, PROJECT_ROOT, UPLOAD_DIR, VIDEO_EXT, ManagerError, PipelineManager,
)

manager = PipelineManager()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load YOLO11n once in the background so the page opens immediately and the
    # status bar can show the real device as soon as the model is ready.
    threading.Thread(target=manager.preload, name="model-preload", daemon=True).start()
    yield
    manager.shutdown()


app = FastAPI(title="AI Object Detection & Tracking API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ManagerError)
async def manager_error_handler(_: Request, exc: ManagerError) -> JSONResponse:
    return JSONResponse({"detail": exc.message}, status_code=exc.status)


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
class StartBody(BaseModel):
    source: str = Field(pattern="^(webcam|ip_camera|video)$")
    webcam_index: int = 0
    url: str | None = None
    file: str | None = None
    save_output: bool = False


class PointBody(BaseModel):
    x: float
    y: float


class IdBody(BaseModel):
    track_id: int


class LineBody(BaseModel):
    p1: list[float] = Field(min_length=2, max_length=2)
    p2: list[float] = Field(min_length=2, max_length=2)


class ZoneBody(BaseModel):
    id: str | None = None
    name: str | None = None
    points: list[list[float]]


class ZonesBody(BaseModel):
    zones: list[ZoneBody]
    save: bool = False


class ImageBody(BaseModel):
    file: str


class SettingsBody(BaseModel):
    confidence: float | None = None
    iou: float | None = None
    tracking_enabled: bool | None = None
    trails_enabled: bool | None = None
    trail_length: int | None = Field(default=None, ge=2, le=200)
    show_confidence: bool | None = None
    show_class_name: bool | None = None
    show_tracking_id: bool | None = None
    show_hud: bool | None = None
    class_filter: list[str] | None = None


# ----------------------------------------------------------------------
# Status, control
# ----------------------------------------------------------------------
@app.get("/api/status")
def status():
    return manager.status()


@app.get("/api/stats")
def stats():
    return {"state": manager.state, **manager.stats()}


@app.post("/api/start")
def start(body: StartBody):
    # Plain `def`: runs in a worker thread, so a slow IP-camera connect never blocks the server.
    return manager.start(
        body.source,
        webcam_index=body.webcam_index,
        url=body.url,
        file_name=body.file,
        save_output=body.save_output,
    )


@app.post("/api/stop")
def stop():
    return manager.stop()


@app.post("/api/reset")
def reset():
    return manager.reset_stats()


# ----------------------------------------------------------------------
# Live video: MJPEG multipart stream of the annotated frames
# ----------------------------------------------------------------------
@app.get("/api/stream")
def stream():
    def generate():
        seq, idle = -1, 0
        while True:
            new_seq, jpeg = manager.wait_frame(seq, timeout=1.0)
            if new_seq != seq:
                seq, idle = new_seq, 0
                if jpeg is not None:
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                    )
            else:
                idle += 1
                if not manager.active and idle >= 2:
                    break  # session over: close so the worker thread is freed

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


# ----------------------------------------------------------------------
# Uploads & image detection
# ----------------------------------------------------------------------
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024


@app.post("/api/upload")
async def upload(kind: str = Form(...), file: UploadFile = File(...)):
    allowed = {"video": VIDEO_EXT, "image": IMAGE_EXT}.get(kind)
    if allowed is None:
        raise ManagerError("kind must be 'video' or 'image'.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise ManagerError(f"Unsupported {kind} type '{suffix}'. Allowed: {', '.join(sorted(allowed))}")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex[:10]}{suffix}"
    target = UPLOAD_DIR / name
    size = 0
    with open(target, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                target.unlink(missing_ok=True)
                raise ManagerError("File is too large (limit 2 GB).", 413)
            out.write(chunk)
    return {"file": name, "original_name": file.filename, "size": size}


@app.get("/api/uploads/{name}")
def get_upload(name: str):
    path = (UPLOAD_DIR / Path(name).name).resolve()
    if UPLOAD_DIR.resolve() not in path.parents or not path.is_file():
        raise ManagerError("File not found.", 404)
    return FileResponse(path)


@app.post("/api/image/detect")
def detect_image(body: ImageBody):
    return manager.detect_image(body.file)


# ----------------------------------------------------------------------
# Target, counting line, zones
# ----------------------------------------------------------------------
@app.post("/api/target/select")
def target_select(body: PointBody):
    return manager.select_target(body.x, body.y)


@app.post("/api/target/select-id")
def target_select_id(body: IdBody):
    return manager.select_target_id(body.track_id)


@app.delete("/api/target")
def target_clear():
    return manager.clear_target()


@app.get("/api/line")
def line_get():
    return manager.get_line()


@app.put("/api/line")
def line_set(body: LineBody):
    return manager.set_line(body.p1, body.p2)


@app.delete("/api/line")
def line_clear():
    return manager.clear_line()


@app.get("/api/zones")
def zones_get():
    return manager.get_zones()


@app.put("/api/zones")
def zones_set(body: ZonesBody):
    return manager.set_zones([z.model_dump() for z in body.zones], save=body.save)


@app.post("/api/zones/save")
def zones_save():
    return manager.save_zones()


@app.delete("/api/zones")
def zones_clear():
    return manager.clear_zones()


# ----------------------------------------------------------------------
# Settings, screenshots, events, outputs
# ----------------------------------------------------------------------
@app.get("/api/settings")
def settings_get():
    return manager.get_settings()


@app.patch("/api/settings")
def settings_update(body: SettingsBody):
    return manager.update_settings(body.model_dump(exclude_none=True))


@app.post("/api/screenshot")
def screenshot():
    return manager.save_screenshot()


@app.get("/api/events")
def events(limit: int = 50):
    return manager.events(limit)


@app.get("/api/outputs")
def outputs():
    return manager.list_outputs()


@app.get("/api/outputs/{kind}/{name}")
def output_file(kind: str, name: str, download: bool = False):
    path = manager.output_path(kind, name)
    return FileResponse(path, filename=path.name if download else None)


# ----------------------------------------------------------------------
# Optional: serve the production frontend build from the same port
# ----------------------------------------------------------------------
_dist = PROJECT_ROOT / "frontend" / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")
