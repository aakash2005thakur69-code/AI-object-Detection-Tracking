"""
PipelineManager: runs the EXISTING ProcessingPipeline behind a web API.

* One ProcessingPipeline (one YOLO11n model, one ByteTrack state) for the whole
  server lifetime. It is created once and reused across starts/stops.
* One worker thread, at most one active session (webcam / IP camera / video).
* Every per-frame step is `pipeline.process_frame()` - preprocess, detect+track,
  trails, history, entry/exit counter, zones, target lock, drawing. Nothing is
  re-implemented here.
* The desktop-only `_frame_loop` (cv2.imshow / keyboard) is NOT used; this
  module supplies the equivalent read -> process -> publish loop.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

# The existing code uses imports like `from core.config import ...` and
# relative paths like "outputs/screenshots" and "configs/zones.json".
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
os.chdir(PROJECT_ROOT)

UPLOAD_DIR = PROJECT_ROOT / "outputs" / "uploads"
VIDEO_DIR = PROJECT_ROOT / "outputs" / "videos"
FRAME_DIR = PROJECT_ROOT / "outputs" / "frames"
SHOT_DIR = PROJECT_ROOT / "outputs" / "screenshots"

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def resolve_weights(configured: str, search_dirs: list[Path]) -> Path | None:
    """
    config.yaml says `weights: "yolo11n.pt"` (relative). The CLI is usually run from
    src/, the server from the project root, so look in the usual places and return the
    first existing file (None = let Ultralytics resolve/download it as before).
    """
    candidate = Path(configured)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    for folder in search_dirs:
        found = folder / candidate
        if found.is_file():
            return found.resolve()
    return None


class ManagerError(Exception):
    """An error that is safe and useful to show to the user."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class Session:
    kind: str                      # webcam | ip_camera | video
    label: str
    save_path: Path | None = None
    started: float = field(default_factory=time.time)


class PipelineManager:
    def __init__(self, pipeline_factory: Callable[[], Any] | None = None) -> None:
        self._factory = pipeline_factory or self._default_factory
        self.pipeline: Any = None
        self.model_state = "idle"          # idle | loading | ready | error
        self.model_error = ""

        self.lock = threading.RLock()      # guards pipeline state shared with the worker
        self._load_lock = threading.Lock()
        self._start_lock = threading.Lock()

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._starting = False

        # published state
        self.state = "stopped"             # stopped | starting | running | ended | error
        self.error = ""
        self.session: Session | None = None
        self.capture: Any = None
        self.writer: cv2.VideoWriter | None = None
        self.last_output: str | None = None

        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._frame: np.ndarray | None = None      # last annotated frame (full quality)
        self._seq = 0
        self._frame_size = (0, 0)
        self._stats: dict[str, Any] = {}
        self._video_progress = (0, 0)

    # ------------------------------------------------------------------
    # Model / pipeline loading
    # ------------------------------------------------------------------
    @staticmethod
    def _default_factory() -> Any:
        from core.config import ConfigManager
        from core.pipeline import ProcessingPipeline
        from backend.web_visualizer import WebVisualizer

        # In-memory only (config.yaml is not rewritten): make a relative weights path
        # work no matter which directory the server was started from.
        config = ConfigManager()
        found = resolve_weights(
            config.get("model", "weights", "yolo11n.pt"),
            [PROJECT_ROOT, SRC_DIR, PROJECT_ROOT / "models"],
        )
        if found is not None:
            config.data["model"]["weights"] = str(found)

        pipeline = ProcessingPipeline()
        # Swap in the HUD-free renderer; the pipeline itself is untouched.
        pipeline.visualizer = WebVisualizer()
        return pipeline

    def ensure_pipeline(self) -> Any:
        """Create the single pipeline on first use (loads YOLO11n once)."""
        with self._load_lock:
            if self.pipeline is not None:
                return self.pipeline
            self.model_state = "loading"
            try:
                self.pipeline = self._factory()
                self.model_state = "ready"
                self.model_error = ""
            except Exception as exc:  # noqa: BLE001
                self.model_state = "error"
                self.model_error = f"{type(exc).__name__}: {exc}"
                raise ManagerError(f"Could not load the detection model: {exc}", 500) from exc
            return self.pipeline

    def preload(self) -> None:
        try:
            self.ensure_pipeline()
        except ManagerError:
            pass

    # ------------------------------------------------------------------
    # Status / stats (real values from the pipeline only)
    # ------------------------------------------------------------------
    def system_info(self) -> dict:
        info: dict[str, Any] = {
            "model": "YOLO11n",
            "tracker": "ByteTrack",
            "model_state": self.model_state,
            "model_error": self.model_error,
            "device": None,
            "gpu_name": None,
        }
        p = self.pipeline
        if p is not None:
            device_type = p.detector.device.type
            info["device"] = "GPU" if device_type == "cuda" else "CPU"
            info["gpu_name"] = p.gpu.get_device_name() if device_type == "cuda" else None
            info["weights"] = str(p.detector.model_path.name)
            info["tracking_enabled"] = bool(p.tracker.enabled)
        return info

    def status(self) -> dict:
        capture_state = None
        cap = self.capture
        if cap is not None and hasattr(cap, "state"):
            capture_state = {
                "state": cap.state.value,
                "reconnect_attempt": cap.reconnect_attempt,
                "frames_received": cap.frames_received,
                "failure_reason": cap.failure_reason,
            }
        return {
            "state": self.state,
            "error": self.error,
            "source": None if self.session is None else {
                "kind": self.session.kind,
                "label": self.session.label,
                "recording": self.session.save_path is not None,
            },
            "camera": capture_state,
            "last_output": self.last_output,
            "frame_size": list(self._frame_size),
            "video_progress": list(self._video_progress),
            **self.system_info(),
        }

    def stats(self) -> dict:
        with self._cond:
            return dict(self._stats)

    # ------------------------------------------------------------------
    # Frame publishing
    # ------------------------------------------------------------------
    def _publish(self, annotated: np.ndarray, tracks: list) -> None:
        p = self.pipeline
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return
        ids = {t.track_id for t in tracks if t.track_id is not None}
        by_class: dict[str, int] = {}
        for t in tracks:
            by_class[t.class_name] = by_class.get(t.class_name, 0) + 1

        target = p.target_tracker
        counts = p.entry_exit_counter.get_counts()
        stats = {
            "objects": len(tracks),
            "active_ids": len(ids),
            "people": by_class.get("person", 0),
            "by_class": by_class,
            "target_id": target.target_id,
            "target_status": target.status.name.lower(),
            "entry": counts["in"],
            "exit": counts["out"],
            "fps": p.fps.get_current_fps(),
            "avg_fps": p.fps.get_average_fps(),
            "inference_ms": p.fps.get_average_inference_time(),
            "processed_frames": p.processed_frames,
            "highest_id": p.tracker.get_total_track_count(),
            "zones": p.zone_manager.get_summary(),
            "tracks": [
                {
                    "id": t.track_id,
                    "cls": t.class_name,
                    "conf": round(t.confidence, 3),
                    "bbox": [round(t.x1), round(t.y1), round(t.x2), round(t.y2)],
                }
                for t in tracks
            ],
        }
        h, w = annotated.shape[:2]
        with self._cond:
            self._jpeg = buf.tobytes()
            self._frame = annotated
            self._frame_size = (w, h)
            self._stats = stats
            self._seq += 1
            self._cond.notify_all()

    def wait_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            if self._seq != last_seq:
                return self._seq, self._jpeg
            return last_seq, None

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def active(self) -> bool:
        return self.state in ("starting", "running")

    # ------------------------------------------------------------------
    # Start / stop
    # ------------------------------------------------------------------
    def start(
        self,
        kind: str,
        *,
        webcam_index: int = 0,
        url: str | None = None,
        file_name: str | None = None,
        save_output: bool = False,
    ) -> dict:
        with self._start_lock:  # only one start can win; others get 409
            if self._starting or self.active:
                raise ManagerError(
                    "A source is already running. Stop it before starting another.", 409
                )
            self._starting = True
            self.state = "starting"
            self.error = ""
        try:
            pipeline = self.ensure_pipeline()
            capture, label, is_file = self._open_source(
                pipeline, kind, webcam_index, url, file_name
            )
        except ManagerError as exc:
            self.state = "error"
            self.error = exc.message
            self._starting = False
            raise
        except Exception as exc:  # noqa: BLE001
            self.state = "error"
            self.error = str(exc)
            self._starting = False
            raise ManagerError(str(exc)) from exc

        save_path = None
        if save_output:
            VIDEO_DIR.mkdir(parents=True, exist_ok=True)
            save_path = VIDEO_DIR / f"annotated_{int(time.time())}.mp4"

        self._reset_runtime(pipeline)
        self.capture = capture
        self.session = Session(kind=kind, label=label, save_path=save_path)
        self.last_output = None
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(capture, is_file), name="pipeline-worker", daemon=True
        )
        self.state = "running"
        self._starting = False
        self._thread.start()
        return self.status()

    def _reset_runtime(self, pipeline: Any) -> None:
        """Fresh statistics and a fresh ByteTrack ID space for the new source."""
        with self.lock:
            pipeline.reset()
            self._reset_bytetrack_ids(pipeline)
        with self._cond:
            self._stats = {}
            self._jpeg = None
            self._frame = None

    @staticmethod
    def _reset_bytetrack_ids(pipeline: Any) -> None:
        predictor = getattr(getattr(pipeline.detector, "model", None), "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            try:
                tracker.reset()
            except Exception:  # noqa: BLE001
                pass

    def _open_source(self, pipeline, kind, webcam_index, url, file_name):
        if kind == "webcam":
            capture = pipeline._open_capture(webcam_index)  # existing helper
            pipeline._configure_webcam(capture)             # existing helper
            return capture, f"Webcam {webcam_index}", False

        if kind == "ip_camera":
            from input_sources.ip_camera import (
                InvalidStreamURL, IPCameraCapture, StreamConnectionError, validate_stream_url,
            )
            if not url:
                raise ManagerError("Enter the camera stream URL first.")
            try:
                stream = validate_stream_url(url)
            except InvalidStreamURL as exc:
                raise ManagerError(f"Invalid URL: {exc}") from exc
            capture = IPCameraCapture(stream)
            try:
                capture.start()          # blocks until first frame or timeout
            except StreamConnectionError as exc:
                raise ManagerError(f"Connection failed: {exc}") from exc
            except Exception as exc:  # noqa: BLE001
                capture.release()
                raise ManagerError(f"Connection failed unexpectedly: {exc}") from exc
            return capture, stream.display, False

        if kind == "video":
            path = self.resolve_upload(file_name, VIDEO_EXT)
            capture = pipeline._open_capture(str(path))
            return capture, path.name, True

        raise ManagerError(f"Unknown source type: {kind}")

    def stop(self) -> dict:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=15)
        if self.state in ("starting", "running"):
            self.state = "stopped"
        return self.status()

    # ------------------------------------------------------------------
    # Worker loop (equivalent of ProcessingPipeline._frame_loop, no GUI)
    # ------------------------------------------------------------------
    def _run(self, capture: Any, is_file: bool) -> None:
        pipeline = self.pipeline
        live = bool(getattr(capture, "is_live_stream", False))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
        src_fps = capture.get(cv2.CAP_PROP_FPS) if is_file else 0
        frame_period = 1.0 / src_fps if src_fps and src_fps > 1 else 0.0
        consecutive_errors = 0
        reason, error = "stopped", ""

        try:
            while not self._stop.is_set():
                started = time.perf_counter()
                ok, frame = capture.read()

                if not ok:
                    if live:
                        if capture.has_failed():
                            reason, error = "error", (
                                capture.failure_reason or "Camera connection lost."
                            )
                            break
                        continue
                    reason = "ended" if is_file else "error"
                    if not is_file:
                        error = "The camera stopped delivering frames."
                    break

                try:
                    with self.lock:
                        pipeline.fps.start()
                        annotated, tracks = pipeline.process_frame(frame)
                        pipeline.fps.stop()
                    consecutive_errors = 0
                except ValueError:
                    continue
                except Exception as exc:  # noqa: BLE001
                    consecutive_errors += 1
                    pipeline.logger.exception("Frame processing failed.")
                    if consecutive_errors >= 5:
                        reason, error = "error", f"Processing failed repeatedly: {exc}"
                        break
                    continue

                self._write_frame(annotated)
                self._publish(annotated, tracks)
                if is_file and total:
                    self._video_progress = (pipeline.processed_frames, total)

                if frame_period:  # play video files at their native speed at most
                    spare = frame_period - (time.perf_counter() - started)
                    if spare > 0:
                        time.sleep(spare)
        except Exception as exc:  # noqa: BLE001
            pipeline.logger.exception("Worker crashed.")
            reason, error = "error", str(exc)
        finally:
            self._finish(capture, reason, error)

    def _write_frame(self, annotated: np.ndarray) -> None:
        session = self.session
        if session is None or session.save_path is None:
            return
        h, w = annotated.shape[:2]
        if self.writer is None:
            fps = 30.0
            cap_fps = self.capture.get(cv2.CAP_PROP_FPS) if self.capture is not None else 0
            if cap_fps and cap_fps > 1:
                fps = cap_fps
            self.writer = cv2.VideoWriter(
                str(session.save_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )
            if not self.writer.isOpened():
                self.writer = None
                session.save_path = None
                return
            self._writer_size = (w, h)
        if (w, h) != getattr(self, "_writer_size", (w, h)):
            annotated = cv2.resize(annotated, self._writer_size)
        self.writer.write(annotated)

    def _finish(self, capture: Any, reason: str, error: str) -> None:
        try:
            capture.release()
        except Exception:  # noqa: BLE001
            pass
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            if self.session and self.session.save_path:
                self.last_output = f"videos/{self.session.save_path.name}"
        self.capture = None
        self.error = error
        self.state = {"stopped": "stopped", "ended": "ended", "error": "error"}[reason]
        with self._cond:
            self._cond.notify_all()
        if self.pipeline is not None:
            self.pipeline.logger.info("Session finished: %s %s", reason, error)

    # ------------------------------------------------------------------
    # Single image
    # ------------------------------------------------------------------
    def detect_image(self, file_name: str, save: bool = True) -> dict:
        if self.active:
            raise ManagerError("Stop the running source before analysing an image.", 409)
        path = self.resolve_upload(file_name, IMAGE_EXT)
        frame = cv2.imread(str(path))
        if frame is None:
            raise ManagerError("That file could not be read as an image.")
        pipeline = self.ensure_pipeline()

        with self.lock:
            self._reset_runtime(pipeline)
            # A single image has no motion: use the pipeline's own detect-only mode
            # (ByteTracker.process falls back to plain YOLO detection when disabled).
            was_enabled = pipeline.tracker.enabled
            pipeline.tracker.enabled = False
            try:
                pipeline.fps.start()
                annotated, tracks = pipeline.process_frame(frame)
                pipeline.fps.stop()
            finally:
                pipeline.tracker.enabled = was_enabled

        FRAME_DIR.mkdir(parents=True, exist_ok=True)
        out = FRAME_DIR / f"{path.stem}_detected_{int(time.time())}.jpg"
        cv2.imwrite(str(out), annotated)
        self._publish(annotated, tracks)
        self.last_output = f"frames/{out.name}"
        return {
            "output": self.last_output,
            "objects": len(tracks),
            "by_class": self.stats().get("by_class", {}),
            "inference_ms": pipeline.fps.get_average_inference_time(),
            "size": [annotated.shape[1], annotated.shape[0]],
            "detections": self.stats().get("tracks", []),
        }

    # ------------------------------------------------------------------
    # Interactive controls (all delegate to existing pipeline modules)
    # ------------------------------------------------------------------
    def _need_pipeline(self) -> Any:
        if self.pipeline is None:
            raise ManagerError("The detection model is not loaded yet.", 503)
        return self.pipeline

    def select_target(self, x: float, y: float) -> dict:
        p = self._need_pipeline()
        with self.lock:
            tracks = list(p._last_tracks)
            people = [
                t for t in tracks
                if t.class_name == p.target_tracker.person_class_name and t.track_id is not None
            ]
            inside = [t for t in people if t.x1 <= x <= t.x2 and t.y1 <= y <= t.y2]
            if inside:  # smallest box wins when people overlap
                pick = min(inside, key=lambda t: (t.x2 - t.x1) * (t.y2 - t.y1))
                ok = p.target_tracker.select_at(int(pick.center_x), int(pick.center_y), [pick])
            else:
                ok = p.target_tracker.select_at(int(x), int(y), tracks)
            if ok:
                p.event_logger.target_selected(p.target_tracker.target_id)
        if not ok:
            raise ManagerError("No tracked person at that position.")
        return {"target_id": p.target_tracker.target_id}

    def select_target_id(self, track_id: int) -> dict:
        p = self._need_pipeline()
        with self.lock:
            track = p.tracker.get_track_by_id(p._last_tracks, track_id)
            if track is None or track.class_name != p.target_tracker.person_class_name:
                raise ManagerError("That ID is not a currently tracked person.")
            p.target_tracker.select_at(int(track.center_x), int(track.center_y), [track])
            p.event_logger.target_selected(track_id)
        return {"target_id": p.target_tracker.target_id}

    def clear_target(self) -> dict:
        p = self._need_pipeline()
        with self.lock:
            p.target_tracker.deselect()
        return {"target_id": None}

    def set_line(self, p1: list[float], p2: list[float]) -> dict:
        p = self._need_pipeline()
        with self.lock:
            p.entry_exit_counter.set_line(
                (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1]))
            )
        return self.get_line()

    def clear_line(self) -> dict:
        p = self._need_pipeline()
        with self.lock:
            p._clear_counting_line()  # existing: clears line and zeroes IN/OUT
        return self.get_line()

    def get_line(self) -> dict:
        p = self._need_pipeline()
        line = p.entry_exit_counter.line
        return {"line": None if line is None else line.to_dict()}

    def get_zones(self) -> dict:
        p = self._need_pipeline()
        with self.lock:
            return {
                "zones": [z.to_dict() for z in p.zone_manager.zones.values()],
                "enabled": p.zone_manager.enabled,
            }

    def set_zones(self, zones: list[dict], save: bool = False) -> dict:
        from analytics.zones import Zone

        p = self._need_pipeline()
        parsed = []
        for i, z in enumerate(zones, start=1):
            pts = [(int(a), int(b)) for a, b in z.get("points", [])]
            if len(pts) < 3:
                raise ManagerError(f"Zone {i} needs at least 3 points.")
            zid = str(z.get("id") or f"zone_{i}")
            parsed.append(Zone(zone_id=zid, name=str(z.get("name") or zid), points=pts))
        with self.lock:
            p.zone_manager.clear_zones()
            for zone in parsed:
                p.zone_manager.add_zone(zone)
            p.zone_manager.enabled = True
            p.zone_editor._next_zone_index = len(parsed) + 1
            if save:
                p.zone_manager.save()
        return self.get_zones()

    def save_zones(self) -> dict:
        p = self._need_pipeline()
        with self.lock:
            p.zone_manager.save()
        return {"saved": len(p.zone_manager.zones)}

    def clear_zones(self) -> dict:
        p = self._need_pipeline()
        with self.lock:
            p.zone_manager.clear_zones()
            p.zone_editor._next_zone_index = 1
        return self.get_zones()

    def reset_stats(self) -> dict:
        p = self._need_pipeline()
        with self.lock:
            p.reset()                      # existing: tracker stats, fps, trails, counts, zones
            self._reset_bytetrack_ids(p)
        return {"ok": True}

    def get_settings(self) -> dict:
        p = self._need_pipeline()
        v = p.visualizer
        return {
            "confidence": p.detector.confidence,
            "iou": p.detector.iou,
            "tracking_enabled": bool(p.tracker.enabled),
            "trails_enabled": bool(p.trail_manager.enabled),
            "trail_length": p.trail_manager.trail_length,
            "show_confidence": v.show_confidence,
            "show_class_name": v.show_class_name,
            "show_tracking_id": v.show_tracking_id,
            "show_hud": bool(getattr(v, "show_hud", False)),
            "classes": sorted(p.detector.get_class_names().values()),
            "class_filter": [
                p.detector.get_class_names()[c] for c in (p.detector.class_filter or [])
            ],
        }

    def update_settings(self, changes: dict) -> dict:
        p = self._need_pipeline()
        with self.lock:
            if "confidence" in changes:
                p.detector.confidence = min(max(float(changes["confidence"]), 0.05), 0.99)
            if "iou" in changes:
                p.detector.iou = min(max(float(changes["iou"]), 0.05), 0.99)
            if "tracking_enabled" in changes:
                (p.tracker.enable_tracking if changes["tracking_enabled"]
                 else p.tracker.disable_tracking)()
            if "trails_enabled" in changes:
                p.trail_manager.enabled = bool(changes["trails_enabled"])
                if not p.trail_manager.enabled:
                    p.trail_manager.reset()
            if "trail_length" in changes:
                p.trail_manager.set_trail_length(int(changes["trail_length"]))
            if "show_confidence" in changes:
                p.visualizer.set_show_confidence(bool(changes["show_confidence"]))
            if "show_class_name" in changes:
                p.visualizer.set_show_class_name(bool(changes["show_class_name"]))
            if "show_tracking_id" in changes:
                p.visualizer.set_show_tracking_id(bool(changes["show_tracking_id"]))
            if "show_hud" in changes and hasattr(p.visualizer, "show_hud"):
                p.visualizer.show_hud = bool(changes["show_hud"])
            if "class_filter" in changes:
                names = {v: k for k, v in p.detector.get_class_names().items()}
                ids = [names[n] for n in changes["class_filter"] if n in names]
                p.detector.class_filter = ids
        return self.get_settings()

    def save_screenshot(self) -> dict:
        with self._cond:
            frame = None if self._frame is None else self._frame.copy()
        if frame is None:
            raise ManagerError("There is no frame to save yet.")
        p = self._need_pipeline()
        path = p._save_screenshot(frame)          # existing helper (outputs/screenshots)
        return {"file": f"screenshots/{Path(path).name}"}

    def events(self, limit: int = 50) -> list[dict]:
        p = self._need_pipeline()
        return [e.to_dict() for e in p.event_logger.get_events()[-limit:]][::-1]

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------
    @staticmethod
    def resolve_upload(file_name: str | None, allowed: set[str]) -> Path:
        if not file_name:
            raise ManagerError("Upload a file first.")
        path = (UPLOAD_DIR / Path(file_name).name).resolve()
        if UPLOAD_DIR.resolve() not in path.parents or not path.is_file():
            raise ManagerError("Uploaded file not found. Please upload it again.", 404)
        if path.suffix.lower() not in allowed:
            raise ManagerError(f"Unsupported file type: {path.suffix}")
        return path

    @staticmethod
    def output_path(kind: str, name: str) -> Path:
        folders = {"videos": VIDEO_DIR, "frames": FRAME_DIR, "screenshots": SHOT_DIR}
        if kind not in folders:
            raise ManagerError("Unknown output folder.", 404)
        path = (folders[kind] / Path(name).name).resolve()
        if folders[kind].resolve() not in path.parents or not path.is_file():
            raise ManagerError("File not found.", 404)
        return path

    @staticmethod
    def list_outputs() -> dict:
        def listing(folder: Path, kind: str) -> list[dict]:
            if not folder.is_dir():
                return []
            files = sorted(
                (f for f in folder.iterdir() if f.is_file() and f.name != ".gitkeep"),
                key=lambda f: f.stat().st_mtime, reverse=True,
            )[:50]
            return [
                {"name": f.name, "path": f"{kind}/{f.name}", "size": f.stat().st_size,
                 "modified": f.stat().st_mtime}
                for f in files
            ]
        return {
            "videos": listing(VIDEO_DIR, "videos"),
            "frames": listing(FRAME_DIR, "frames"),
            "screenshots": listing(SHOT_DIR, "screenshots"),
        }

    def shutdown(self) -> None:
        self.stop()
        if self.pipeline is not None:
            try:
                self.pipeline.cleanup()
            except Exception:  # noqa: BLE001
                pass
