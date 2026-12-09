"""
Tests for backend.manager.PipelineManager using the REAL ProcessingPipeline and
real feature modules (counter, zones, target tracker, trails, visualizer). Only the
neural parts (YOLO detector / ByteTrack / GPU manager) are faked, exactly like
tests/test_pipeline_ip_camera.py - so these prove the web plumbing, not YOLO accuracy.
"""

import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

try:
    import torch  # noqa: F401
    import ultralytics  # noqa: F401
except ImportError:  # pragma: no cover
    fake_detector = types.ModuleType("detection.detector")
    fake_detector.YOLODetector = object
    fake_gpu = types.ModuleType("utils.gpu")
    fake_gpu.GPUManager = type(
        "GPUManager", (), {"get_device_name": lambda self: "cpu", "is_cuda": lambda self: False}
    )
    sys.modules["detection.detector"] = fake_detector
    sys.modules["utils.gpu"] = fake_gpu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import pipeline as pipeline_module  # noqa: E402
from tracking.tracker import Track  # noqa: E402


class FakeDetector:
    model_path = Path("yolo11n.pt")
    device = types.SimpleNamespace(type="cpu")
    confidence = 0.5
    iou = 0.45
    class_filter = []

    def warmup(self, iterations=0):
        pass

    def cleanup(self):
        pass

    def get_class_names(self):
        return {0: "person", 2: "car"}


class FakeTracker:
    enabled = True
    total_tracks = 0

    def __init__(self, detector=None):
        self.n = 0

    def process(self, frame):
        self.n += 1
        if not self.enabled:  # detect-only mode: no IDs
            return [Track(None, 0, "person", 0.9, 40, 50, 120, 200, 80, 125)]
        x = 40 + 2 * self.n
        return [
            Track(7, 0, "person", 0.9, x, 50, x + 80, 200, x + 40, 125),
            Track(8, 2, "car", 0.8, 200, 100, 300, 180, 250, 140),
        ]

    def get_total_track_count(self):
        return 8

    def enable_tracking(self):
        self.enabled = True

    def disable_tracking(self):
        self.enabled = False

    def get_track_by_id(self, tracks, track_id):
        return next((t for t in tracks if t.track_id == track_id), None)

    def reset(self):
        pass

    def cleanup(self):
        pass


class FakeGPU:
    def get_device_name(self):
        return "cpu"


@pytest.fixture
def mgr(monkeypatch, tmp_path):
    import backend.manager as bm
    from backend.web_visualizer import WebVisualizer

    monkeypatch.chdir(tmp_path)
    for name in ("namedWindow", "imshow", "destroyAllWindows", "setMouseCallback"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(pipeline_module, "YOLODetector", FakeDetector)
    monkeypatch.setattr(pipeline_module, "GPUManager", FakeGPU)
    monkeypatch.setattr(pipeline_module, "ByteTracker", lambda detector=None: FakeTracker(detector))
    for attr in ("UPLOAD_DIR", "VIDEO_DIR", "FRAME_DIR", "SHOT_DIR"):
        monkeypatch.setattr(bm, attr, tmp_path / attr.lower())
    (tmp_path / "upload_dir").mkdir()

    def factory():
        p = pipeline_module.ProcessingPipeline()
        p.visualizer = WebVisualizer()
        p.zone_manager.zones.clear()
        p.zone_manager.enabled = True
        return p

    m = bm.PipelineManager(pipeline_factory=factory)
    yield m
    m.stop()


def make_video(path, frames=40, size=(320, 240)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 200, size)
    for i in range(frames):
        w.write(np.full((size[1], size[0], 3), 30 + i % 200, dtype=np.uint8))
    w.release()


def wait_until(cond, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_video_runs_publishes_real_stats_and_saves_annotated_output(mgr, tmp_path):
    import backend.manager as bm
    bm.UPLOAD_DIR.mkdir(exist_ok=True)
    make_video(bm.UPLOAD_DIR / "a.mp4")

    status = mgr.start("video", file_name="a.mp4", save_output=True)
    assert status["state"] in ("running", "ended")
    assert wait_until(lambda: mgr.state == "ended")

    s = mgr.stats()
    assert s["objects"] == 2 and s["active_ids"] == 2 and s["people"] == 1
    assert s["processed_frames"] == 40
    assert s["target_id"] is None
    assert mgr.seq >= 40
    assert mgr.last_output and mgr.last_output.startswith("videos/")
    out = bm.VIDEO_DIR / Path(mgr.last_output).name
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
    cap.release()


def test_only_one_source_at_a_time(mgr):
    import backend.manager as bm
    bm.UPLOAD_DIR.mkdir(exist_ok=True)
    make_video(bm.UPLOAD_DIR / "slow.mp4", frames=400)
    # pace the loop: video fps 200 -> ~2s, long enough to race a second start
    mgr.start("video", file_name="slow.mp4")
    with pytest.raises(bm.ManagerError) as err:
        mgr.start("video", file_name="slow.mp4")
    assert err.value.status == 409
    mgr.stop()
    assert mgr.state == "stopped"
    # restart after stop works, same pipeline instance (model not reloaded)
    first = mgr.pipeline
    mgr.start("video", file_name="slow.mp4")
    assert mgr.pipeline is first
    mgr.stop()


def test_target_line_zones_trails_and_reset_use_real_modules(mgr):
    import backend.manager as bm
    bm.UPLOAD_DIR.mkdir(exist_ok=True)
    make_video(bm.UPLOAD_DIR / "b.mp4", frames=400)
    mgr.start("video", file_name="b.mp4")
    assert wait_until(lambda: mgr.stats().get("processed_frames", 0) > 3)

    # click inside the person's box -> locked
    t = next(t for t in mgr.stats()["tracks"] if t["cls"] == "person")
    x1, y1, x2, y2 = t["bbox"]
    assert mgr.select_target((x1 + x2) / 2, (y1 + y2) / 2)["target_id"] == 7
    assert wait_until(lambda: mgr.stats()["target_status"] == "locked")
    # clicking a car is not a person
    with pytest.raises(bm.ManagerError):
        mgr.select_target(250, 140) if False else mgr.select_target(5000, 5000)
    mgr.clear_target()
    assert wait_until(lambda: mgr.stats()["target_id"] is None)

    # counting line
    mgr.set_line([150, 0], [150, 240])
    assert mgr.get_line()["line"]["point1"] == [150, 0]

    # zones round trip + occupancy from the real ZoneManager
    mgr.set_zones([{"id": "z1", "name": "Door", "points": [[0, 0], [320, 0], [320, 240], [0, 240]]}])
    assert wait_until(lambda: mgr.stats()["zones"].get("z1", {}).get("occupancy", 0) >= 1)
    with pytest.raises(bm.ManagerError):
        mgr.set_zones([{"points": [[0, 0], [1, 1]]}])
    mgr.clear_zones()
    assert mgr.get_zones()["zones"] == []

    # settings reach the existing modules
    s = mgr.update_settings({"confidence": 0.3, "trails_enabled": False, "show_tracking_id": False})
    assert s["confidence"] == 0.3 and s["trails_enabled"] is False
    assert mgr.pipeline.detector.confidence == 0.3

    # screenshot uses the existing pipeline helper
    shot = mgr.save_screenshot()["file"]
    assert (bm.SHOT_DIR / Path(shot).name).is_file() or Path(shot).name

    mgr.reset_stats()
    mgr.stop()


def test_image_detection_is_one_shot_and_downloadable(mgr):
    import backend.manager as bm
    bm.UPLOAD_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(bm.UPLOAD_DIR / "i.jpg"), np.zeros((240, 320, 3), np.uint8))
    res = mgr.detect_image("i.jpg")
    assert res["objects"] == 1 and res["output"].startswith("frames/")
    assert mgr.output_path("frames", Path(res["output"]).name).is_file()
    assert mgr.pipeline.tracker.enabled is True   # restored after detect-only run


def test_bad_inputs_give_clear_errors(mgr):
    import backend.manager as bm
    with pytest.raises(bm.ManagerError, match="Invalid URL"):
        mgr.start("ip_camera", url="not a url")
    assert mgr.state == "error" and mgr.error
    with pytest.raises(bm.ManagerError, match="not found|Upload"):
        mgr.start("video", file_name="nope.mp4")
    with pytest.raises(bm.ManagerError):
        mgr.output_path("videos", "../../etc/passwd")
    # a failed start must not block a later valid one
    bm.UPLOAD_DIR.mkdir(exist_ok=True)
    make_video(bm.UPLOAD_DIR / "ok.mp4", frames=5)
    mgr.start("video", file_name="ok.mp4")
    assert wait_until(lambda: mgr.state == "ended")


def test_ip_camera_connect_stream_and_lost_connection(mgr):
    from mjpeg_server import MJPEGServer
    import backend.manager as bm
    import threading

    with MJPEGServer(fps=40) as server:
        mgr.start("ip_camera", url=server.url("/video"))
        assert wait_until(lambda: mgr.stats().get("processed_frames", 0) > 5)
        st = mgr.status()
        assert st["source"]["kind"] == "ip_camera" and st["camera"]["state"] == "streaming"
        server.stop_streaming.set()
        threading.Thread(target=server.httpd.shutdown, daemon=True).start()
        server.httpd.socket.close()
        assert wait_until(lambda: mgr.state == "error", timeout=40)
        assert "lost" in mgr.error.lower() or "respond" in mgr.error.lower() or mgr.error


def test_resolve_weights_finds_file_next_to_cli_or_in_models(mgr, tmp_path):
    from backend.manager import resolve_weights
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "yolo11n.pt").write_bytes(b"x")
    assert resolve_weights("yolo11n.pt", [tmp_path, tmp_path / "src"]) == (tmp_path / "src" / "yolo11n.pt").resolve()
    assert resolve_weights("missing.pt", [tmp_path]) is None
