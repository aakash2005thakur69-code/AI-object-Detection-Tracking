"""
Integration tests: frames from an IP camera flow through the REAL ProcessingPipeline
(preprocess -> tracker -> trails/history/counter/zones -> visualizer -> writer).

Only the neural parts (YOLODetector / ByteTracker / GPUManager) are replaced by tiny
fakes, so these tests run without PyTorch/Ultralytics/GPU. They do NOT prove YOLO
accuracy or speed; they prove the plumbing around it.
"""

import sys
import threading
import types

import cv2
import numpy as np
import pytest

try:  # use the real libraries when installed, otherwise stand-in modules for the neural parts
    import torch  # noqa: F401
    import ultralytics  # noqa: F401
except ImportError:  # pragma: no cover - depends on environment
    fake_detector = types.ModuleType("detection.detector")
    fake_detector.YOLODetector = object
    fake_gpu = types.ModuleType("utils.gpu")
    fake_gpu.GPUManager = type(
        "GPUManager", (), {"get_device_name": lambda self: "cpu", "is_cuda": lambda self: False}
    )
    sys.modules["detection.detector"] = fake_detector
    sys.modules["utils.gpu"] = fake_gpu

from pathlib import Path  # noqa: E402

from core import pipeline as pipeline_module  # noqa: E402
from input_sources.ip_camera import IPCameraCapture, validate_stream_url  # noqa: E402
from tracking.tracker import Track  # noqa: E402
from mjpeg_server import MJPEGServer  # noqa: E402


class FakeDetector:
    model_path = Path("yolo11n.pt")
    device = types.SimpleNamespace(type="cpu")

    def warmup(self, iterations=0):
        pass

    def cleanup(self):
        pass


class FakeTracker:
    """Returns one 'person' track per frame and counts frames."""

    enabled = True

    def __init__(self, detector=None, on_frame=None):
        self.frames = 0
        self.shapes = []
        self.on_frame = on_frame
        self.cleaned = False

    def process(self, frame):
        self.frames += 1
        self.shapes.append(frame.shape)
        x = 40 + 1.5 * self.frames  # never lands exactly on the x=100 test line
        if self.on_frame:
            self.on_frame(self.frames)
        return [Track(track_id=7, class_id=0, class_name="person", confidence=0.9,
                      x1=x, y1=50, x2=x + 80, y2=200, center_x=x + 40, center_y=125)]

    def reset(self):
        pass

    def cleanup(self):
        self.cleaned = True


class FakeGPU:
    def get_device_name(self):
        return "cpu"


@pytest.fixture
def make_pipeline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # logs/screenshots go to a temp dir
    for name in ("namedWindow", "imshow", "destroyAllWindows", "setMouseCallback"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(pipeline_module, "YOLODetector", FakeDetector)
    monkeypatch.setattr(pipeline_module, "GPUManager", FakeGPU)

    def build(on_frame=None):
        monkeypatch.setattr(
            pipeline_module, "ByteTracker", lambda detector=None: FakeTracker(detector, on_frame)
        )
        return pipeline_module.ProcessingPipeline()

    return build


def start_camera(url, **kw):
    options = dict(open_timeout=5, read_timeout=2, max_reconnect_attempts=1, reconnect_delay=0.05)
    options.update(kw)
    cam = IPCameraCapture(validate_stream_url(url), **options)
    cam.start()
    return cam


def kill_server(server):
    """Make the 'phone' vanish: stop streaming and close the listening socket."""
    server.stop_streaming.set()
    threading.Thread(target=server.httpd.shutdown, daemon=True).start()
    server.httpd.socket.close()


def test_ip_stream_frames_reach_pipeline_with_all_overlays_and_saved_video(make_pipeline, tmp_path):
    from analytics.zones import Zone

    out = tmp_path / "out" / "phone.mp4"
    with MJPEGServer(fps=40) as server:
        holder = {}

        def on_frame(n):
            if n == 5:  # a mouse click on the person selects them as the target
                holder["p"]._on_target_click(cv2.EVENT_LBUTTONDOWN, 125, 125, 0)
            if n == 40:
                kill_server(server)

        pipeline = holder["p"] = make_pipeline(on_frame=on_frame)
        tracker = pipeline.tracker
        # virtual counting line at x=100 and a restricted zone covering x>=110
        pipeline.entry_exit_counter.set_line((100, 0), (100, 240))
        pipeline.zone_manager.zones.clear()
        pipeline.zone_manager.enabled = True
        pipeline.zone_manager.add_zone(
            Zone(zone_id="z1", name="Restricted", points=[(110, 0), (320, 0), (320, 240), (110, 240)])
        )
        cam = start_camera(server.url("/video"))

        reason = pipeline.run_ip_camera(cam, display=False, save_path=out)

    assert reason == "stream_lost"                       # phone disappeared -> bounded, no hang
    assert tracker.frames >= 40
    assert all(shape == (240, 320, 3) for shape in tracker.shapes)  # real decoded frames
    assert pipeline.processed_frames == tracker.frames   # every frame went through process_frame
    # existing features received the phone tracks
    assert len(pipeline.trail_manager.get_trail(7)) > 5                  # motion trail
    assert pipeline.history_manager.get(7) is not None                   # history
    assert pipeline.target_tracker.target_id == 7                        # click-to-select
    counts = pipeline.entry_exit_counter.get_counts()
    assert counts["in"] + counts["out"] == 1                             # line crossing counted once
    assert pipeline.zone_manager.get_summary()["z1"]["total_entries"] == 1  # zone entry
    assert pipeline.fps.total_frames == tracker.frames                   # FPS counter ran
    # resources released
    assert pipeline.capture is None and pipeline.writer is None
    assert not cam._thread.is_alive() and not cam.isOpened()
    # annotated video was written and is readable
    assert out.exists()
    reader = cv2.VideoCapture(str(out))
    written = 0
    while reader.read()[0]:
        written += 1
    reader.release()
    assert written >= 30


def test_annotated_frame_contains_overlay(make_pipeline):
    pipeline = make_pipeline()
    frame = np.full((240, 320, 3), 40, np.uint8)
    pristine = frame.copy()  # the visualizer draws in place
    annotated, tracks = pipeline.process_frame(frame)
    assert len(tracks) == 1 and annotated.shape == pristine.shape
    assert not np.array_equal(annotated, pristine)  # box / label / ID / FPS drawn


def test_stream_lost_is_reported_not_hung_and_capture_released(make_pipeline):
    class DeadCam:
        is_live_stream = True
        stream = validate_stream_url("http://192.0.2.1:8080/video")
        failure_reason = "gone"
        released = False

        def isOpened(self): return True
        def read(self): return False, None
        def has_failed(self): return True
        def status_text(self): return "x"
        def get(self, p): return 0.0
        def release(self): self.released = True

    pipeline = make_pipeline()
    cam = DeadCam()
    assert pipeline.run_ip_camera(cam, display=False) == "stream_lost"
    assert cam.released and pipeline.capture is None


def test_temporary_outage_keeps_loop_alive_until_frames_return(make_pipeline):
    class FlakyCam:
        is_live_stream = True
        stream = validate_stream_url("http://192.0.2.1:8080/video")
        failure_reason = ""
        def __init__(self):
            self.script = [None, None, None, "f", None, "f", "end"]
            self.released = False
        def isOpened(self): return True
        def read(self):
            item = self.script.pop(0)
            if item == "f":
                return True, np.full((48, 64, 3), 90, np.uint8)
            return False, None
        def has_failed(self): return not self.script or self.script[0] == "end"
        def status_text(self): return "reconnecting"
        def get(self, p): return 0.0
        def release(self): self.released = True

    pipeline = make_pipeline()
    cam = FlakyCam()
    assert pipeline.run_ip_camera(cam, display=False) == "stream_lost"
    assert pipeline.processed_frames == 2  # frames after the outage were processed


def test_q_key_quits_live_stream_and_in_waiting_state(make_pipeline, monkeypatch):
    # (a) Q while frames are flowing
    monkeypatch.setattr(cv2, "waitKey", lambda *a: ord("q"))
    with MJPEGServer(fps=30) as server:
        pipeline = make_pipeline()
        cam = start_camera(server.url("/video"))
        assert pipeline.run_ip_camera(cam, display=True) == "quit"
        assert not cam.isOpened()

    # (b) Q while the camera is reconnecting (no frames)
    class WaitingCam:
        is_live_stream = True
        stream = validate_stream_url("http://192.0.2.1:8080/video")
        failure_reason = ""
        released = False
        def isOpened(self): return True
        def read(self): return False, None
        def has_failed(self): return False
        def status_text(self): return "Phone camera: connection lost, reconnecting (1/5)..."
        def get(self, p): return 0.0
        def release(self): self.released = True

    pipeline = make_pipeline()
    cam = WaitingCam()
    assert pipeline.run_ip_camera(cam, display=True) == "quit"
    assert cam.released


def test_writer_survives_resolution_change(make_pipeline, tmp_path):
    pipeline = make_pipeline()
    pipeline._writer_size = (320, 240)
    resized = pipeline._fit_to_writer(np.zeros((480, 640, 3), np.uint8))
    assert resized.shape == (240, 320, 3)
    same = np.zeros((240, 320, 3), np.uint8)
    assert pipeline._fit_to_writer(same) is same


def test_video_file_path_still_works(make_pipeline, tmp_path):
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for i in range(12):
        writer.write(np.full((120, 160, 3), i * 10, np.uint8))
    writer.release()

    pipeline = make_pipeline()
    pipeline.run_video(video, display=False)
    assert pipeline.processed_frames == 12
    assert pipeline.stop_reason == "ended"
    assert pipeline.capture is None


def test_image_path_still_works(make_pipeline, tmp_path):
    image = tmp_path / "pic.jpg"
    cv2.imwrite(str(image), np.full((120, 160, 3), 100, np.uint8))
    pipeline = make_pipeline()
    result = pipeline.run_image(image, display=False, save_path=tmp_path / "o" / "res.jpg")
    assert result.shape == (120, 160, 3) and (tmp_path / "o" / "res.jpg").exists()


def test_webcam_path_still_works_with_cv2_capture(make_pipeline, monkeypatch):
    """run_webcam uses a plain cv2.VideoCapture (not live-stream aware): EOF still ends the loop."""
    class FakeVC:
        def __init__(self, src): self.n = 5
        def isOpened(self): return True
        def set(self, *a): return True
        def get(self, p): return 0.0
        def read(self):
            if self.n:
                self.n -= 1
                return True, np.full((72, 96, 3), 50, np.uint8)
            return False, None
        def release(self): pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeVC)
    pipeline = make_pipeline()
    pipeline.run_webcam(0, display=False)
    assert pipeline.processed_frames == 5 and pipeline.stop_reason == "ended"
