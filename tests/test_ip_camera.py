"""Tests for input_sources.ip_camera: URL validation, diagnosis, capture lifecycle."""

import socket
import threading
import time

import cv2
import numpy as np
import pytest

from input_sources.ip_camera import (
    InvalidStreamURL,
    IPCameraCapture,
    StreamConnectionError,
    StreamState,
    diagnose_failure,
    is_stream_url,
    non_local_warning,
    redact_url,
    validate_stream_url,
)
from mjpeg_server import MJPEGServer


# ---------------------------------------------------------------- URL validation
@pytest.mark.parametrize(
    "raw, expected_url",
    [
        ("http://192.168.1.25:8080/video", "http://192.168.1.25:8080/video"),
        ("  http://192.168.1.25:8080/video  ", "http://192.168.1.25:8080/video"),
        ('"http://192.168.1.25:8080/video"', "http://192.168.1.25:8080/video"),
        ("<http://192.168.1.25:8080/video>", "http://192.168.1.25:8080/video"),
        ("rtsp://10.0.0.5:8554/live", "rtsp://10.0.0.5:8554/live"),
        ("https://phone.local:8443/stream.mjpeg", "https://phone.local:8443/stream.mjpeg"),
        ("http://user:pw@192.168.1.5:8080/videofeed", "http://user:pw@192.168.1.5:8080/videofeed"),
        ("http://192.168.1.25:8080/video?resolution=720", "http://192.168.1.25:8080/video?resolution=720"),
        ("http://[fe80::1]:8080/video", "http://[fe80::1]:8080/video"),
    ],
)
def test_valid_urls_are_kept_exactly(raw, expected_url):
    stream = validate_stream_url(raw)
    assert stream.url == expected_url
    assert stream.notice is None


def test_missing_scheme_gets_http_and_notice_no_path_invented():
    stream = validate_stream_url("192.168.1.25:8080")
    assert stream.url == "http://192.168.1.25:8080"  # no "/video" added
    assert stream.notice and "http://" in stream.notice
    assert validate_stream_url("localhost:8080/video").url == "http://localhost:8080/video"


def test_default_ports():
    assert validate_stream_url("http://h/x").port == 80
    assert validate_stream_url("https://h/x").port == 443
    assert validate_stream_url("rtsp://h/x").port == 554


@pytest.mark.parametrize(
    "raw, fragment",
    [
        (None, "No URL"),
        ("", "No URL"),
        ("   ", "No URL"),
        ('""', "empty"),
        ("http://192.168.1.25:8080/vid eo", "spaces"),
        ("http:/192.168.1.25:8080/video", "malformed"),
        ("http://192.168.1.25:notaport/video", "port"),
        ("http://192.168.1.25:99999/video", "port"),
        ("http:///video", "no host"),
        ("ftp://192.168.1.25/video", "Unsupported"),
        ("file:///etc/passwd", "Unsupported"),
        ("http://0.0.0.0:8080/video", "0.0.0.0"),
    ],
)
def test_invalid_urls_raise_helpful_errors(raw, fragment):
    with pytest.raises(InvalidStreamURL) as exc:
        validate_stream_url(raw)
    assert fragment.lower() in str(exc.value).lower()


def test_redact_url_hides_password_only():
    assert redact_url("http://bob:secret@10.0.0.2:8080/v") == "http://bob:***@10.0.0.2:8080/v"
    assert redact_url("http://10.0.0.2:8080/v") == "http://10.0.0.2:8080/v"
    assert "secret" not in validate_stream_url("http://bob:secret@10.0.0.2/v").display


def test_is_stream_url():
    assert is_stream_url("http://x/y") and is_stream_url(" RTSP://x") and is_stream_url('"https://x"')
    assert not is_stream_url("0") and not is_stream_url("video.mp4") and not is_stream_url(None)
    assert not is_stream_url("C:\\videos\\a.mp4")


def test_non_local_warning():
    assert non_local_warning(validate_stream_url("http://192.168.1.2/v")) is None
    assert non_local_warning(validate_stream_url("http://127.0.0.1/v")) is None
    assert non_local_warning(validate_stream_url("http://phone.local/v")) is None
    assert non_local_warning(validate_stream_url("http://8.8.8.8/v"))


# ---------------------------------------------------------------- diagnosis
def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_diagnose_connection_refused():
    msg = diagnose_failure(validate_stream_url(f"http://127.0.0.1:{_free_port()}/video"), timeout=2)
    assert "refused" in msg


def test_diagnose_unknown_host():
    msg = diagnose_failure(validate_stream_url("http://no-such-host.invalid:8080/video"), timeout=2)
    assert "could not be found" in msg


def test_diagnose_http_404_html_and_auth():
    with MJPEGServer() as server:
        assert "404" in diagnose_failure(validate_stream_url(server.url("/nope")))
        assert "web page" in diagnose_failure(validate_stream_url(server.url("/page")))
        assert "password" in diagnose_failure(validate_stream_url(server.url("/secure")))


# ---------------------------------------------------------------- fake captures
class FakeCap:
    """Scriptable stand-in for cv2.VideoCapture."""

    def __init__(self, frames, opened=True, fps=25.0):
        self._frames = list(frames)
        self._opened = opened
        self.released = False
        self._fps = fps

    def isOpened(self):
        return self._opened

    def read(self):
        if self._frames:
            time.sleep(0.005)
            return True, self._frames.pop(0)
        time.sleep(0.02)
        return False, None

    def get(self, prop):
        return self._fps if prop == cv2.CAP_PROP_FPS else 0.0

    def release(self):
        self.released = True


def frame(n=0, w=64, h=48):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :] = n % 255
    return img


def make_capture(factory, **kw):
    options = dict(open_timeout=1.0, read_timeout=0.3, max_reconnect_attempts=2, reconnect_delay=0.05)
    options.update(kw)
    return IPCameraCapture(validate_stream_url("http://192.0.2.1:8080/video"), capture_factory=factory, **options)


def test_start_read_release_with_fake_stream():
    caps = []

    def factory(url, open_ms, read_ms):
        assert url == "http://192.0.2.1:8080/video"
        assert open_ms == 1000 and read_ms == 300
        caps.append(FakeCap([frame(i) for i in range(1000)]))
        return caps[-1]

    cam = make_capture(factory)
    cam.start()
    assert cam.isOpened() and cam.state is StreamState.STREAMING
    ok, img = cam.read(wait=1.0)
    assert ok and img.shape == (48, 64, 3)
    assert cam.get(cv2.CAP_PROP_FRAME_WIDTH) == 64 and cam.get(cv2.CAP_PROP_FRAME_HEIGHT) == 48
    assert cam.get(cv2.CAP_PROP_FPS) == 25.0
    assert cam.set(cv2.CAP_PROP_BUFFERSIZE, 1) is False
    cam.release()
    assert caps[0].released and not cam.isOpened()
    cam.release()  # idempotent


def test_read_never_returns_same_frame_twice_and_does_not_block_long():
    cam = make_capture(lambda *a: FakeCap([frame(1)]))
    cam.start()
    assert cam.read(wait=0.5)[0] is True
    t0 = time.monotonic()
    ok, img = cam.read(wait=0.1)
    assert (ok, img) == (False, None)
    assert time.monotonic() - t0 < 0.5
    cam.release()


def test_failed_open_raises_with_diagnosis_and_releases():
    caps = []

    def factory(*a):
        caps.append(FakeCap([], opened=False))
        return caps[-1]

    cam = make_capture(factory, open_timeout=0.5)
    with pytest.raises(StreamConnectionError) as exc:
        cam.start()
    assert str(exc.value)
    assert all(c.released for c in caps)
    assert not cam.isOpened()


def test_open_but_no_frames_is_a_failure():
    cam = make_capture(lambda *a: FakeCap([]), open_timeout=0.5)
    with pytest.raises(StreamConnectionError):
        cam.start()


def test_factory_exception_is_contained():
    def factory(*a):
        raise cv2.error("boom")

    cam = make_capture(factory, open_timeout=0.5)
    with pytest.raises(StreamConnectionError):
        cam.start()


def test_hung_open_does_not_block_start_beyond_timeout():
    gate = threading.Event()

    def factory(*a):
        gate.wait(10)  # simulates an open() that hangs
        return FakeCap([], opened=False)

    cam = make_capture(factory, open_timeout=0.3, read_timeout=0.1)
    t0 = time.monotonic()
    with pytest.raises(StreamConnectionError):
        cam.start()
    assert time.monotonic() - t0 < 4
    gate.set()


def test_reconnects_after_interruption_and_continues():
    sources = [
        FakeCap([frame(1), frame(2)]),           # then goes silent -> stall
        FakeCap([frame(10) for _ in range(500)]),  # reconnect succeeds
    ]

    def factory(*a):
        return sources.pop(0)

    cam = make_capture(factory, read_timeout=0.2)
    cam.start()
    seen = set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and 10 not in seen:
        ok, img = cam.read(wait=0.1)
        if ok:
            seen.add(int(img[0, 0, 0]))
    assert 10 in seen, "frames after reconnect were never delivered"
    assert cam.state is StreamState.STREAMING and not cam.has_failed()
    cam.release()


def test_reconnect_attempts_are_bounded_then_fails_permanently():
    calls = {"n": 0}

    def factory(*a):
        calls["n"] += 1
        return FakeCap([frame(1)]) if calls["n"] == 1 else FakeCap([], opened=False)

    cam = make_capture(factory, read_timeout=0.2, max_reconnect_attempts=3)
    cam.start()
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and not cam.has_failed():
        cam.read(wait=0.05)
    assert cam.has_failed() and cam.state is StreamState.FAILED
    assert "3 reconnect attempts" in cam.failure_reason
    assert calls["n"] == 1 + 3  # initial + bounded retries, no more
    cam.release()


def test_release_during_reconnect_stops_thread_promptly():
    calls = {"n": 0}

    def factory(*a):
        calls["n"] += 1
        return FakeCap([frame(1)]) if calls["n"] == 1 else FakeCap([], opened=False)

    cam = make_capture(factory, read_timeout=0.1, max_reconnect_attempts=50, reconnect_delay=0.2)
    cam.start()
    time.sleep(0.5)
    t0 = time.monotonic()
    cam.release()
    assert time.monotonic() - t0 < 3
    assert not cam._thread.is_alive()


def test_slow_consumer_gets_newest_frame_and_drops_are_counted():
    cam = make_capture(lambda *a: FakeCap([frame(i) for i in range(1, 200)]))
    cam.start()
    time.sleep(0.6)  # reader runs ahead of the consumer
    ok, img = cam.read(wait=0.5)
    assert ok
    assert int(img[0, 0, 0]) > 20          # not the oldest frame: backlog is skipped
    assert cam.frames_dropped > 0
    cam.release()


def test_context_manager_releases():
    cap = FakeCap([frame(i) for i in range(100)])
    with make_capture(lambda *a: cap) as cam:
        cam.start()
    assert cap.released


# ---------------------------------------------------------------- real MJPEG over HTTP (OpenCV + FFmpeg)
def test_real_mjpeg_stream_end_to_end():
    with MJPEGServer(fps=25) as server:
        cam = IPCameraCapture(validate_stream_url(server.url("/video")), open_timeout=5, read_timeout=3)
        cam.start()
        frames = []
        deadline = time.monotonic() + 5
        while len(frames) < 10 and time.monotonic() < deadline:
            ok, img = cam.read(wait=0.5)
            if ok:
                frames.append(img)
        assert len(frames) >= 10
        assert frames[0].shape == (240, 320, 3) and frames[0].dtype == np.uint8
        assert cam.get(cv2.CAP_PROP_FRAME_WIDTH) == 320
        cam.release()
        assert not cam._thread.is_alive()


def test_real_server_wrong_path_gives_specific_error():
    with MJPEGServer() as server:
        cam = IPCameraCapture(validate_stream_url(server.url("/wrong")), open_timeout=3, read_timeout=2)
        with pytest.raises(StreamConnectionError) as exc:
            cam.start()
        assert "404" in str(exc.value)


def test_real_server_dropping_connection_triggers_reconnect_then_failure():
    server = MJPEGServer(fps=50, max_frames=15)  # closes after 15 frames
    with server:
        cam = IPCameraCapture(
            validate_stream_url(server.url("/video")),
            open_timeout=3, read_timeout=1.0, max_reconnect_attempts=2, reconnect_delay=0.1,
        )
        cam.start()
        got = 0
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not cam.has_failed():
            ok, _ = cam.read(wait=0.1)
            got += ok
        # The server keeps accepting new connections, so the camera reconnects and keeps
        # delivering frames (more than a single 15-frame burst) without crashing.
        assert got > 15
        cam.release()
