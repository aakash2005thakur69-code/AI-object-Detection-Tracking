"""
AI Object Detection and Multi-Object Tracking System
Module: Phone / Network IP Camera Input

Everything needed to read a live HTTP/MJPEG or RTSP stream (for example the
URL shown by an Android "IP Camera" app) and hand frames to the existing
pipeline. This module only *acquires* frames; detection, tracking, analytics
and drawing stay untouched.

Design
------
* `validate_stream_url()` cleans and checks the URL the user pastes at runtime.
* `IPCameraCapture` mimics the small part of `cv2.VideoCapture` that the
  pipeline uses (`isOpened`, `read`, `get`, `set`, `release`). A background
  thread keeps reading, so the detection loop always receives the *newest*
  frame instead of a growing backlog (no latency build-up), and a slow or
  stalled network can never freeze the UI loop.
* Dropped connections are retried a bounded number of times; afterwards the
  capture reports a permanent failure so the application can ask the user.
* `diagnose_failure()` turns "could not open" into a specific, actionable
  message (bad host, refused port, timeout, wrong path, login required...).
"""

from __future__ import annotations

import http.client
import ipaddress
import os
import re
import socket
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable
from urllib.parse import urlsplit

import cv2
import numpy as np

from utils.logger import ProjectLogger

ALLOWED_SCHEMES = ("http", "https", "rtsp")
DEFAULT_PORTS = {"http": 80, "https": 443, "rtsp": 554}


# ----------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------
class InvalidStreamURL(ValueError):
    """The pasted URL is empty or malformed. The message explains the fix."""


class StreamConnectionError(RuntimeError):
    """The stream could not be opened or delivered no frames."""


# ----------------------------------------------------------------------
# URL handling
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class StreamURL:
    """A validated stream URL."""

    url: str
    scheme: str
    host: str
    port: int
    notice: str | None = None  # e.g. "http:// was added"

    @property
    def display(self) -> str:
        return redact_url(self.url)


def redact_url(url: str) -> str:
    """Hide any password in `user:password@host` so it never reaches logs/screens."""
    try:
        parts = urlsplit(url)
        if parts.password is None:
            return url
        host = parts.hostname or ""
        if ":" in host:  # IPv6 literal
            host = f"[{host}]"
        if parts.port is not None:
            host = f"{host}:{parts.port}"
        user = parts.username or ""
        return parts._replace(netloc=f"{user}:***@{host}").geturl()
    except ValueError:
        return url


def is_stream_url(text: str | None) -> bool:
    """True if `text` starts with a supported network-stream scheme."""
    if not text:
        return False
    return text.strip().strip("\"'<>").lower().startswith(
        tuple(f"{scheme}://" for scheme in ALLOWED_SCHEMES)
    )


def validate_stream_url(raw: str | None) -> StreamURL:
    """
    Clean and validate a stream URL typed or pasted by the user.

    The URL is used exactly as given (no path is invented). Only surrounding
    whitespace/quotes/angle brackets are removed, and `http://` is added when
    the scheme is missing (the user is told). Raises `InvalidStreamURL` with a
    message that explains how to fix the input.
    """

    if raw is None or not raw.strip():
        raise InvalidStreamURL(
            "No URL entered. Copy the full address shown by your phone's IP "
            "camera app, e.g. http://192.168.1.25:8080/video"
        )

    text = raw.strip().strip("\"'<>").strip()

    if not text:
        raise InvalidStreamURL("The URL is empty after removing quotes.")

    if any(ch.isspace() for ch in text):
        raise InvalidStreamURL(
            "The URL contains spaces. Paste only the address, with nothing "
            "before or after it."
        )

    notice = None

    if "://" not in text:
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:/", text):
            raise InvalidStreamURL(
                "The URL looks malformed: the protocol must be followed by '://', "
                "e.g. http://192.168.1.25:8080/video"
            )
        text = "http://" + text
        notice = "No protocol given, so 'http://' was added."

    try:
        parts = urlsplit(text)
        port = parts.port  # raises ValueError for an invalid port
    except ValueError:
        raise InvalidStreamURL(
            "The URL is malformed or its port is not a number between 1 and "
            "65535. Check it against the address shown in the phone app."
        ) from None

    scheme = parts.scheme.lower()

    if scheme not in ALLOWED_SCHEMES:
        raise InvalidStreamURL(
            f"Unsupported protocol '{scheme}://'. Supported: http://, "
            "https:// (MJPEG) and rtsp://."
        )

    host = parts.hostname
    if not host:
        raise InvalidStreamURL(
            "The URL has no host. Expected something like "
            f"{scheme}://192.168.1.25:8080/video"
        )

    if host in ("0.0.0.0", "::"):
        raise InvalidStreamURL(
            "0.0.0.0 is not a reachable camera address. Use the phone's IP "
            "address shown in the app (usually 192.168.x.x or 10.x.x.x)."
        )

    return StreamURL(
        url=text,
        scheme=scheme,
        host=host,
        port=port if port is not None else DEFAULT_PORTS[scheme],
        notice=notice,
    )


def non_local_warning(stream: StreamURL) -> str | None:
    """A gentle warning if the host is a public IP (stream should be on your LAN)."""
    try:
        address = ipaddress.ip_address(stream.host)
    except ValueError:
        return None
    if address.is_private or address.is_loopback or address.is_link_local:
        return None
    return (
        f"{stream.host} is not a local-network address. Phone cameras are "
        "normally reached on your own Wi-Fi (192.168.x.x / 10.x.x.x / 172.16-31.x.x)."
    )


# ----------------------------------------------------------------------
# Failure diagnosis (runs only AFTER an open attempt failed)
# ----------------------------------------------------------------------
def _resolve(host: str, timeout: float) -> bool:
    """DNS lookup bounded by `timeout` (getaddrinfo itself cannot be timed out)."""
    result: list[bool] = []

    def worker() -> None:
        try:
            socket.getaddrinfo(host, None)
            result.append(True)
        except OSError:
            result.append(False)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout)
    return bool(result and result[0])


def diagnose_failure(stream: StreamURL, timeout: float = 4.0) -> str:
    """
    Explain *why* a stream could not be opened, using plain sockets/HTTP.
    Only called after the real open failed, so it never competes with the
    video connection of single-client camera apps.
    """

    if not _resolve(stream.host, timeout):
        return (
            f"Host '{stream.host}' could not be found. Check the IP address "
            "for typos and make sure the laptop is on the same Wi-Fi as the phone."
        )

    try:
        sock = socket.create_connection((stream.host, stream.port), timeout=timeout)
        sock.close()
    except ConnectionRefusedError:
        return (
            f"{stream.host}:{stream.port} refused the connection. The camera "
            "server is probably not started, or the port number is wrong."
        )
    except socket.timeout:
        return (
            f"Timed out connecting to {stream.host}:{stream.port}. The phone is "
            "not reachable: check both devices are on the same Wi-Fi, that the "
            "router does not isolate clients ('AP/client isolation'), and that "
            "no firewall/VPN is blocking the connection."
        )
    except OSError as exc:
        return (
            f"Network error reaching {stream.host}:{stream.port} ({exc.strerror or exc}). "
            "Check that the laptop and phone are on the same network."
        )

    if stream.scheme in ("http", "https"):
        hint = _diagnose_http(stream, timeout)
        if hint:
            return hint

    path_hint = ""
    if urlsplit(stream.url).path in ("", "/"):
        path_hint = (
            " The URL has no path; most apps need the full stream address "
            "(e.g. .../video), exactly as the app displays it."
        )
    return (
        f"The server at {stream.host}:{stream.port} is reachable but did not "
        "deliver a decodable video stream." + path_hint +
        " Make sure you pasted the *video stream* URL (not the app's web page) "
        "and that the stream is MJPEG (http) or RTSP."
    )


def _diagnose_http(stream: StreamURL, timeout: float) -> str | None:
    """Look at the HTTP status/content type of the URL (headers only)."""
    parts = urlsplit(stream.url)
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    conn_cls = http.client.HTTPSConnection if stream.scheme == "https" else http.client.HTTPConnection
    conn = None
    try:
        conn = conn_cls(stream.host, stream.port, timeout=timeout)
        conn.request("GET", target, headers={"User-Agent": "ai-detect/1.0"})
        response = conn.getresponse()
        status = response.status
        content_type = (response.getheader("Content-Type") or "").lower()
    except (OSError, http.client.HTTPException):
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - best effort
                pass

    if status in (401, 403):
        return (
            f"The camera server answered HTTP {status}: it needs a username/"
            "password. Use http://user:password@host:port/path."
        )
    if status == 404:
        return (
            "The camera server answered HTTP 404: the path in the URL is wrong. "
            "Copy the exact stream address shown in the app."
        )
    if status >= 400:
        return f"The camera server answered HTTP {status}. Re-check the URL in the app."
    if "text/html" in content_type:
        return (
            "That URL returns a web page, not a video stream. Use the video "
            "stream address shown in the app (often ends in /video or /videofeed)."
        )
    return None


# ----------------------------------------------------------------------
# Capture wrapper
# ----------------------------------------------------------------------
class StreamState(Enum):
    CONNECTING = "connecting"
    STREAMING = "streaming"
    RECONNECTING = "reconnecting"
    FAILED = "failed"
    STOPPED = "stopped"


def _default_capture_factory(url: str, open_ms: int, read_ms: int) -> cv2.VideoCapture:
    """Open `url` with FFmpeg and bounded open/read timeouts (falls back gracefully)."""
    if url.lower().startswith("rtsp"):
        # TCP is far more reliable than UDP over Wi-Fi (no garbled/lost packets).
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

    try:
        capture = cv2.VideoCapture(
            url,
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_ms],
        )
        if capture.isOpened():
            return capture
        capture.release()
    except (cv2.error, TypeError, AttributeError):
        pass

    return cv2.VideoCapture(url)  # let OpenCV pick any backend that works


class IPCameraCapture:
    """
    A `cv2.VideoCapture`-like object for a network camera that always
    returns the latest frame and survives short network drops.

    Marker attribute `is_live_stream` lets the pipeline treat a failed
    `read()` as "waiting for the camera" unless `has_failed()` is True.
    """

    is_live_stream = True

    def __init__(
        self,
        stream: StreamURL,
        *,
        open_timeout: float = 8.0,
        read_timeout: float = 5.0,
        max_reconnect_attempts: int = 5,
        reconnect_delay: float = 1.0,
        capture_factory: Callable[[str, int, int], "cv2.VideoCapture"] | None = None,
    ) -> None:
        self.stream = stream
        self.open_timeout = open_timeout
        self.read_timeout = read_timeout
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_delay = reconnect_delay
        self._factory = capture_factory or _default_capture_factory
        self.logger = ProjectLogger.get_logger()

        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._state = StreamState.STOPPED
        self._latest: np.ndarray | None = None
        self._seq = 0              # frames received
        self._delivered_seq = 0    # last frame handed to read()
        self._dropped = 0          # frames replaced before being read
        self._size = (0, 0)
        self._source_fps = 0.0
        self._reconnect_attempt = 0
        self._failure_reason = ""
        self._last_progress = time.monotonic()

    # -- public state --------------------------------------------------
    @property
    def state(self) -> StreamState:
        return self._state

    @property
    def failure_reason(self) -> str:
        return self._failure_reason

    @property
    def reconnect_attempt(self) -> int:
        return self._reconnect_attempt

    @property
    def frames_received(self) -> int:
        return self._seq

    @property
    def frames_dropped(self) -> int:
        return self._dropped

    def has_failed(self) -> bool:
        """True once the stream is permanently lost (retries exhausted / hung)."""
        self._check_watchdog()
        return self._state in (StreamState.FAILED, StreamState.STOPPED)

    def status_text(self) -> str:
        if self._state is StreamState.RECONNECTING:
            return (
                f"Phone camera: connection lost, reconnecting "
                f"({self._reconnect_attempt}/{self.max_reconnect_attempts})..."
            )
        if self._state is StreamState.CONNECTING:
            return "Phone camera: connecting..."
        if self._state is StreamState.FAILED:
            return "Phone camera: connection lost."
        return "Phone camera: waiting for frames..."

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        """
        Connect and wait for the first frame (bounded by `open_timeout`).
        Raises `StreamConnectionError` (with a diagnosis) on failure; on
        failure everything is released.
        """
        if self._thread is not None:
            raise RuntimeError("IPCameraCapture already started.")

        self._state = StreamState.CONNECTING
        self._last_progress = time.monotonic()
        self._thread = threading.Thread(
            target=self._reader_loop, name="ip-camera-reader", daemon=True
        )
        self._thread.start()

        deadline = time.monotonic() + self.open_timeout + self.read_timeout + 1.0
        try:
            with self._cond:
                while self._seq == 0 and self._state is StreamState.CONNECTING:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(min(remaining, 0.1))
                connected = self._seq > 0
        except BaseException:  # e.g. Ctrl+C while connecting
            self.release()
            raise

        if not connected:
            self.release()
            reason = diagnose_failure(self.stream)
            self._failure_reason = reason
            raise StreamConnectionError(reason)

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture
        return self._state in (StreamState.STREAMING, StreamState.RECONNECTING)

    def read(self, wait: float = 0.1) -> tuple[bool, np.ndarray | None]:
        """
        Return `(True, newest_frame)` or `(False, None)` if no *new* frame
        arrived within `wait` seconds (caller decides whether to keep waiting,
        see `has_failed()`). Never blocks longer than `wait`.
        """
        self._check_watchdog()
        with self._cond:
            if self._seq == self._delivered_seq:
                self._cond.wait(wait)
            if self._seq != self._delivered_seq and self._latest is not None:
                frame = self._latest
                self._delivered_seq = self._seq
                return True, frame
        return False, None

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._size[0])
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._size[1])
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self._source_fps)
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        return False  # remote camera settings are controlled in the phone app

    def release(self) -> None:
        """Stop the reader thread and release the underlying capture. Idempotent."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self.read_timeout + 2.0)
        with self._cond:
            if self._state is not StreamState.FAILED:
                self._state = StreamState.STOPPED
            self._latest = None
            self._cond.notify_all()
        if self._seq:
            self.logger.info(
                "IP camera closed: %d frame(s) received, %d skipped to stay real-time.",
                self._seq, self._dropped,
            )

    # -- internals -----------------------------------------------------
    def _check_watchdog(self) -> None:
        """Declare failure if the reader is stuck inside a blocking call for too long."""
        if self._state in (StreamState.FAILED, StreamState.STOPPED):
            return
        limit = self.open_timeout + self.read_timeout + 5.0
        if time.monotonic() - self._last_progress > limit:
            self._failure_reason = "The camera stream stopped responding."
            self._state = StreamState.FAILED
            self._stop.set()

    def _open_and_prime(self) -> "cv2.VideoCapture | None":
        """Open the stream and confirm a real frame can be read; else None."""
        capture = None
        try:
            capture = self._factory(
                self.stream.url,
                int(self.open_timeout * 1000),
                int(self.read_timeout * 1000),
            )
            if capture is None or not capture.isOpened():
                self._safe_release(capture)
                return None
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                self._safe_release(capture)
                return None
            self._store(frame, capture)
            return capture
        except Exception as exc:  # noqa: BLE001 - never let the thread die silently
            self.logger.warning("IP camera open error: %s", exc)
            self._safe_release(capture)
            return None

    @staticmethod
    def _safe_release(capture) -> None:
        if capture is not None:
            try:
                capture.release()
            except Exception:  # noqa: BLE001
                pass

    def _store(self, frame: np.ndarray, capture=None) -> None:
        with self._cond:
            if self._seq > self._delivered_seq:
                self._dropped += 1
            self._latest = frame
            self._seq += 1
            self._size = (frame.shape[1], frame.shape[0])
            if capture is not None and self._seq == 1:
                try:
                    fps = float(capture.get(cv2.CAP_PROP_FPS))
                    self._source_fps = fps if 0 < fps < 240 else 0.0
                except Exception:  # noqa: BLE001
                    self._source_fps = 0.0
            if self._state is not StreamState.FAILED:
                self._state = StreamState.STREAMING
            self._reconnect_attempt = 0
            self._last_progress = time.monotonic()
            self._cond.notify_all()

    def _reader_loop(self) -> None:
        capture = None
        try:
            capture = self._open_and_prime()
            if capture is None:
                # The very first connection failed: report it to start().
                with self._cond:
                    if self._state is StreamState.CONNECTING:
                        self._state = StreamState.FAILED
                    self._cond.notify_all()
                return

            last_frame_time = time.monotonic()
            while not self._stop.is_set():
                ok, frame = capture.read()
                self._last_progress = time.monotonic()
                if ok and frame is not None and frame.size:
                    self._store(frame)
                    last_frame_time = time.monotonic()
                    continue

                if time.monotonic() - last_frame_time < self.read_timeout and not self._stop.is_set():
                    time.sleep(0.02)  # brief hiccup: try again
                    continue

                self.logger.warning("IP camera stream interrupted; reconnecting.")
                self._safe_release(capture)
                capture = self._reconnect()
                if capture is None:
                    return
                last_frame_time = time.monotonic()
        finally:
            self._safe_release(capture)
            with self._cond:
                self._cond.notify_all()

    def _reconnect(self) -> "cv2.VideoCapture | None":
        """Bounded reconnect attempts; returns a primed capture or None (state FAILED)."""
        for attempt in range(1, self.max_reconnect_attempts + 1):
            if self._stop.is_set():
                return None
            with self._cond:
                self._state = StreamState.RECONNECTING
                self._reconnect_attempt = attempt
            self._last_progress = time.monotonic()

            if self._stop.wait(min(self.reconnect_delay * attempt, 5.0)):
                return None

            capture = self._open_and_prime()
            if capture is not None:
                self.logger.info("IP camera reconnected (attempt %d).", attempt)
                return capture
            self._last_progress = time.monotonic()

        with self._cond:
            self._failure_reason = (
                f"Lost the connection to the phone camera and {self.max_reconnect_attempts} "
                "reconnect attempts failed."
            )
            self._state = StreamState.FAILED
            self._cond.notify_all()
        return None

    def __enter__(self) -> "IPCameraCapture":
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()
