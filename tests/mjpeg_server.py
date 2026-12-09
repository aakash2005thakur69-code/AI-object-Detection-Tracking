"""Tiny local MJPEG server used by the IP-camera tests (stands in for a phone app)."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


def make_jpeg(index: int, width: int = 320, height: int = 240) -> bytes:
    frame = np.full((height, width, 3), 40, dtype=np.uint8)
    cv2.rectangle(frame, (20 + index % 100, 40), (120 + index % 100, 200), (0, 200, 0), -1)
    cv2.putText(frame, str(index), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


class MJPEGServer:
    """Serves /video as multipart MJPEG, /page as HTML, anything else 404, /secure needs auth."""

    def __init__(self, fps: float = 20.0, max_frames: int | None = None):
        self.fps = fps
        self.max_frames = max_frames
        self.stop_streaming = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence
                pass

            def do_GET(self):
                if self.path == "/page":
                    body = b"<html><body>camera</body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/secure":
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path != "/video":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                i = 0
                try:
                    while not outer.stop_streaming.is_set():
                        jpg = make_jpeg(i)
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                        self.wfile.write(jpg + b"\r\n")
                        self.wfile.flush()
                        i += 1
                        if outer.max_frames is not None and i >= outer.max_frames:
                            return  # close the connection (simulates the phone dropping)
                        time.sleep(1.0 / outer.fps)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def url(self, path: str = "/video") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_streaming.set()
        self.httpd.shutdown()
        self.httpd.server_close()
