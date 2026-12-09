# AI-Based Real-Time Object Detection and Multi-Object Tracking

A real-time computer vision system that performs object detection using
**YOLO11 Nano** and multi-object tracking using **ByteTrack**. Runs on
webcam, video files, and still images, with CUDA/FP16 acceleration tuned
for a 4GB laptop GPU (RTX 3050) + Ryzen 7 + 12GB RAM budget.

## Features

- Real-time object detection (YOLO11n)
- Multi-object tracking with persistent IDs (ByteTrack)
- Webcam, **phone IP camera (HTTP/MJPEG or RTSP)**, video file, and image input modes
- Interactive source menu; the phone stream URL is pasted at runtime (never hard-coded)
- Optional annotated video/image/screenshot output
- GPU acceleration with automatic CPU fallback, FP16 inference
- Fully configuration-driven (`configs/config.yaml`)
- FPS + inference-time monitoring, structured logging to file and console
- **Target person tracking** — click a person to lock/follow their track ID
- **Motion trails** — fading, per-ID trails for every tracked object
- **Entry/exit counter** — a virtual line with directional IN/OUT counts
- **Restricted zones** — polygon zones with live occupancy + alerts
- **Interactive zone editor** — draw, drag, delete, save/load zones (JSON)
- **Object history** — per-ID trajectory, distance travelled, average speed
- **Event logger** — structured events for target/entry/exit/zone activity
- Unit-tested core modules

## Project Structure

```
AI-Object-Detection-Tracking1/
├── configs/config.yaml        # All runtime configuration
├── src/
│   ├── main.py                 # CLI entry point
│   ├── core/
│   │   ├── config.py           # Singleton YAML config manager
│   │   └── pipeline.py         # Orchestrates preprocess -> detect/track -> features -> render
│   ├── input_sources/
│   │   ├── ip_camera.py        # URL validation, threaded IP-camera capture, reconnect, diagnosis
│   │   └── selector.py         # Terminal menu + URL prompt / retry flow
│   ├── detection/detector.py   # YOLO11 model wrapper
│   ├── tracking/
│   │   ├── tracker.py          # ByteTrack wrapper (Track dataclass)
│   │   ├── target_tracker.py   # Click-to-lock single-person tracking
│   │   ├── trail_manager.py    # Per-ID motion trail data
│   │   └── history.py          # Per-ID trajectory/statistics history
│   ├── analytics/
│   │   ├── line.py             # Counting-line geometry
│   │   ├── counter.py          # Entry/exit IN/OUT counting
│   │   ├── zones.py            # Polygon restricted zones + JSON storage
│   │   └── events.py           # Structured event logging
│   ├── zones/zone_editor.py    # Interactive polygon zone editor
│   ├── preprocessing/preprocess.py
│   ├── visualization/
│   │   ├── draw.py             # Bounding boxes, labels, FPS/HUD overlay
│   │   ├── overlays.py         # Trails, target lock, zones, counting line
│   │   └── colors.py           # Deterministic per-track color palette
│   └── utils/                  # fps.py, gpu.py, logger.py, mouse_handler.py, trails.py
├── tests/                      # pytest unit tests
├── outputs/                    # logs/, videos/, screenshots/, frames/
└── setup.py
```

## Installation

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
# or, for an editable install with a console-script entry point:
pip install -e .
```

## Usage

```bash
# Interactive menu: 1 Webcam, 2 Phone IP Camera, 3 Video File, 4 Static Image
python src/main.py

# Skip the menu and use the webcam from configs/config.yaml
python src/main.py --no-menu

# Phone camera without the menu (URL exactly as shown by the app)
python src/main.py --ip-camera http://192.168.1.25:8080/video

# A specific webcam index
python src/main.py --source 0

# A video file, saving the annotated result
python src/main.py --source path/to/video.mp4 --save outputs/videos/result.mp4

# A single image, saving the annotated result, no display window
python src/main.py --source photo.jpg --save outputs/frames/photo_out.jpg --no-display

# A custom config file
python src/main.py --config configs/my_config.yaml
```

### Controls (webcam / video window)

| Key / Mouse   | Action                                                          |
|---------------|------------------------------------------------------------------|
| Q             | Quit                                                              |
| R             | Reset tracker statistics (use A to reset everything)              |
| P             | Print current FPS to the log                                      |
| S             | Save a screenshot of the current view                             |
| Left Click    | Select the nearest person as the tracking target                  |
| T             | Deselect the current target                                       |
| L             | Enter line-edit mode; click two points to set the counting line   |
| Z             | Toggle the interactive zone editor                                |
| V             | Save zones to disk (`configs/zones.json`)                         |
| C             | Clear all zones                                                   |
| K             | Clear the counting line (and zero IN/OUT)                         |
| X             | Reset IN/OUT counts, keep the line                                |
| U             | Zone editor: undo the last point being drawn                      |
| D             | Delete the most recently created zone                             |
| M             | Clear motion trails                                               |
| A             | Reset all runtime statistics                                      |
| Esc           | Cancel a half-drawn line/polygon (or deselect the target)         |

While the zone editor (`Z`) is active: left click adds a point, right
click finishes the current polygon (or deletes a point if clicked on
one), and left-click-drag on a point moves it.

## Using your Android phone as the camera

1. Put the phone and the laptop on the **same Wi-Fi network** (internet access is not needed).
2. Open your IP-camera app on the phone and **start the server**. The app shows a URL such as
   `http://192.168.1.25:8080/video` (the address and path differ per app and per session).
3. On the laptop run `python src/main.py`, type `2` (Phone IP Camera) and paste the URL when asked:

   ```
   Select input source:
   1. Laptop Webcam
   2. Phone IP Camera
   3. Video File
   4. Static Image

   Enter choice: 2

   Paste your phone's IP camera stream URL
   > http://192.168.1.25:8080/video

   Connecting to phone camera...
   Connection successful.

   Starting real-time detection and tracking...
   Press Q to quit.
   ```
4. The phone frames go through the same YOLO11n + ByteTrack pipeline as the webcam, so target
   selection, trails, line counting, zones, FPS and screenshots all work. Keys work while the
   video window has focus.

The URL is used exactly as typed (no path is assumed), so a new address only means pasting a
new URL. If `http://` is missing it is added for you. `http://user:password@host:port/path` works for
password-protected apps (the password is hidden in logs). Supported: `http://`, `https://`
(MJPEG) and `rtsp://`. If the connection drops the window shows "reconnecting..." and retries a
bounded number of times (5); after that you can choose Reconnect / New URL / Quit without
restarting the program. Frames are never queued: if detection is slower than the stream, older
frames are skipped so the picture stays real-time. A recording made with `--save` is not
overwritten after a reconnect (`run.mp4`, then `run_2.mp4`).

### Troubleshooting

| Message / symptom | What to check |
|---|---|
| *Timed out connecting* | Laptop and phone must be on the **same** Wi-Fi. Turn off VPNs. Guest networks and some routers enable "AP/client isolation", which blocks device-to-device traffic: use a normal network. Allow Python through the Windows firewall for private networks. |
| *Connection refused* | The camera server is not started in the app, or the port number in the URL is wrong. |
| *Host could not be found* | Typo in the IP address (or hostname). |
| *HTTP 404 / returns a web page* | The path is wrong. Copy the exact **video stream** address from the app (often ends in `/video` or `/videofeed`), not the page opened in a browser. |
| *HTTP 401/403* | The app needs a login: `http://user:password@host:port/path`. |
| Reachable but "no decodable video stream" | Use an MJPEG (http) or RTSP stream; H.265/odd formats may not decode. In the app, lower the resolution. |
| Phone hotspot | Joining the laptop to the phone's own hotspot, with the camera app on that same phone, is not supported by every phone/carrier. If it fails, use a router or the laptop's hotspot instead. |
| Lag or low FPS | Lower the phone stream's resolution/quality in the app; use 5 GHz Wi-Fi; keep the phone close to the router. |
| Connection lost mid-run | Keep the phone awake with the app in the foreground (disable battery optimisation for the app), then choose Reconnect. |

## Configuration

All detection, tracking, camera, visualization, and output behavior is
controlled from `configs/config.yaml` — confidence/IoU thresholds, class
filtering, FP16, tracker persistence, HUD toggles, output paths, and more.
This includes dedicated sections for each new feature: `target_tracking`,
`motion_trails`, `entry_exit`, `restricted_zones`, `history`, `events`,
and `mouse`.

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

The IP-camera tests use a small local MJPEG server (`tests/mjpeg_server.py`), so they need no phone.
`tests/test_gpu.py` needs PyTorch; the other tests run without a GPU.

## Tech Stack

- Python, PyTorch, Ultralytics YOLO11, ByteTrack, OpenCV, CUDA, PyYAML

## Author

Aakash Thakur
