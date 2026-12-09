"""
AI Object Detection and Multi-Object Tracking System
Main Entry Point

Usage
-----
    python main.py                          # interactive menu: webcam / phone / video / image
    python main.py --no-menu                # skip the menu, use the configured webcam
    python main.py --ip-camera http://192.168.1.25:8080/video   # phone camera, no prompt
    python main.py --source http://192.168.1.25:8080/video      # same (URL auto-detected)
    python main.py --source 0                # webcam index 0
    python main.py --source path/to/video.mp4
    python main.py --source path/to/image.jpg
    python main.py --source 0 --save outputs/videos/run.mp4
    python main.py --source photo.jpg --save outputs/frames/photo_out.jpg --no-display

Phone camera: start the camera server in your Android IP-camera app, choose
"2. Phone IP Camera" and paste the URL the app shows. The URL is never stored
in the source code; enter a new one every time the phone's address changes.

Controls (webcam / video window)
---------------------------------
    q  - quit
    r  - reset tracker
    p  - print current FPS to the log
    s  - save a screenshot of the current annotated frame

    Left click  - select the nearest person as the tracking target
    t  - deselect the current target
    l  - enter line-edit mode; click two points to set the counting line
    z  - toggle the interactive zone editor
         (left click = add point, right click = finish polygon / delete
         a point, left-click-drag on a point = move it)
    v  - save zones to disk
    c  - clear all zones

    k  - clear the counting line (and zero IN/OUT)
    x  - reset IN/OUT counts (keep the line)
    u  - zone editor: undo the last point being drawn
    d  - delete the most recently created zone
    m  - clear motion trails
    a  - reset all runtime statistics
    Esc - cancel line/zone drawing (or deselect the target)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make sure `src/` is on sys.path regardless of the current working
# directory or how this file is invoked (`python main.py`,
# `python -m main`, double-click, IDE "run" button, etc.).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import ConfigManager  # noqa: E402,F401
from core.pipeline import ProcessingPipeline  # noqa: E402
from input_sources.ip_camera import is_stream_url  # noqa: E402
from input_sources.selector import (  # noqa: E402
    IMAGE,
    IP_CAMERA,
    VIDEO,
    WEBCAM,
    InputChoice,
    ask_reconnect,
    connect_ip_camera,
    prompt_input_choice,
    prompt_stream_url,
)
from utils.logger import ProjectLogger  # noqa: E402

LEGACY_SOURCE = "source"  # --source given on the command line (original behaviour)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Real-Time AI Object Detection and Multi-Object Tracking"
    )

    parser.add_argument(
        "--source",
        default=None,
        help=(
            "Webcam index (e.g. 0), a video file path, or an image file "
            "path. Defaults to the webcam index configured in config.yaml."
        ),
    )

    parser.add_argument(
        "--ip-camera",
        dest="ip_camera",
        default=None,
        metavar="URL",
        help=(
            "Phone / network camera stream URL (http://, https:// or rtsp://) "
            "exactly as shown by the camera app. If omitted, the interactive "
            "menu asks for it."
        ),
    )

    parser.add_argument(
        "--no-menu",
        action="store_true",
        help="Skip the interactive source menu and use the configured webcam.",
    )

    parser.add_argument(
        "--config",
        default=None,
        help="Path to a config YAML file. Defaults to configs/config.yaml.",
    )

    parser.add_argument(
        "--save",
        default=None,
        help="Path to save annotated output (image or video, matching --source).",
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open a display window (headless mode).",
    )

    args = parser.parse_args()

    if args.ip_camera and args.source is not None:
        parser.error("use either --source or --ip-camera, not both.")

    return args


def resolve_source(raw_source: str | None, default: int) -> int | str:
    """
    Interpret the --source argument: an integer means a webcam index,
    anything else is treated as a file path.
    """

    if raw_source is None:
        return default

    try:
        return int(raw_source)
    except ValueError:
        return raw_source


def print_startup_banner(pipeline: ProcessingPipeline) -> None:
    """Log basic startup information."""

    logger = ProjectLogger.get_logger()

    logger.info("=" * 70)
    logger.info("AI Object Detection and Tracking System")
    logger.info("=" * 70)
    logger.info("Inference Device : %s", pipeline.gpu.get_device_name())
    logger.info("Detector         : YOLO11n")
    logger.info("Tracker          : ByteTrack (enabled=%s)", pipeline.tracker.enabled)
    logger.info("Press 'Q' to Exit | 'R' to Reset Tracker | 'P' to Print FPS | 'S' to Screenshot")
    logger.info(
        "Press 'L' for Counting Line | 'Z' for Zone Editor | 'V' Save Zones | "
        "'C' Clear Zones | 'T' Deselect Target | Left-Click to Select Target"
    )
    logger.info(
        "Press 'K' Clear Line | 'X' Reset IN/OUT | 'U' Undo Zone Point | "
        "'D' Delete Last Zone | 'M' Clear Trails | 'A' Reset Stats | 'Esc' Cancel"
    )
    logger.info("=" * 70)


def determine_choice(args: argparse.Namespace) -> InputChoice | None:
    """Work out the input source from the command line or the interactive menu."""

    if args.ip_camera:
        return InputChoice(IP_CAMERA, args.ip_camera)

    if args.source is not None:
        if is_stream_url(args.source):
            return InputChoice(IP_CAMERA, args.source)
        return InputChoice(LEGACY_SOURCE, args.source)

    if args.no_menu:
        return InputChoice(WEBCAM)

    return prompt_input_choice()


def attempt_save_path(save_path: str | None, attempt: int) -> str | None:
    """Reconnects must not overwrite the first recording: name_2.mp4, name_3.mp4, ..."""

    if not save_path or attempt <= 1:
        return save_path

    path = Path(save_path)
    return str(path.with_name(f"{path.stem}_{attempt}{path.suffix}"))


def run_ip_camera_session(
    pipeline: ProcessingPipeline,
    capture,
    display: bool,
    save_path: str | None,
) -> None:
    """Run the phone camera; after a lost connection offer reconnect / new URL / quit."""

    attempt = 1

    while capture is not None:
        print("")
        print("Starting real-time detection and tracking...")
        print("Press Q to quit.")

        url = capture.stream.url  # remember before run (which releases the capture)
        reason = pipeline.run_ip_camera(
            capture, display=display, save_path=attempt_save_path(save_path, attempt)
        )
        capture = None

        if reason != "stream_lost":
            return

        action = ask_reconnect()

        if action == "quit":
            return

        if action == "new":
            stream = prompt_stream_url()
            if stream is None:
                return
            url = stream.url

        capture = connect_ip_camera(url)
        attempt += 1


def main() -> None:
    """Program entry point."""

    args = parse_arguments()

    choice = determine_choice(args)

    if choice is None:
        print("No input source selected. Exiting.")
        return

    ip_capture = None

    if choice.kind == IP_CAMERA:
        # Connect first so a wrong URL is reported immediately (before the
        # model is loaded). The capture is released by the pipeline, or below.
        ip_capture = connect_ip_camera(choice.value)

        if ip_capture is None:
            print("Could not connect to the phone camera. Exiting.")
            sys.exit(1)

    try:
        if ip_capture is not None:
            print("Loading detection model...")

        pipeline = ProcessingPipeline(config_path=args.config)
    except BaseException:
        if ip_capture is not None:
            ip_capture.release()
        raise

    logger = ProjectLogger.get_logger()

    print_startup_banner(pipeline)

    display = not args.no_display

    try:
        if choice.kind == IP_CAMERA:
            capture, ip_capture = ip_capture, None
            run_ip_camera_session(pipeline, capture, display, args.save)

        elif choice.kind == IMAGE:
            pipeline.run_image(choice.value, display=display, save_path=args.save)

        elif choice.kind == VIDEO:
            pipeline.run_video(choice.value, display=display, save_path=args.save)

        else:
            default_webcam_source = pipeline.config.get("camera", "source", 0)
            raw_source = args.source if choice.kind == LEGACY_SOURCE else None
            source = resolve_source(raw_source, default_webcam_source)

            if isinstance(source, str) and ProcessingPipeline.is_image_path(source):
                pipeline.run_image(source, display=display, save_path=args.save)

            elif isinstance(source, str):
                pipeline.run_video(source, display=display, save_path=args.save)

            else:
                pipeline.run_webcam(source, display=display, save_path=args.save)

        pipeline.print_summary()

    except KeyboardInterrupt:
        logger.warning("Application interrupted by user.")

    except Exception:
        logger.exception("Unexpected application error.")
        raise

    finally:
        if ip_capture is not None:
            ip_capture.release()
        pipeline.cleanup()
        logger.info("Application shutdown completed.")


if __name__ == "__main__":
    main()
