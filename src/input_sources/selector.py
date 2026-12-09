"""
AI Object Detection and Multi-Object Tracking System
Module: Interactive Input-Source Selection

Terminal menu (webcam / phone IP camera / video file / image) and the
interactive "paste your phone's stream URL, connect, retry" flow. All
console I/O goes through injectable functions so it can be unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from input_sources.ip_camera import (
    InvalidStreamURL,
    IPCameraCapture,
    StreamConnectionError,
    StreamURL,
    non_local_warning,
    validate_stream_url,
)

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]

WEBCAM = "webcam"
IP_CAMERA = "ip_camera"
VIDEO = "video"
IMAGE = "image"

QUIT_WORDS = {"q", "quit", "exit"}


@dataclass(frozen=True)
class InputChoice:
    """What the user wants to process. `value` is a URL/path (None for webcam)."""

    kind: str
    value: str | None = None


def _clean_path(text: str) -> str:
    """Remove the quotes Windows adds when a path is dragged/copied as a path."""
    return text.strip().strip("\"'").strip()


def prompt_input_choice(
    input_fn: InputFn | None = None,
    output_fn: OutputFn | None = None,
) -> InputChoice | None:
    """
    Show the source menu. Returns the user's choice, or None to quit.
    Re-asks on invalid input. EOF (no terminal) falls back to the webcam.
    """
    input_fn = input_fn or input
    output_fn = output_fn or print


    output_fn("")
    output_fn("AI Object Detection and Tracking System")
    output_fn("")
    output_fn("Select input source:")
    output_fn("1. Laptop Webcam")
    output_fn("2. Phone IP Camera")
    output_fn("3. Video File")
    output_fn("4. Static Image")
    output_fn("(type q to quit)")

    while True:
        try:
            choice = input_fn("\nEnter choice: ").strip().lower()
        except EOFError:
            output_fn("No interactive terminal detected; using the laptop webcam.")
            return InputChoice(WEBCAM)

        if choice in QUIT_WORDS:
            return None
        if choice == "1":
            return InputChoice(WEBCAM)
        if choice == "2":
            stream = prompt_stream_url(input_fn, output_fn)
            if stream is None:
                continue  # back to the menu
            return InputChoice(IP_CAMERA, stream.url)
        if choice in ("3", "4"):
            kind = VIDEO if choice == "3" else IMAGE
            path = prompt_file_path(kind, input_fn, output_fn)
            if path is None:
                continue
            return InputChoice(kind, path)

        output_fn("Invalid choice. Please type 1, 2, 3 or 4.")


def prompt_file_path(
    kind: str,
    input_fn: InputFn | None = None,
    output_fn: OutputFn | None = None,
) -> str | None:
    """Ask for an existing file path. Empty input goes back to the menu."""
    input_fn = input_fn or input
    output_fn = output_fn or print

    label = "video" if kind == VIDEO else "image"
    while True:
        try:
            raw = input_fn(f"Path to the {label} file (Enter = back to menu):\n> ")
        except EOFError:
            return None
        path = _clean_path(raw)
        if not path:
            return None
        if Path(path).expanduser().is_file():
            return str(Path(path).expanduser())
        output_fn(f"File not found: {path}\nCheck the path and try again.")


def prompt_stream_url(
    input_fn: InputFn | None = None,
    output_fn: OutputFn | None = None,
) -> StreamURL | None:
    """
    Ask for the phone's stream URL until it is well-formed.
    Empty input or 'b' returns to the previous menu (None).
    """
    input_fn = input_fn or input
    output_fn = output_fn or print

    output_fn("")
    output_fn("Paste your phone's IP camera stream URL")
    output_fn("(exactly as shown in the app, e.g. http://192.168.1.25:8080/video)")
    output_fn("Press Enter on an empty line to go back.")

    while True:
        try:
            raw = input_fn("> ")
        except EOFError:
            return None
        if not raw.strip() or raw.strip().lower() in ("b", "back"):
            return None
        try:
            stream = validate_stream_url(raw)
        except InvalidStreamURL as exc:
            output_fn(f"Invalid URL: {exc}")
            continue
        if stream.notice:
            output_fn(stream.notice)
        warning = non_local_warning(stream)
        if warning:
            output_fn(f"Note: {warning}")
        return stream


def connect_ip_camera(
    url: str,
    input_fn: InputFn | None = None,
    output_fn: OutputFn | None = None,
    *,
    interactive: bool = True,
    capture_factory: Callable[..., IPCameraCapture] | None = None,
    **capture_options,
) -> IPCameraCapture | None:
    """
    Validate `url`, connect, and return a *connected* IPCameraCapture.

    On failure the reason is printed. When `interactive`, the user may retry
    the same URL (r), enter a new one (n) or quit (q); otherwise (or at EOF)
    None is returned. The caller owns (must release) the returned capture.
    """
    input_fn = input_fn or input
    output_fn = output_fn or print


    make = capture_factory or IPCameraCapture

    while True:
        try:
            stream = validate_stream_url(url)
        except InvalidStreamURL as exc:
            output_fn(f"Invalid URL: {exc}")
            stream = None

        if stream is not None:
            output_fn("")
            output_fn("Connecting to phone camera...")
            capture = make(stream, **capture_options)
            try:
                capture.start()
            except StreamConnectionError as exc:
                output_fn(f"Connection failed: {exc}")
            except Exception as exc:  # noqa: BLE001 - keep the app alive, explain
                capture.release()
                output_fn(f"Connection failed unexpectedly: {exc}")
            else:
                output_fn("Connection successful.")
                return capture

        if not interactive:
            return None

        action = _ask_retry(input_fn, output_fn, can_retry=stream is not None)
        if action == "quit":
            return None
        if action == "retry":
            continue
        new_stream = prompt_stream_url(input_fn, output_fn)
        if new_stream is None:
            return None
        url = new_stream.url


def _ask_retry(input_fn: InputFn, output_fn: OutputFn, can_retry: bool) -> str:
    """Return 'retry', 'new' or 'quit'."""
    options = "[R]etry same URL, [N]ew URL, [Q]uit" if can_retry else "[N]ew URL, [Q]uit"
    while True:
        try:
            answer = input_fn(f"{options}: ").strip().lower()
        except EOFError:
            return "quit"
        if answer in QUIT_WORDS:
            return "quit"
        if answer in ("n", "new"):
            return "new"
        if can_retry and answer in ("r", "retry", ""):
            return "retry"
        output_fn("Please type R, N or Q.")


def ask_reconnect(
    input_fn: InputFn | None = None,
    output_fn: OutputFn | None = None,
) -> str:
    """After a lost stream: 'retry' | 'new' | 'quit'."""
    input_fn = input_fn or input
    output_fn = output_fn or print

    output_fn("")
    output_fn("The phone camera connection was lost.")
    output_fn(
        "Check that the phone is awake, the IP camera app is still running, and "
        "both devices are on the same Wi-Fi."
    )
    return _ask_retry(input_fn, output_fn, can_retry=True)
