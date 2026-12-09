"""
AI Object Detection and Multi-Object Tracking System
Module: Processing Pipeline

This is the single orchestrator for the whole application. It wires
together preprocessing, detection/tracking, and visualization, and
knows how to run against three kinds of sources:

    * webcam (a live cv2.VideoCapture)
    * a phone / network IP camera (HTTP-MJPEG or RTSP, see input_sources)
    * a video file (read frame-by-frame, optionally written to disk)
    * a single image (one-shot detection, optionally saved)

Previously this class existed but was never actually used by main.py,
which duplicated (and diverged from) this logic by hand. main.py now
delegates everything here.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from core.config import ConfigManager
from preprocessing.preprocess import FramePreprocessor
from detection.detector import YOLODetector
from tracking.tracker import ByteTracker
from visualization.draw import Visualizer

from analytics.counter import EntryExitCounter
from analytics.events import EventLogger
from analytics.zones import ZoneManager
from tracking.history import ObjectHistoryManager
from tracking.target_tracker import TargetStatus, TargetTracker
from tracking.trail_manager import TrailManager
from zones.zone_editor import ZoneEditor

from utils.fps import FPSCounter
from utils.gpu import GPUManager
from utils.logger import ProjectLogger
from utils.mouse_handler import InteractionMode, MouseHandler


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class ProcessingPipeline:
    """Builds and runs the complete detection + tracking pipeline."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.config = ConfigManager(config_path) if config_path else ConfigManager()
        self.logger = ProjectLogger.get_logger()
        self.gpu = GPUManager()

        self.preprocessor = FramePreprocessor()
        self.detector = YOLODetector()
        self.tracker = ByteTracker(detector=self.detector)
        self.visualizer = Visualizer()
        self.fps = FPSCounter()

        # -- Feature modules -------------------------------------------------
        self.target_tracker = TargetTracker()
        self.trail_manager = TrailManager()
        self.history_manager = ObjectHistoryManager()
        self.entry_exit_counter = EntryExitCounter()
        self.zone_manager = ZoneManager()
        self.zone_editor = ZoneEditor(self.zone_manager)
        self.event_logger = EventLogger()

        self.mouse_handler = MouseHandler()
        self.mouse_handler.register(InteractionMode.TARGET_SELECT, self._on_target_click)
        self.mouse_handler.register(InteractionMode.LINE_EDIT, self._on_line_click)
        self.mouse_handler.register(InteractionMode.ZONE_EDIT, self.zone_editor.on_mouse_event)

        self._line_edit_first_point: tuple[int, int] | None = None
        self._last_tracks: list = []
        self._window_bound: str | None = None

        self.capture: cv2.VideoCapture | None = None
        self.writer: cv2.VideoWriter | None = None
        self._writer_size: tuple[int, int] | None = None
        self._last_display: np.ndarray | None = None

        # Why the last frame loop ended: "quit" (user pressed Q),
        # "ended" (file/stream finished) or "stream_lost" (live camera gone).
        self.stop_reason = "ended"

        self.processed_frames = 0

        warmup_frames = self.config.get("performance", "warmup_frames", 0)
        if warmup_frames:
            self.detector.warmup(iterations=warmup_frames)

        self.logger.info("Processing pipeline initialized.")

    # =========================================================
    # Frame-level processing (used by every run mode)
    # =========================================================

    def validate_frame(self, frame: np.ndarray) -> bool:
        """Validate an input frame before processing."""
        return frame is not None and frame.size != 0

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list]:
        """
        Run one frame through preprocess -> detect/track -> visualize.

        Returns
        -------
        tuple[np.ndarray, list[Track]]
            The annotated frame and the raw list of Track objects.
        """

        if not self.validate_frame(frame):
            raise ValueError("Invalid input frame.")

        processed_frame = self.preprocessor.process(frame)

        self.fps.start_inference()
        tracks = self.tracker.process(processed_frame)
        self.fps.end_inference()

        self._last_tracks = tracks
        self._update_features(tracks)

        previous_target_status = self.target_tracker.status
        target_state = self.target_tracker.update(tracks)
        self._emit_target_events(previous_target_status, target_state)

        annotated_frame = self.visualizer.render(
            frame=processed_frame,
            tracks=tracks,
            fps_counter=self.fps,
            tracking_enabled=self.tracker.enabled,
            trail_manager=self.trail_manager,
            target_state=target_state,
            counter=self.entry_exit_counter,
            zone_manager=self.zone_manager,
            zone_editor=self.zone_editor,
            model_name=self.detector.model_path.name,
        )

        self.processed_frames += 1

        return annotated_frame, tracks

    def _update_features(self, tracks: list) -> None:
        """Run every feature module's per-frame update against the current tracks."""

        self.trail_manager.update(tracks)
        self.history_manager.update(tracks)

        for track_id, direction in self.entry_exit_counter.update(tracks):
            if direction == "in":
                self.event_logger.entry(track_id)
            else:
                self.event_logger.exit(track_id)

        for zone_id, track_id, action in self.zone_manager.update(tracks):
            if action == "enter":
                self.event_logger.zone_enter(zone_id, track_id)
            else:
                self.event_logger.zone_exit(zone_id, track_id)

    def _emit_target_events(self, previous_status: TargetStatus, target_state) -> None:
        """Emit TARGET_LOST / TARGET_RECOVERED events on status transitions."""

        if target_state.track_id is None:
            return

        if previous_status != TargetStatus.LOST and target_state.status == TargetStatus.LOST:
            self.event_logger.target_lost(target_state.track_id)

        elif previous_status == TargetStatus.LOST and target_state.status == TargetStatus.LOCKED:
            self.event_logger.target_recovered(target_state.track_id)

    # =========================================================
    # Webcam / video source handling
    # =========================================================

    def _open_capture(self, source: int | str) -> cv2.VideoCapture:
        """Open a webcam index or video file path."""
        capture = cv2.VideoCapture(source)

        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")

        return capture

    def _configure_webcam(self, capture: cv2.VideoCapture) -> None:
        """Apply configured resolution/FPS to a live webcam capture."""
        width = self.config.get("camera", "width", 1280)
        height = self.config.get("camera", "height", 720)
        fps = self.config.get("camera", "fps", 30)
        buffer_size = self.config.get("camera", "buffer_size", 1)

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)

    def _open_writer(
        self, output_path: str | Path, capture: cv2.VideoCapture
    ) -> cv2.VideoWriter:
        """Create a video writer matching the capture's resolution/FPS."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        fps = source_fps if source_fps and source_fps > 0 else 30.0

        self._writer_size = (width, height)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        if not writer.isOpened():
            raise RuntimeError(f"Unable to open video writer for: {output_path}")

        return writer

    # =========================================================
    # Run: Webcam
    # =========================================================

    def run_webcam(
        self,
        source: int = 0,
        display: bool = True,
        save_path: str | Path | None = None,
    ) -> None:
        """Run the pipeline live against a webcam."""

        self.capture = self._open_capture(source)
        self._configure_webcam(self.capture)

        if save_path:
            self.writer = self._open_writer(save_path, self.capture)

        self.logger.info("Running on webcam (source=%s).", source)

        try:
            self._frame_loop(display=display)
        finally:
            self._release_capture()

    # =========================================================
    # Run: Phone / network IP camera
    # =========================================================

    def run_ip_camera(
        self,
        capture,
        display: bool = True,
        save_path: str | Path | None = None,
    ) -> str:
        """
        Run the pipeline live against an already-connected IP camera capture
        (see `input_sources.ip_camera.IPCameraCapture`). The capture is always
        released on return. Returns the reason the loop stopped:
        "quit", "ended" or "stream_lost".
        """

        self.capture = capture

        try:
            if not capture.isOpened():
                raise RuntimeError("IP camera capture is not open.")

            if save_path:
                self.writer = self._open_writer(save_path, capture)

            stream = getattr(capture, "stream", None)
            self.logger.info(
                "Running on phone IP camera (%s).",
                stream.display if stream is not None else "unknown URL",
            )

            self._frame_loop(display=display)
        finally:
            self._release_capture()

        return self.stop_reason

    # =========================================================
    # Run: Video file
    # =========================================================

    def run_video(
        self,
        input_path: str | Path,
        display: bool = True,
        save_path: str | Path | None = None,
    ) -> None:
        """Run the pipeline against a video file."""

        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Video file not found: {input_path}")

        self.capture = self._open_capture(str(input_path))

        if save_path:
            self.writer = self._open_writer(save_path, self.capture)

        self.logger.info("Running on video file: %s", input_path)

        try:
            self._frame_loop(display=display)
        finally:
            self._release_capture()

    def _frame_loop(self, display: bool) -> None:
        """Shared read -> process -> display/write loop for webcam/video."""

        window_name = self.config.get(
            "visualization", "window_name", "AI Object Detection & Tracking"
        )

        if display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            self.mouse_handler.bind(window_name)
            self._window_bound = window_name

        self.stop_reason = "ended"
        is_live_stream = getattr(self.capture, "is_live_stream", False)

        while True:
            success, frame = self.capture.read()

            if not success:
                if is_live_stream:
                    # A network camera: a missed frame is not the end of the
                    # stream. Keep the window responsive until it either comes
                    # back or the capture reports it is permanently lost.
                    if self.capture.has_failed():
                        self.logger.warning(
                            "Phone camera connection lost: %s",
                            self.capture.failure_reason,
                        )
                        self.stop_reason = "stream_lost"
                        break

                    if self._show_waiting_status(display, window_name):
                        self.logger.info("Exit requested by user.")
                        self.stop_reason = "quit"
                        break

                    continue

                self.logger.info("End of stream / unable to read frame.")
                break

            self.fps.start()

            try:
                annotated_frame, _ = self.process_frame(frame)
            except ValueError:
                self.logger.warning("Skipping invalid frame.")
                continue

            self.fps.stop()
            self._last_display = annotated_frame

            if self.writer is not None:
                self.writer.write(self._fit_to_writer(annotated_frame))

            if display:
                cv2.imshow(window_name, annotated_frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    self.logger.info("Exit requested by user.")
                    self.stop_reason = "quit"
                    break

                if key == ord("r"):
                    self.logger.info("Resetting tracker.")
                    self.tracker.reset()

                if key == ord("p"):
                    self.logger.info(
                        "Current FPS : %.2f", self.fps.get_current_fps()
                    )

                if key == ord("s"):
                    self._save_screenshot(annotated_frame)

                if key == ord("t"):
                    self.target_tracker.deselect()

                if key == ord("z"):
                    self._toggle_zone_editor()

                if key == ord("l"):
                    self._enable_line_edit_mode()

                if key == ord("v"):
                    self.zone_manager.save()

                if key == ord("c"):
                    self.zone_manager.clear_zones()
                    self.logger.info("All zones cleared.")

                if key == ord("k"):
                    self._clear_counting_line()

                if key == ord("x"):
                    self._reset_counts()

                if key == ord("u"):
                    self._undo_zone_point()

                if key == ord("d"):
                    self._delete_last_zone()

                if key == ord("m"):
                    self.trail_manager.reset()
                    self.logger.info("Motion trails cleared.")

                if key == ord("a"):
                    self.reset()

                if key == 27:  # Esc
                    self._cancel_current_action()

    def _fit_to_writer(self, frame: np.ndarray) -> np.ndarray:
        """Resize to the writer's size if a live source changed resolution."""
        if self._writer_size is None:
            return frame
        width, height = self._writer_size
        if frame.shape[1] == width and frame.shape[0] == height:
            return frame
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

    def _show_waiting_status(self, display: bool, window_name: str) -> bool:
        """
        While a live camera has no frame, show its status on the last image
        and keep polling the keyboard. Returns True if the user pressed Q.
        """
        if not display:
            return False

        if self._last_display is not None:
            canvas = self._last_display.copy()
        else:
            canvas = np.zeros((360, 640, 3), dtype=np.uint8)

        cv2.putText(
            canvas,
            self.capture.status_text(),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            self.capture.status_text(),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window_name, canvas)

        return (cv2.waitKey(30) & 0xFF) == ord("q")

    # =========================================================
    # Mouse / keyboard interaction handlers (Features 1, 3, 5)
    # =========================================================

    def _on_target_click(self, event: int, x: int, y: int, flags: int) -> None:
        """Left click in TARGET_SELECT mode locks onto the nearest person."""

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.target_tracker.select_at(x, y, self._last_tracks):
            self.event_logger.target_selected(self.target_tracker.target_id)

    def _on_line_click(self, event: int, x: int, y: int, flags: int) -> None:
        """Two consecutive left clicks in LINE_EDIT mode define the counting line."""

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self._line_edit_first_point is None:
            self._line_edit_first_point = (x, y)
            self.logger.info("Counting line: first point set at (%d, %d).", x, y)
            return

        self.entry_exit_counter.set_line(self._line_edit_first_point, (x, y))
        self._line_edit_first_point = None
        self.mouse_handler.set_mode(InteractionMode.TARGET_SELECT)

    def _toggle_zone_editor(self) -> None:
        """Toggle the interactive polygon zone editor (Feature 5)."""

        if self.zone_editor.active:
            self.zone_editor.deactivate()
            self.mouse_handler.set_mode(InteractionMode.TARGET_SELECT)
        else:
            self.zone_editor.activate()
            self.mouse_handler.set_mode(InteractionMode.ZONE_EDIT)

    def _clear_counting_line(self) -> None:
        """Remove the counting line and zero the IN/OUT counts."""

        self._line_edit_first_point = None
        self.entry_exit_counter.clear_line()
        self.entry_exit_counter.reset()

        if self.mouse_handler.mode == InteractionMode.LINE_EDIT:
            self.mouse_handler.set_mode(InteractionMode.TARGET_SELECT)

    def _reset_counts(self) -> None:
        """Zero the IN/OUT counts but keep the counting line."""

        self.entry_exit_counter.reset()

    def _undo_zone_point(self) -> None:
        """Undo the last point of the zone polygon being drawn."""

        if not self.zone_editor.active:
            self.logger.info("Undo ignored: zone editor is not active (press Z).")
            return

        if not self.zone_editor.undo_last_point():
            self.logger.info("Nothing to undo: no zone points drawn yet.")

    def _delete_last_zone(self) -> None:
        """Delete the most recently created zone."""

        if not self.zone_manager.zones:
            self.logger.info("No zones to delete.")
            return

        self.zone_editor.delete_last_zone()
        self.logger.info("Last zone deleted.")

    def _cancel_current_action(self) -> None:
        """Esc: abandon a half-drawn line or polygon and return to normal mode."""

        if self.mouse_handler.mode == InteractionMode.LINE_EDIT:
            self._line_edit_first_point = None
            self.mouse_handler.set_mode(InteractionMode.TARGET_SELECT)
            self.logger.info("Line edit cancelled.")

        elif self.zone_editor.active:
            if self.zone_editor.draft_points:
                self.zone_editor.cancel_draft()
                self.logger.info("Zone drawing cancelled.")
            else:
                self.zone_editor.deactivate()
                self.mouse_handler.set_mode(InteractionMode.TARGET_SELECT)

        else:
            self.target_tracker.deselect()

    def _enable_line_edit_mode(self) -> None:
        """Enter LINE_EDIT mode: the next two clicks define the counting line."""

        self._line_edit_first_point = None
        self.mouse_handler.set_mode(InteractionMode.LINE_EDIT)
        self.logger.info("Line edit mode enabled: click two points to set the counting line.")

    def _save_screenshot(self, frame: np.ndarray) -> Path:
        """Save the current annotated frame as a timestamped screenshot."""

        screenshot_dir = Path(
            self.config.get(
                "output", "screenshot_directory", "outputs/screenshots"
            )
        )
        screenshot_dir.mkdir(parents=True, exist_ok=True)

        filename = screenshot_dir / f"screenshot_{int(time.time() * 1000)}.jpg"
        cv2.imwrite(str(filename), frame)

        self.logger.info("Screenshot saved: %s", filename)
        return filename

    def _release_capture(self) -> None:
        """Release the video capture/writer and close any display windows."""

        if self.capture is not None:
            self.capture.release()
            self.logger.info("Capture released.")
            self.capture = None

        if self.writer is not None:
            self.writer.release()
            self.logger.info("Video writer released.")
            self.writer = None
            self._writer_size = None

        self._last_display = None

        cv2.destroyAllWindows()

    # =========================================================
    # Run: Single image
    # =========================================================

    def run_image(
        self,
        input_path: str | Path,
        display: bool = True,
        save_path: str | Path | None = None,
    ) -> np.ndarray:
        """Run the pipeline against a single image and return the result."""

        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Image file not found: {input_path}")

        frame = cv2.imread(str(input_path))

        if frame is None:
            raise ValueError(f"Unable to read image: {input_path}")

        self.fps.start()
        annotated_frame, tracks = self.process_frame(frame)
        self.fps.stop()

        self.logger.info(
            "Image processed: %d object(s) detected.", len(tracks)
        )

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), annotated_frame)
            self.logger.info("Annotated image saved: %s", save_path)

        if display:
            window_name = self.config.get(
                "visualization", "window_name", "AI Object Detection & Tracking"
            )
            cv2.imshow(window_name, annotated_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return annotated_frame

    @staticmethod
    def is_image_path(path: str | Path) -> bool:
        """Return True if the given path looks like an image file."""
        return Path(path).suffix.lower() in IMAGE_EXTENSIONS

    # =========================================================
    # Statistics
    # =========================================================

    def get_processed_frame_count(self) -> int:
        """Return total number of processed frames."""
        return self.processed_frames

    def get_pipeline_information(self) -> dict:
        """Return pipeline runtime information."""
        return {
            "processed_frames": self.processed_frames,
            "current_fps": self.fps.get_current_fps(),
            "average_fps": self.fps.get_average_fps(),
            "average_inference_ms": self.fps.get_average_inference_time(),
            "device": self.detector.device.type,
            "tracking_enabled": self.tracker.enabled,
        }

    def print_summary(self) -> None:
        """Log a runtime summary."""
        information = self.get_pipeline_information()

        self.logger.info("")
        self.logger.info("=" * 70)
        self.logger.info("Pipeline Summary")
        self.logger.info("=" * 70)
        self.logger.info("Processed Frames : %d", information["processed_frames"])
        self.logger.info("Current FPS      : %.2f", information["current_fps"])
        self.logger.info("Average FPS      : %.2f", information["average_fps"])
        self.logger.info(
            "Avg Inference    : %.2f ms", information["average_inference_ms"]
        )
        self.logger.info("Device           : %s", information["device"])
        self.logger.info("Tracking Enabled : %s", information["tracking_enabled"])
        self.logger.info("=" * 70)

    # =========================================================
    # Reset / Cleanup
    # =========================================================

    def reset(self) -> None:
        """Reset pipeline runtime statistics."""
        self.processed_frames = 0
        self.tracker.reset()
        self.fps.reset()

        self.target_tracker.deselect()
        self.trail_manager.reset()
        self.history_manager.reset()
        self.entry_exit_counter.reset()
        self.zone_manager.reset_statistics()

        self.logger.info("Pipeline reset successfully.")

    def cleanup(self) -> None:
        """Release every resource owned by the pipeline."""
        self.logger.info("Cleaning processing pipeline...")

        self._release_capture()
        self.tracker.cleanup()
        self.detector.cleanup()

        self.processed_frames = 0
        self.logger.info("Pipeline cleanup completed.")

    def is_ready(self) -> bool:
        """Verify all pipeline components are initialized."""
        return all(
            component is not None
            for component in (
                self.detector,
                self.tracker,
                self.visualizer,
                self.preprocessor,
                self.fps,
            )
        )

    # =========================================================
    # Dunder methods
    # =========================================================

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(processed_frames={self.processed_frames})"

    def __str__(self) -> str:
        information = self.get_pipeline_information()
        return (
            "ProcessingPipeline("
            f"Frames={information['processed_frames']}, "
            f"FPS={information['current_fps']:.2f}, "
            f"Device={information['device']}, "
            f"Tracking={information['tracking_enabled']})"
        )
