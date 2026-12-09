"""
AI Object Detection and Multi-Object Tracking System
Module: ByteTrack Tracker

Assigns persistent IDs to detected objects across frames using
Ultralytics' built-in ByteTrack integration.

Design note
-----------
Ultralytics exposes tracking through `YOLO.track()`, which performs
detection AND tracking in a single call using the same underlying
model. To make sure that config-driven detection settings (confidence,
IoU, image size, class filter, half precision) still take effect when
tracking is enabled, this tracker takes a reference to the configured
`YOLODetector` (not the raw model) and forwards its inference kwargs
into every `.track()` call.

If tracking is disabled in config, `process()` transparently falls
back to plain detection via `YOLODetector.detect()` and wraps the
results as `Track` objects with `track_id=None`, so the rest of the
pipeline (visualization, statistics) does not need to special-case
tracking-disabled mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, TYPE_CHECKING

import numpy as np

from core.config import ConfigManager
from utils.logger import ProjectLogger
from utils.gpu import GPUManager

if TYPE_CHECKING:
    from detection.detector import YOLODetector


# ============================================================
# Track Data Structure
# ============================================================

@dataclass(slots=True)
class Track:
    """Represents one tracked (or, if tracking is off, detected) object."""

    track_id: int | None
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    center_x: float
    center_y: float


# ============================================================
# ByteTracker Class
# ============================================================

class ByteTracker:
    """ByteTrack wrapper built on top of a configured YOLODetector."""

    def __init__(self, detector: "YOLODetector") -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()
        self.gpu = GPUManager()
        self.device = self.gpu.get_device()

        # The configured wrapper (gives us conf/iou/imgsz/classes/half),
        # not just the raw ultralytics model.
        self.detector = detector

        self.tracker_config = self.config.get(
            "tracking", "tracker", "bytetrack.yaml"
        )
        self.persist = self.config.get("tracking", "persist", True)
        self.enabled = self.config.get("tracking", "enabled", True)

        self.total_tracks = 0
        self.active_tracks = 0

        self.logger.info("ByteTrack initialized (enabled=%s).", self.enabled)

    # =========================================================
    # Tracking
    # =========================================================

    def track(self, frame: np.ndarray):
        """
        Run detection + ByteTrack on one frame using the SAME inference
        parameters as the standalone detector (conf/iou/imgsz/classes/half).
        """

        if not self.enabled:
            raise RuntimeError("Tracking is disabled.")

        inference_kwargs = self.detector.get_inference_kwargs()

        try:
            results = self.detector.model.track(
                source=frame,
                persist=self.persist,
                tracker=self.tracker_config,
                **inference_kwargs,
            )
            return results

        except Exception as error:
            self.logger.exception("Tracking failed.")
            raise RuntimeError("ByteTrack failed.") from error

    # =========================================================
    # Parsing
    # =========================================================

    def parse_tracks(self, results) -> List[Track]:
        """Convert YOLO tracking output into Track objects."""

        tracks: List[Track] = []

        if not results:
            return tracks

        result = results[0]

        if result.boxes is None:
            return tracks

        boxes = result.boxes
        names = result.names

        for box in boxes:
            if box.id is None:
                # Untracked detection (e.g. track not yet confirmed).
                continue

            xyxy = box.xyxy[0].cpu().numpy()
            track_id = int(box.id.item())
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            x1, y1, x2, y2 = (float(v) for v in xyxy)
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0

            tracks.append(
                Track(
                    track_id=track_id,
                    class_id=class_id,
                    class_name=names[class_id],
                    confidence=confidence,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    center_x=center_x,
                    center_y=center_y,
                )
            )

        self.active_tracks = len(tracks)

        if tracks:
            highest_track_id = max(track.track_id for track in tracks)
            self.total_tracks = max(self.total_tracks, highest_track_id)

        return tracks

    # =========================================================
    # Detection-only fallback (tracking disabled)
    # =========================================================

    def _detect_only(self, frame: np.ndarray) -> List[Track]:
        """
        Fall back to plain detection when tracking is disabled, wrapping
        Detection objects as Track objects with track_id=None so that
        downstream code (visualizer, statistics) needs no special-casing.
        """

        detections = self.detector.detect(frame)

        tracks = [
            Track(
                track_id=None,
                class_id=detection.class_id,
                class_name=detection.class_name,
                confidence=detection.confidence,
                x1=detection.x1,
                y1=detection.y1,
                x2=detection.x2,
                y2=detection.y2,
                center_x=(detection.x1 + detection.x2) / 2.0,
                center_y=(detection.y1 + detection.y2) / 2.0,
            )
            for detection in detections
        ]

        self.active_tracks = len(tracks)
        return tracks

    # =========================================================
    # High-Level Entry Point
    # =========================================================

    def process(self, frame: np.ndarray) -> List[Track]:
        """
        Complete tracking pipeline for one frame.

        Uses ByteTrack when enabled; otherwise falls back to plain
        detection instead of raising, so disabling tracking in config
        no longer crashes the application.
        """

        if not self.enabled:
            return self._detect_only(frame)

        results = self.track(frame)
        return self.parse_tracks(results)

    # =========================================================
    # Statistics
    # =========================================================

    def get_active_track_count(self) -> int:
        """Return the number of currently active tracks."""
        return self.active_tracks

    def get_total_track_count(self) -> int:
        """Return the highest track ID assigned so far."""
        return self.total_tracks

    # =========================================================
    # Filtering
    # =========================================================

    def filter_by_class(self, tracks: List[Track], class_ids: List[int]) -> List[Track]:
        """Filter tracks by class ID."""
        if not class_ids:
            return tracks
        return [track for track in tracks if track.class_id in class_ids]

    def filter_by_confidence(self, tracks: List[Track], threshold: float) -> List[Track]:
        """Filter tracks by minimum confidence."""
        return [track for track in tracks if track.confidence >= threshold]

    def get_track_by_id(self, tracks: List[Track], track_id: int) -> Track | None:
        """Find a track by its unique ID."""
        for track in tracks:
            if track.track_id == track_id:
                return track
        return None

    # =========================================================
    # Export utilities
    # =========================================================

    def tracks_to_dict(self, tracks: List[Track]) -> list[dict]:
        """Convert Track objects into JSON-serializable dictionaries."""
        return [
            {
                "track_id": track.track_id,
                "class_id": track.class_id,
                "class_name": track.class_name,
                "confidence": round(track.confidence, 4),
                "bbox": [track.x1, track.y1, track.x2, track.y2],
                "center": [track.center_x, track.center_y],
            }
            for track in tracks
        ]

    def class_statistics(self, tracks: List[Track]) -> dict[str, int]:
        """Count tracked objects per class."""
        statistics: dict[str, int] = {}
        for track in tracks:
            statistics[track.class_name] = statistics.get(track.class_name, 0) + 1
        return statistics

    # =========================================================
    # Logging
    # =========================================================

    def print_summary(self, tracks: List[Track]) -> None:
        """Log a tracking summary."""
        statistics = self.class_statistics(tracks)

        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("Tracking Summary")
        self.logger.info("=" * 60)
        self.logger.info("Active Tracks : %d", self.get_active_track_count())
        self.logger.info("Total IDs     : %d", self.get_total_track_count())

        if not statistics:
            self.logger.info("No active tracks.")
        else:
            for class_name, count in statistics.items():
                self.logger.info("%-20s : %d", class_name, count)

        self.logger.info("=" * 60)

    def get_tracker_information(self) -> dict:
        """Return tracker configuration and runtime information."""
        return {
            "tracker": self.tracker_config,
            "enabled": self.enabled,
            "persist": self.persist,
            "device": str(self.device),
            "active_tracks": self.active_tracks,
            "total_tracks": self.total_tracks,
        }

    # =========================================================
    # Configuration
    # =========================================================

    def enable_tracking(self) -> None:
        """Enable tracking."""
        self.enabled = True
        self.logger.info("Tracking enabled.")

    def disable_tracking(self) -> None:
        """Disable tracking (falls back to plain detection)."""
        self.enabled = False
        self.logger.info("Tracking disabled.")

    def set_persistence(self, enabled: bool) -> None:
        """Enable or disable ID persistence across frames."""
        self.persist = enabled
        self.logger.info("Tracking persistence set to %s.", enabled)

    # =========================================================
    # Reset / Cleanup
    # =========================================================

    def reset(self) -> None:
        """Reset tracking statistics."""
        self.active_tracks = 0
        self.total_tracks = 0
        self.logger.info("Tracker statistics reset.")

    def cleanup(self) -> None:
        """Release tracker resources."""
        self.logger.info("Cleaning tracker resources...")
        self.reset()
        self.logger.info("Tracker cleanup completed.")

    # =========================================================
    # Dunder methods
    # =========================================================

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}"
            f"(tracker='{self.tracker_config}', device='{self.device}')"
        )

    def __str__(self) -> str:
        information = self.get_tracker_information()
        return (
            "ByteTracker("
            f"Tracker={information['tracker']}, "
            f"Device={information['device']}, "
            f"Persist={information['persist']}, "
            f"Enabled={information['enabled']}, "
            f"ActiveTracks={information['active_tracks']})"
        )
