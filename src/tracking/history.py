"""
AI Object Detection and Multi-Object Tracking System
Module: Object History (Feature 6)

Maintains a complete, memory-bounded history for every track ID seen
during a run: bounding boxes, centers, timestamps, distance travelled,
frame count, and average speed. Consumed by the event logger and can
be dumped for offline analysis.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, TYPE_CHECKING

from core.config import ConfigManager
from utils.logger import ProjectLogger

if TYPE_CHECKING:
    from tracking.tracker import Track


@dataclass(slots=True)
class HistoryPoint:
    """One recorded sample for a track at a specific moment."""

    x1: float
    y1: float
    x2: float
    y2: float
    center_x: float
    center_y: float
    timestamp: float


@dataclass(slots=True)
class ObjectHistoryEntry:
    """Complete rolling history for a single track ID."""

    track_id: int
    class_name: str
    first_seen: float
    last_seen: float = 0.0
    total_frames: int = 0
    distance_travelled: float = 0.0
    points: Deque[HistoryPoint] = field(default_factory=lambda: deque(maxlen=600))

    def average_speed(self) -> float:
        """Average speed in pixels/second over the recorded lifetime."""

        elapsed = self.last_seen - self.first_seen
        if elapsed <= 0:
            return 0.0
        return self.distance_travelled / elapsed

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "total_frames": self.total_frames,
            "distance_travelled_px": round(self.distance_travelled, 2),
            "average_speed_px_per_sec": round(self.average_speed(), 2),
        }


class ObjectHistoryManager:
    """
    Tracks per-ID history across the lifetime of the application.

    Memory efficiency: each entry stores a bounded deque of recent
    points (configurable) rather than an unbounded list, and entries
    for IDs not seen for `retention_seconds` are dropped so long
    sessions with many transient IDs do not leak memory.
    """

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.max_points_per_track: int = self.config.get(
            "history", "max_points_per_track", 600
        )
        self.retention_seconds: float = self.config.get(
            "history", "retention_seconds", 120.0
        )
        self.enabled: bool = self.config.get("history", "enabled", True)

        self._entries: dict[int, ObjectHistoryEntry] = {}

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(self, tracks: List["Track"], timestamp: float | None = None) -> None:
        """Record one frame's worth of tracks into their histories."""

        if not self.enabled:
            return

        now = timestamp if timestamp is not None else time.time()

        for track in tracks:
            if track.track_id is None:
                continue  # history requires a stable ID

            entry = self._entries.get(track.track_id)

            if entry is None:
                entry = ObjectHistoryEntry(
                    track_id=track.track_id,
                    class_name=track.class_name,
                    first_seen=now,
                    points=deque(maxlen=self.max_points_per_track),
                )
                self._entries[track.track_id] = entry

            if entry.points:
                last = entry.points[-1]
                step = math.hypot(
                    track.center_x - last.center_x, track.center_y - last.center_y
                )
                entry.distance_travelled += step

            entry.points.append(
                HistoryPoint(
                    x1=track.x1,
                    y1=track.y1,
                    x2=track.x2,
                    y2=track.y2,
                    center_x=track.center_x,
                    center_y=track.center_y,
                    timestamp=now,
                )
            )
            entry.total_frames += 1
            entry.last_seen = now

        self._prune(now)

    def _prune(self, now: float) -> None:
        """Drop entries not updated within `retention_seconds`."""

        stale_ids = [
            track_id
            for track_id, entry in self._entries.items()
            if now - entry.last_seen > self.retention_seconds
        ]
        for track_id in stale_ids:
            del self._entries[track_id]

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------
    def get(self, track_id: int) -> ObjectHistoryEntry | None:
        return self._entries.get(track_id)

    def all_entries(self) -> dict[int, ObjectHistoryEntry]:
        return self._entries

    def to_dict(self) -> dict:
        return {str(tid): entry.to_dict() for tid, entry in self._entries.items()}

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._entries.clear()
        self.logger.info("Object history cleared.")
