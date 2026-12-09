"""
AI Object Detection and Multi-Object Tracking System
Module: Motion Trails (Feature 2)

Owns the per-track-id trail of recent center points. Rendering (the
actual anti-aliased, fading polyline drawing) lives in
`utils.trails.draw_fading_trail` so that the data-management concern
(this module) is separate from the drawing concern.

Memory efficiency: every track's trail is a `collections.deque` with a
fixed `maxlen`, so trail length is bounded regardless of how long the
object has been tracked. Trails for IDs that stop appearing are
dropped after a short grace period.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, List, Tuple, TYPE_CHECKING

from core.config import ConfigManager
from utils.logger import ProjectLogger

if TYPE_CHECKING:
    from tracking.tracker import Track

Point = Tuple[int, int]


class TrailManager:
    """Maintains a bounded, fading motion trail for every tracked object."""

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.enabled: bool = self.config.get("motion_trails", "enabled", True)
        self.trail_length: int = self.config.get("motion_trails", "trail_length", 30)
        self.stale_after_seconds: float = self.config.get(
            "motion_trails", "stale_after_seconds", 2.0
        )

        self._trails: Dict[int, Deque[Point]] = {}
        self._last_seen: Dict[int, float] = {}

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(self, tracks: List["Track"]) -> None:
        """Append this frame's center point to each track's trail."""

        if not self.enabled:
            return

        now = time.time()
        seen_ids = set()

        for track in tracks:
            if track.track_id is None:
                continue  # trails require a stable ID

            seen_ids.add(track.track_id)

            trail = self._trails.get(track.track_id)
            if trail is None or trail.maxlen != self.trail_length:
                trail = deque(maxlen=self.trail_length)
                self._trails[track.track_id] = trail

            trail.append((int(track.center_x), int(track.center_y)))
            self._last_seen[track.track_id] = now

        self._prune_stale(now)

    def _prune_stale(self, now: float) -> None:
        """Remove trails for objects that disappeared a while ago."""

        stale_ids = [
            track_id
            for track_id, last_seen in self._last_seen.items()
            if now - last_seen > self.stale_after_seconds
        ]
        for track_id in stale_ids:
            self._trails.pop(track_id, None)
            self._last_seen.pop(track_id, None)

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------
    def get_trail(self, track_id: int) -> Deque[Point] | None:
        return self._trails.get(track_id)

    def all_trails(self) -> Dict[int, Deque[Point]]:
        return self._trails

    def set_trail_length(self, length: int) -> None:
        """Change trail length; existing trails are re-bounded lazily."""

        self.trail_length = max(2, length)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._trails.clear()
        self._last_seen.clear()
        self.logger.info("Motion trails cleared.")

    def __len__(self) -> int:
        return len(self._trails)
