"""
AI Object Detection and Multi-Object Tracking System
Module: Target Person Tracking (Feature 1)

Lets the user click on a detected person to "lock" onto that
individual's ByteTrack ID. Once locked:

    * the target is highlighted with a dedicated color and a
      "TARGET LOCKED" label,
    * every other detection is drawn normally (targets do not hide
      other objects, they are only highlighted/emphasized),
    * if the ID temporarily disappears (occlusion, frame drop) the
      status becomes "TARGET LOST" instead of immediately clearing,
    * because ByteTrack persists IDs across short gaps, the same ID
      reappearing is automatically picked back up on the next
      `update()` call -- no extra logic is required for "recovery",
      it naturally falls out of matching on `track_id`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import List, TYPE_CHECKING

from core.config import ConfigManager
from utils.logger import ProjectLogger

if TYPE_CHECKING:
    from tracking.tracker import Track


class TargetStatus(Enum):
    """Current state of the target lock."""

    NONE = auto()       # nothing selected
    LOCKED = auto()      # target currently visible
    LOST = auto()        # target selected but not seen this frame


@dataclass(slots=True)
class TargetState:
    """Snapshot of the current target for the visualizer/event logger."""

    status: TargetStatus
    track_id: int | None
    track: "Track | None" = None
    lost_since: float | None = None


class TargetTracker:
    """
    Selects and follows a single person's track ID.

    `select_at(x, y, tracks)` picks the nearest *person* detection to
    the given point (a mouse click). `update(tracks)` must be called
    every frame to refresh whether the target is currently visible.
    """

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.person_class_name: str = self.config.get(
            "target_tracking", "person_class_name", "person"
        )
        self.lost_timeout_seconds: float = self.config.get(
            "target_tracking", "lost_timeout_seconds", 5.0
        )
        self.max_selection_distance: float = self.config.get(
            "target_tracking", "max_selection_distance_px", 250.0
        )

        self._target_id: int | None = None
        self._status: TargetStatus = TargetStatus.NONE
        self._lost_since: float | None = None

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------
    def select_at(self, x: int, y: int, tracks: List["Track"]) -> bool:
        """
        Lock onto the nearest tracked person to point (x, y).

        Returns True if a target was locked, False if no eligible
        person track was found within `max_selection_distance`.
        """

        candidates = [
            track
            for track in tracks
            if track.class_name == self.person_class_name and track.track_id is not None
        ]

        if not candidates:
            self.logger.info("Target selection: no person tracks available.")
            return False

        nearest = min(
            candidates,
            key=lambda track: math.hypot(track.center_x - x, track.center_y - y),
        )
        distance = math.hypot(nearest.center_x - x, nearest.center_y - y)

        if distance > self.max_selection_distance:
            self.logger.info(
                "Target selection: nearest person is %.1fpx away (limit %.1fpx).",
                distance,
                self.max_selection_distance,
            )
            return False

        self._target_id = nearest.track_id
        self._status = TargetStatus.LOCKED
        self._lost_since = None

        self.logger.info("Target locked: track ID %s", self._target_id)
        return True

    def deselect(self) -> None:
        """Clear the current target selection."""

        if self._target_id is not None:
            self.logger.info("Target deselected: track ID %s", self._target_id)

        self._target_id = None
        self._status = TargetStatus.NONE
        self._lost_since = None

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------
    def update(self, tracks: List["Track"]) -> TargetState:
        """
        Refresh target visibility for the current frame's tracks.

        ByteTrack re-assigns the same ID to a re-appearing object
        (within its own internal buffer window), so simply searching
        `tracks` for `self._target_id` each frame is sufficient to
        detect automatic recovery -- no separate re-identification
        logic is needed here.
        """

        if self._target_id is None:
            return TargetState(status=TargetStatus.NONE, track_id=None)

        match = next(
            (track for track in tracks if track.track_id == self._target_id), None
        )

        if match is not None:
            if self._status == TargetStatus.LOST:
                self.logger.info("Target recovered: track ID %s", self._target_id)
            self._status = TargetStatus.LOCKED
            self._lost_since = None
            return TargetState(
                status=TargetStatus.LOCKED, track_id=self._target_id, track=match
            )

        # Not visible this frame.
        if self._status == TargetStatus.LOCKED:
            self._status = TargetStatus.LOST
            self._lost_since = time.time()
            self.logger.info("Target lost: track ID %s", self._target_id)

        elif self._status == TargetStatus.LOST and self._lost_since is not None:
            if time.time() - self._lost_since > self.lost_timeout_seconds:
                self.logger.info(
                    "Target timed out after %.1fs: track ID %s",
                    self.lost_timeout_seconds,
                    self._target_id,
                )
                self.deselect()
                return TargetState(status=TargetStatus.NONE, track_id=None)

        return TargetState(
            status=self._status, track_id=self._target_id, lost_since=self._lost_since
        )

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------
    @property
    def has_target(self) -> bool:
        return self._target_id is not None

    @property
    def target_id(self) -> int | None:
        return self._target_id

    @property
    def status(self) -> TargetStatus:
        return self._status

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(target_id={self._target_id}, status={self._status.name})"
