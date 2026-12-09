"""
AI Object Detection and Multi-Object Tracking System
Module: Entry / Exit Counter (Feature 3)

Counts objects crossing a configurable virtual line:
    left -> right increments IN
    right -> left increments OUT

Each track ID is only counted once per physical crossing (we compare
which side of the line the track's center was on last frame vs. this
frame; a crossing is recognized exactly once when the sign flips).
"""

from __future__ import annotations

from typing import Dict, List, Optional, TYPE_CHECKING

from analytics.line import CountingLine
from core.config import ConfigManager
from utils.logger import ProjectLogger

if TYPE_CHECKING:
    from tracking.tracker import Track


class EntryExitCounter:
    """Tracks IN/OUT counts across one configurable counting line."""

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.enabled: bool = self.config.get("entry_exit", "enabled", False)
        self.count_classes: List[str] = self.config.get(
            "entry_exit", "classes", ["person"]
        )

        self.line: Optional[CountingLine] = None
        line_config = self.config.get("entry_exit", "line", None)
        if line_config:
            self.line = CountingLine.from_dict(line_config)

        self.in_count: int = 0
        self.out_count: int = 0

        # Last known side (sign) of the line for each track ID, so we
        # can detect a sign flip == a single crossing event.
        self._last_side: Dict[int, float] = {}

    # ------------------------------------------------------------------
    # Line configuration
    # ------------------------------------------------------------------
    def set_line(self, point1: tuple[int, int], point2: tuple[int, int]) -> None:
        """Define (or redefine) the counting line and activate counting."""

        self.line = CountingLine(point1=point1, point2=point2)
        self._last_side.clear()
        self.enabled = True
        self.logger.info("Counting line set: %s -> %s", point1, point2)

    def clear_line(self) -> None:
        """Remove the counting line and stop counting until a new one is set."""

        self.line = None
        self._last_side.clear()
        self.enabled = False
        self.logger.info("Counting line cleared.")

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(self, tracks: List["Track"]) -> List[tuple[int, str]]:
        """
        Update crossing state for this frame's tracks.

        Returns a list of (track_id, "in" | "out") events that just
        occurred this frame, so the caller can log them.
        """

        events: list[tuple[int, str]] = []

        if not self.enabled or self.line is None:
            return events

        seen_ids = set()

        for track in tracks:
            if track.track_id is None:
                continue
            if self.count_classes and track.class_name not in self.count_classes:
                continue

            seen_ids.add(track.track_id)
            side = self.line.side_of(track.center_x, track.center_y)
            previous_side = self._last_side.get(track.track_id)

            if previous_side is not None and previous_side != 0 and side != 0:
                crossed = (previous_side < 0) != (side < 0)
                if crossed:
                    # side_of() is positive on the "left" of the line
                    # (point1 -> point2 direction) and negative on the
                    # "right". A positive -> negative transition is a
                    # left-to-right crossing, i.e. an entry (IN).
                    if previous_side > 0 > side:
                        self.in_count += 1
                        events.append((track.track_id, "in"))
                        self.logger.info(
                            "Entry counted (track %s). IN=%d",
                            track.track_id,
                            self.in_count,
                        )
                    else:
                        self.out_count += 1
                        events.append((track.track_id, "out"))
                        self.logger.info(
                            "Exit counted (track %s). OUT=%d",
                            track.track_id,
                            self.out_count,
                        )

            self._last_side[track.track_id] = side

        # Forget IDs no longer present, so a re-appearing (new) object
        # with a recycled ID starts fresh rather than reusing stale side.
        stale = [tid for tid in self._last_side if tid not in seen_ids]
        for tid in stale:
            del self._last_side[tid]

        return events

    # ------------------------------------------------------------------
    # Info / reset
    # ------------------------------------------------------------------
    def get_counts(self) -> dict:
        return {"in": self.in_count, "out": self.out_count}

    def reset(self) -> None:
        self.in_count = 0
        self.out_count = 0
        self._last_side.clear()
        self.logger.info("Entry/exit counters reset.")
