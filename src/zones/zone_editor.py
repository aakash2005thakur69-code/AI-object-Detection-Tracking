"""
AI Object Detection and Multi-Object Tracking System
Module: Interactive Polygon Zone Editor (Feature 5)

Lets the user draw restricted zones directly on the video window:

    Left Click (empty area)  -> add a point to the polygon in progress
    Left Click + Drag        -> move an existing point of a finished zone
    Right Click (empty area) -> finish the current polygon (needs >= 3 pts)
    Right Click (on a point) -> delete that point
    save() / load()          -> JSON storage (delegates to ZoneManager)

The editor owns *interaction* only; zone geometry, occupancy, and
persistence are all handled by `analytics.zones.ZoneManager`, which it
wraps and mutates.
"""

from __future__ import annotations

import math
from typing import List, Optional

import cv2

from analytics.zones import Zone, ZoneManager
from core.config import ConfigManager
from utils.logger import ProjectLogger

Point = tuple[int, int]

HANDLE_RADIUS = 8


class ZoneEditor:
    """Interactive polygon drawing/editing on top of a `ZoneManager`."""

    def __init__(self, zone_manager: ZoneManager) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.zone_manager = zone_manager
        self.active: bool = False

        self._draft_points: List[Point] = []
        self._next_zone_index: int = len(zone_manager.zones) + 1

        # Drag state: which zone/point index is currently being moved.
        self._dragging: Optional[tuple[str, int]] = None

    # ------------------------------------------------------------------
    # Mode control
    # ------------------------------------------------------------------
    def activate(self) -> None:
        self.active = True
        self._draft_points = []
        self.logger.info("Zone editor activated.")

    def deactivate(self) -> None:
        self.active = False
        self._draft_points = []
        self._dragging = None
        self.logger.info("Zone editor deactivated.")

    # ------------------------------------------------------------------
    # Mouse dispatch (matches MouseHandler's expected signature)
    # ------------------------------------------------------------------
    def on_mouse_event(self, event: int, x: int, y: int, flags: int) -> None:
        if not self.active:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self._handle_left_down(x, y)

        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            self._handle_drag(x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self._dragging = None

        elif event == cv2.EVENT_RBUTTONDOWN:
            self._handle_right_click(x, y)

    def _handle_left_down(self, x: int, y: int) -> None:
        # First check whether the click grabs an existing vertex of an
        # already-finished zone (start a drag) instead of adding a new
        # draft point.
        hit = self._find_handle_at(x, y)
        if hit is not None:
            self._dragging = hit
            return

        self._draft_points.append((x, y))
        self.logger.info("Zone point added: (%d, %d)", x, y)

    def _handle_drag(self, x: int, y: int) -> None:
        if self._dragging is None:
            return

        zone_id, point_index = self._dragging
        zone = self.zone_manager.zones.get(zone_id)
        if zone is None or point_index >= len(zone.points):
            self._dragging = None
            return

        zone.points[point_index] = (x, y)

    def _handle_right_click(self, x: int, y: int) -> None:
        # Right click on an existing vertex deletes it.
        hit = self._find_handle_at(x, y)
        if hit is not None:
            zone_id, point_index = hit
            zone = self.zone_manager.zones.get(zone_id)
            if zone is not None and len(zone.points) > point_index:
                removed = zone.points.pop(point_index)
                self.logger.info("Zone point removed from '%s': %s", zone_id, removed)
            return

        # Otherwise, right click finishes the polygon currently being drawn.
        self._finish_polygon()

    def _finish_polygon(self) -> None:
        if len(self._draft_points) < 3:
            self.logger.info(
                "Cannot finish zone: need at least 3 points (have %d).",
                len(self._draft_points),
            )
            return

        zone_id = f"zone_{self._next_zone_index}"
        zone = Zone(zone_id=zone_id, name=zone_id, points=list(self._draft_points))
        self.zone_manager.add_zone(zone)

        self._next_zone_index += 1
        self._draft_points = []

    def _find_handle_at(self, x: int, y: int) -> Optional[tuple[str, int]]:
        for zone_id, zone in self.zone_manager.zones.items():
            for index, (px, py) in enumerate(zone.points):
                if math.hypot(px - x, py - y) <= HANDLE_RADIUS:
                    return zone_id, index
        return None

    # ------------------------------------------------------------------
    # Editing helpers
    # ------------------------------------------------------------------
    def cancel_draft(self) -> None:
        """Discard the polygon currently being drawn (not yet finished)."""

        self._draft_points = []

    def undo_last_point(self) -> bool:
        """Remove the most recent point of the polygon being drawn."""

        if not self._draft_points:
            return False
        removed = self._draft_points.pop()
        self.logger.info("Zone draft point undone: %s", removed)
        return True

    def delete_last_zone(self) -> None:
        if not self.zone_manager.zones:
            return
        last_id = list(self.zone_manager.zones.keys())[-1]
        self.zone_manager.remove_zone(last_id)

    @property
    def draft_points(self) -> List[Point]:
        return self._draft_points

    # ------------------------------------------------------------------
    # Persistence passthrough
    # ------------------------------------------------------------------
    def save(self) -> None:
        self.zone_manager.save()

    def load(self) -> None:
        self.zone_manager.load()
        self._next_zone_index = len(self.zone_manager.zones) + 1
