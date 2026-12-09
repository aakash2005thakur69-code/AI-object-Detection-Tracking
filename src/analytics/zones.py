"""
AI Object Detection and Multi-Object Tracking System
Module: Restricted Zone Detection (Feature 4) + Zone Storage (Feature 5)

Defines polygon zones and tracks, per zone:
    * current occupants (which track IDs are inside right now)
    * current occupancy count
    * total entries (cumulative count of "enter" events)
    * alert state (True whenever occupancy > 0)

Zones are stored as simple JSON so the interactive editor
(`zones.zone_editor.ZoneEditor`) can save/load them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, TYPE_CHECKING

import cv2
import numpy as np

from core.config import ConfigManager
from utils.logger import ProjectLogger

if TYPE_CHECKING:
    from tracking.tracker import Track


@dataclass(slots=True)
class Zone:
    """A single polygon restricted zone."""

    zone_id: str
    name: str
    points: List[tuple[int, int]]
    occupants: Set[int] = field(default_factory=set)
    total_entries: int = 0

    def contains(self, x: float, y: float) -> bool:
        """Point-in-polygon test using OpenCV's implementation."""

        if len(self.points) < 3:
            return False

        polygon = np.array(self.points, dtype=np.int32)
        result = cv2.pointPolygonTest(polygon, (float(x), float(y)), False)
        return result >= 0

    @property
    def occupancy(self) -> int:
        return len(self.occupants)

    @property
    def is_alert(self) -> bool:
        return self.occupancy > 0

    def to_dict(self) -> dict:
        return {"id": self.zone_id, "name": self.name, "points": [list(p) for p in self.points]}

    @classmethod
    def from_dict(cls, data: dict) -> "Zone":
        return cls(
            zone_id=data["id"],
            name=data.get("name", data["id"]),
            points=[tuple(point) for point in data["points"]],
        )


class ZoneManager:
    """Owns every configured zone, occupancy tracking, and JSON storage."""

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.enabled: bool = self.config.get("restricted_zones", "enabled", False)
        self.watch_classes: List[str] = self.config.get(
            "restricted_zones", "classes", ["person"]
        )
        self.storage_path = Path(
            self.config.get(
                "restricted_zones", "storage_path", "configs/zones.json"
            )
        )

        self.zones: Dict[str, Zone] = {}

        if self.config.get("restricted_zones", "load_on_start", True):
            self.load()

    # ------------------------------------------------------------------
    # Zone management
    # ------------------------------------------------------------------
    def add_zone(self, zone: Zone) -> None:
        self.zones[zone.zone_id] = zone
        self.logger.info("Zone added: %s (%d points).", zone.zone_id, len(zone.points))

    def remove_zone(self, zone_id: str) -> None:
        if self.zones.pop(zone_id, None) is not None:
            self.logger.info("Zone removed: %s", zone_id)

    def clear_zones(self) -> None:
        self.zones.clear()

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(self, tracks: List["Track"]) -> List[tuple[str, int, str]]:
        """
        Recompute occupancy for every zone against this frame's tracks.

        Returns a list of (zone_id, track_id, "enter" | "exit") events
        that occurred this frame.
        """

        events: list[tuple[str, int, str]] = []

        if not self.enabled or not self.zones:
            return events

        eligible = [
            track
            for track in tracks
            if track.track_id is not None
            and (not self.watch_classes or track.class_name in self.watch_classes)
        ]

        for zone in self.zones.values():
            currently_inside = {
                track.track_id
                for track in eligible
                if zone.contains(track.center_x, track.center_y)
            }

            entered = currently_inside - zone.occupants
            exited = zone.occupants - currently_inside

            for track_id in entered:
                zone.total_entries += 1
                events.append((zone.zone_id, track_id, "enter"))
                self.logger.info(
                    "Zone enter: track %s -> zone '%s' (occupancy will be %d).",
                    track_id,
                    zone.zone_id,
                    len(currently_inside),
                )

            for track_id in exited:
                events.append((zone.zone_id, track_id, "exit"))
                self.logger.info(
                    "Zone exit: track %s <- zone '%s'.", track_id, zone.zone_id
                )

            zone.occupants = currently_inside

        return events

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: Path | None = None) -> None:
        """Save all zones (geometry only) to JSON."""

        path = path or self.storage_path
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {"zones": [zone.to_dict() for zone in self.zones.values()]}

        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        self.logger.info("Saved %d zone(s) to %s", len(self.zones), path)

    def load(self, path: Path | None = None) -> None:
        """Load zones from JSON if the file exists (silently skips otherwise)."""

        path = path or self.storage_path

        if not path.exists():
            return

        try:
            with open(path, "r", encoding="utf-8") as file:
                payload = json.load(file)
        except (json.JSONDecodeError, OSError) as error:
            self.logger.warning("Failed to load zones from %s: %s", path, error)
            return

        self.zones.clear()
        for zone_data in payload.get("zones", []):
            zone = Zone.from_dict(zone_data)
            self.zones[zone.zone_id] = zone

        self.logger.info("Loaded %d zone(s) from %s", len(self.zones), path)

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------
    def get_summary(self) -> dict:
        return {
            zone_id: {
                "occupancy": zone.occupancy,
                "total_entries": zone.total_entries,
                "alert": zone.is_alert,
            }
            for zone_id, zone in self.zones.items()
        }

    def reset_statistics(self) -> None:
        for zone in self.zones.values():
            zone.occupants = set()
            zone.total_entries = 0
