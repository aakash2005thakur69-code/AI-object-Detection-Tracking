"""
AI Object Detection and Multi-Object Tracking System
Module: Event Logger (Feature 7)

Generates structured events for target selection/loss/recovery,
entry/exit crossings, and zone enter/exit, and records them through
the existing `ProjectLogger`. Events are also buffered in memory (and
optionally appended to a JSON-lines file) so they can be reviewed or
exported after a run.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
from typing import Any, List

from core.config import ConfigManager
from utils.logger import ProjectLogger


class EventType(str, Enum):
    TARGET_SELECTED = "target_selected"
    TARGET_LOST = "target_lost"
    TARGET_RECOVERED = "target_recovered"
    ENTRY = "entry"
    EXIT = "exit"
    ZONE_ENTER = "zone_enter"
    ZONE_EXIT = "zone_exit"


@dataclass(slots=True)
class Event:
    """One structured, timestamped application event."""

    type: EventType
    timestamp: float
    track_id: int | None = None
    zone_id: str | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["type"] = self.type.value
        return data


class EventLogger:
    """
    Records domain events using the project's existing Logger, and
    keeps an in-memory (and optionally on-disk) event history.
    """

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.enabled: bool = self.config.get("events", "enabled", True)
        self.persist_to_file: bool = self.config.get("events", "persist_to_file", False)
        self.output_path = Path(
            self.config.get("events", "output_path", "outputs/logs/events.jsonl")
        )

        self._events: List[Event] = []

        if self.persist_to_file:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def record(
        self,
        event_type: EventType,
        track_id: int | None = None,
        zone_id: str | None = None,
        **details: Any,
    ) -> Event:
        """Record one event: log it, buffer it, and optionally persist it."""

        event = Event(
            type=event_type,
            timestamp=time.time(),
            track_id=track_id,
            zone_id=zone_id,
            details=details or None,
        )

        if not self.enabled:
            return event

        self._events.append(event)

        self.logger.info(
            "EVENT %-16s track=%s zone=%s %s",
            event_type.value,
            track_id,
            zone_id,
            details if details else "",
        )

        if self.persist_to_file:
            self._append_to_file(event)

        return event

    def _append_to_file(self, event: Event) -> None:
        try:
            with open(self.output_path, "a", encoding="utf-8") as file:
                file.write(json.dumps(event.to_dict()) + "\n")
        except OSError as error:
            self.logger.warning("Failed to persist event to disk: %s", error)

    # ------------------------------------------------------------------
    # Convenience wrappers (Feature 7 event types)
    # ------------------------------------------------------------------
    def target_selected(self, track_id: int) -> None:
        self.record(EventType.TARGET_SELECTED, track_id=track_id)

    def target_lost(self, track_id: int) -> None:
        self.record(EventType.TARGET_LOST, track_id=track_id)

    def target_recovered(self, track_id: int) -> None:
        self.record(EventType.TARGET_RECOVERED, track_id=track_id)

    def entry(self, track_id: int) -> None:
        self.record(EventType.ENTRY, track_id=track_id)

    def exit(self, track_id: int) -> None:
        self.record(EventType.EXIT, track_id=track_id)

    def zone_enter(self, zone_id: str, track_id: int) -> None:
        self.record(EventType.ZONE_ENTER, track_id=track_id, zone_id=zone_id)

    def zone_exit(self, zone_id: str, track_id: int) -> None:
        self.record(EventType.ZONE_EXIT, track_id=track_id, zone_id=zone_id)

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------
    def get_events(self) -> List[Event]:
        return list(self._events)

    def reset(self) -> None:
        self._events.clear()
