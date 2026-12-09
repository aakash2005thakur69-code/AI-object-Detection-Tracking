"""
AI Object Detection and Multi-Object Tracking System
Module: Mouse Interaction Handler

Thin wrapper around `cv2.setMouseCallback` that turns raw OpenCV
mouse events into an `InteractionMode`-aware dispatch, so the
pipeline can route clicks to whichever feature is currently active
(target selection, counting-line drawing, or zone editing) without
each of those modules touching OpenCV directly.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Callable, Optional

import cv2

from core.config import ConfigManager
from utils.logger import ProjectLogger


class InteractionMode(Enum):
    """What a left/right click currently means."""

    TARGET_SELECT = auto()
    LINE_EDIT = auto()
    ZONE_EDIT = auto()
    IDLE = auto()


class MouseHandler:
    """
    Registers a single OpenCV mouse callback on a named window and
    dispatches events to mode-specific handler callables.

    Each handler callable receives `(event, x, y, flags)` using the
    standard `cv2.EVENT_*` constants, matching a plain
    `cv2.setMouseCallback` callback's signature.
    """

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        default_mode_name = self.config.get("mouse", "default_mode", "target_select")
        self.mode: InteractionMode = {
            "target_select": InteractionMode.TARGET_SELECT,
            "line_edit": InteractionMode.LINE_EDIT,
            "zone_edit": InteractionMode.ZONE_EDIT,
        }.get(default_mode_name, InteractionMode.TARGET_SELECT)

        self.last_position: tuple[int, int] = (0, 0)

        self._handlers: dict[InteractionMode, Callable] = {}
        self._bound_window: Optional[str] = None

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def register(self, mode: InteractionMode, handler: Callable) -> None:
        """Register the callable invoked while `mode` is active."""

        self._handlers[mode] = handler

    def bind(self, window_name: str) -> None:
        """Attach this handler's dispatch to an OpenCV window."""

        cv2.setMouseCallback(window_name, self._on_mouse_event)
        self._bound_window = window_name

    def set_mode(self, mode: InteractionMode) -> None:
        if mode != self.mode:
            self.logger.info("Interaction mode changed: %s -> %s", self.mode.name, mode.name)
        self.mode = mode

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def _on_mouse_event(self, event: int, x: int, y: int, flags: int, userdata=None) -> None:
        self.last_position = (x, y)

        handler = self._handlers.get(self.mode)
        if handler is not None:
            handler(event, x, y, flags)
