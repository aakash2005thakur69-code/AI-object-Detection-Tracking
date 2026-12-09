"""
AI Object Detection and Multi-Object Tracking System
Module: Color Palette

Centralizes every "semantic" color used by the visualization layer
(target lock, alerts, zone states, counting-line direction, etc.) so
colors are defined once and referenced everywhere else. Per-track
colors (used for boxes/labels/trails) are also generated here so the
same color is reused consistently between the bounding box, its trail,
and its history entry.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

Color = Tuple[int, int, int]  # BGR, OpenCV convention


class ColorPalette:
    """Deterministic color generator plus fixed semantic colors."""

    # ------------------------------------------------------------------
    # Fixed semantic colors (BGR)
    # ------------------------------------------------------------------
    TARGET_LOCKED: Color = (0, 0, 255)        # red
    TARGET_LOST: Color = (0, 165, 255)        # orange
    UNTRACKED: Color = (0, 200, 255)          # amber, used when track_id is None

    ZONE_IDLE: Color = (255, 200, 0)          # blue outline
    ZONE_OCCUPIED: Color = (0, 140, 255)      # orange fill/outline
    ZONE_ALERT: Color = (0, 0, 255)           # red, alert state

    LINE_COLOR: Color = (255, 255, 255)
    LINE_IN_COLOR: Color = (0, 255, 0)
    LINE_OUT_COLOR: Color = (0, 0, 255)

    TEXT_PRIMARY: Color = (255, 255, 255)
    TEXT_SUCCESS: Color = (0, 255, 0)
    TEXT_WARNING: Color = (0, 165, 255)
    TEXT_DANGER: Color = (0, 0, 255)

    PANEL_BACKGROUND: Color = (20, 20, 20)

    def __init__(self) -> None:
        self._cache: dict[int, Color] = {}

    # ------------------------------------------------------------------
    # Per-track deterministic color
    # ------------------------------------------------------------------
    def for_track(self, track_id: int | None) -> Color:
        """
        Return a stable, visually distinct color for a track ID.

        The same track ID always produces the same color for the
        lifetime of the process, so a box/trail/history entry that all
        share the same track look visually connected. Untracked
        detections (track_id is None) get a fixed neutral color.
        """

        if track_id is None:
            return self.UNTRACKED

        cached = self._cache.get(track_id)
        if cached is not None:
            return cached

        # Golden-ratio hue stepping gives well-separated colors even
        # for consecutive integer IDs (unlike naive random RGB, which
        # frequently produces similar-looking neighbors).
        hue = (track_id * 0.61803398875) % 1.0
        rgb = self._hsv_to_bgr(hue, 0.85, 1.0)
        self._cache[track_id] = rgb
        return rgb

    @staticmethod
    def _hsv_to_bgr(h: float, s: float, v: float) -> Color:
        """Convert HSV (0..1 each) to an OpenCV-style BGR int tuple."""

        i = int(h * 6.0)
        f = h * 6.0 - i
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)
        i %= 6

        r, g, b = [ 
            (v, t, p),
            (q, v, p),
            (p, v, t),
            (p, q, v),
            (t, p, v),
            (v, p, q),
        ][i]

        return (int(b * 255), int(g * 255), int(r * 255))

    def fade(self, color: Color, alpha: float) -> Color:
        """Fade a BGR color towards black by `alpha` in [0, 1] (1 = full)."""

        alpha = float(np.clip(alpha, 0.0, 1.0))
        return (int(color[0] * alpha), int(color[1] * alpha), int(color[2] * alpha))

    def clear(self) -> None:
        """Drop all cached per-track colors."""

        self._cache.clear()
