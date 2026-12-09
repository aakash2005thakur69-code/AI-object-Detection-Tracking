"""
AI Object Detection and Multi-Object Tracking System
Module: Trail Drawing Utility

Pure drawing helper for motion trails. Kept separate from
`tracking.trail_manager` (which owns the *data*) so the rendering
concern can be reused or swapped independently.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[int, int]
Color = Tuple[int, int, int]


def draw_fading_trail(
    frame: np.ndarray,
    points: Sequence[Point],
    color: Color,
    max_thickness: int = 3,
) -> np.ndarray:
    """
    Draw a smooth, anti-aliased polyline whose older segments fade
    towards transparent/black and whose thickness tapers with age.

    `points` is expected oldest-first (as produced by a
    `collections.deque` trail with `maxlen`).
    """

    count = len(points)
    if count < 2:
        return frame

    overlay = frame.copy()

    for index in range(1, count):
        # Newer segments (higher index) are more opaque and thicker.
        progress = index / (count - 1)
        alpha = 0.15 + 0.85 * progress
        thickness = max(1, int(max_thickness * progress))

        faded_color = (
            int(color[0] * alpha),
            int(color[1] * alpha),
            int(color[2] * alpha),
        )

        cv2.line(
            overlay,
            points[index - 1],
            points[index],
            faded_color,
            thickness,
            cv2.LINE_AA,
        )

    # Blend the faded overlay back onto the frame so trail segments
    # never fully occlude what's underneath.
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, dst=frame)
    return frame
