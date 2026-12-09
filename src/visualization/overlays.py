"""
AI Object Detection and Multi-Object Tracking System
Module: Feature Overlays (Feature 8: Professional Visualization)

Draws every "feature" overlay on top of the base detection/tracking
visualization produced by `visualization.draw.Visualizer`:

    * motion trails
    * target-lock indicator ("TARGET LOCKED" / "TARGET LOST")
    * the entry/exit counting line + IN/OUT panel
    * restricted zones (idle/occupied/alert) + occupancy counts
    * the zone editor's in-progress polygon

Kept separate from `draw.py` so the "always on" per-object drawing
(boxes/labels) stays independent from these optional, feature-driven
overlays.
"""

from __future__ import annotations

from typing import List, TYPE_CHECKING

import cv2
import numpy as np

from utils.trails import draw_fading_trail
from visualization.colors import ColorPalette

if TYPE_CHECKING:
    from analytics.counter import EntryExitCounter
    from analytics.zones import ZoneManager
    from tracking.target_tracker import TargetState, TargetStatus
    from tracking.trail_manager import TrailManager
    from zones.zone_editor import ZoneEditor

FONT = cv2.FONT_HERSHEY_SIMPLEX


class FeatureOverlayRenderer:
    """Draws all optional feature overlays onto an already-annotated frame."""

    def __init__(self, palette: ColorPalette | None = None) -> None:
        self.palette = palette or ColorPalette()

    # ------------------------------------------------------------------
    # Motion trails (Feature 2)
    # ------------------------------------------------------------------
    def draw_trails(self, frame: np.ndarray, trail_manager: "TrailManager") -> np.ndarray:
        for track_id, trail in trail_manager.all_trails().items():
            if len(trail) < 2:
                continue
            color = self.palette.for_track(track_id)
            frame = draw_fading_trail(frame, list(trail), color)
        return frame

    # ------------------------------------------------------------------
    # Target lock indicator (Feature 1)
    # ------------------------------------------------------------------
    def draw_target(self, frame: np.ndarray, target_state: "TargetState") -> np.ndarray:
        from tracking.target_tracker import TargetStatus  # local import avoids cycle

        if target_state.status == TargetStatus.NONE:
            return frame

        if target_state.status == TargetStatus.LOCKED and target_state.track is not None:
            track = target_state.track
            color = self.palette.TARGET_LOCKED

            cv2.rectangle(
                frame,
                (int(track.x1), int(track.y1)),
                (int(track.x2), int(track.y2)),
                color,
                3,
                cv2.LINE_AA,
            )

            label = "TARGET LOCKED"
            (text_w, text_h), _ = cv2.getTextSize(label, FONT, 0.7, 2)
            top_left = (int(track.x1), max(0, int(track.y1) - text_h - 18))

            cv2.rectangle(
                frame,
                top_left,
                (top_left[0] + text_w + 10, top_left[1] + text_h + 10),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (top_left[0] + 5, top_left[1] + text_h + 3),
                FONT,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            return frame

        # LOST: no box to anchor to, so show a banner near the top.
        label = f"TARGET LOST (ID {target_state.track_id})"
        cv2.putText(
            frame,
            label,
            (15, frame.shape[0] - 20),
            FONT,
            0.8,
            self.palette.TARGET_LOST,
            2,
            cv2.LINE_AA,
        )
        return frame

    # ------------------------------------------------------------------
    # Entry / exit counting line (Feature 3)
    # ------------------------------------------------------------------
    def draw_counting_line(self, frame: np.ndarray, counter: "EntryExitCounter") -> np.ndarray:
        if counter.line is None:
            return frame

        p1, p2 = counter.line.as_tuple()
        cv2.line(frame, p1, p2, self.palette.LINE_COLOR, 2, cv2.LINE_AA)
        cv2.circle(frame, p1, 5, self.palette.LINE_IN_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, p2, 5, self.palette.LINE_OUT_COLOR, -1, cv2.LINE_AA)

        counts = counter.get_counts()
        text = f"IN: {counts['in']}   OUT: {counts['out']}"
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        cv2.putText(
            frame, text, (mid_x - 60, mid_y - 12), FONT, 0.7,
            self.palette.TEXT_PRIMARY, 2, cv2.LINE_AA,
        )
        return frame

    # ------------------------------------------------------------------
    # Restricted zones (Feature 4)
    # ------------------------------------------------------------------
    def draw_zones(self, frame: np.ndarray, zone_manager: "ZoneManager") -> np.ndarray:
        for zone in zone_manager.zones.values():
            if len(zone.points) < 2:
                continue

            polygon = np.array(zone.points, dtype=np.int32)
            color = self.palette.ZONE_ALERT if zone.is_alert else self.palette.ZONE_IDLE

            if len(zone.points) >= 3:
                overlay = frame.copy()
                cv2.fillPoly(overlay, [polygon], color)
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, dst=frame)

            cv2.polylines(frame, [polygon], True, color, 2, cv2.LINE_AA)

            label_pos = tuple(polygon[0])
            label = f"{zone.name} | occ:{zone.occupancy} total:{zone.total_entries}"
            if zone.is_alert:
                label = "ALERT | " + label

            cv2.putText(
                frame, label, (label_pos[0], max(20, label_pos[1] - 10)),
                FONT, 0.6, color, 2, cv2.LINE_AA,
            )

        return frame

    def draw_zone_draft(self, frame: np.ndarray, zone_editor: "ZoneEditor") -> np.ndarray:
        """Draw the polygon currently being placed by the zone editor."""

        points = zone_editor.draft_points
        if not points:
            return frame

        for point in points:
            cv2.circle(frame, point, 5, (255, 255, 255), -1, cv2.LINE_AA)

        if len(points) >= 2:
            cv2.polylines(
                frame, [np.array(points, dtype=np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA
            )

        cv2.putText(
            frame,
            "ZONE EDITOR: L-click=add point | R-click=finish polygon",
            (15, frame.shape[0] - 20),
            FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
        )
        return frame
