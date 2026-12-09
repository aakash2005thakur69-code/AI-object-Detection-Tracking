"""
=============================================================
AI Object Detection and Multi-Object Tracking System

Module:
    Visualization

Author:
    Aakash Thakur

Description
-----------
Draws every visual element on video frames.

Features
--------
• Bounding boxes
• Track IDs
• Class labels
• Confidence score
• FPS
• Center points
• System information
• Professional colors

=============================================================
"""

from __future__ import annotations

from typing import Tuple, TYPE_CHECKING

import cv2
import numpy as np

from tracking.tracker import Track
from utils.fps import FPSCounter
from utils.gpu import GPUManager
from core.config import ConfigManager
from utils.logger import ProjectLogger
from visualization.overlays import FeatureOverlayRenderer

if TYPE_CHECKING:
    from analytics.counter import EntryExitCounter
    from analytics.zones import ZoneManager
    from tracking.target_tracker import TargetState
    from tracking.trail_manager import TrailManager
    from zones.zone_editor import ZoneEditor


class Visualizer:
    """
    Draws detections and tracking information.
    """

    def __init__(self) -> None:

        self.logger = ProjectLogger.get_logger()

        self.config = ConfigManager()

        self.gpu = GPUManager()

        self.font = cv2.FONT_HERSHEY_SIMPLEX

        self.font_scale = self.config.get(

            "visualization",

            "font_scale",

            0.6,

        )

        self.line_thickness = self.config.get(

            "visualization",

            "line_thickness",

            2,

        )

        self.show_confidence = self.config.get(

            "visualization",

            "show_confidence",

            True,

        )

        self.show_tracking_id = self.config.get(

            "visualization",

            "show_tracking_id",

            True,

        )

        self.show_class_name = self.config.get(

            "visualization",

            "show_class_name",

            True,

        )

        self.show_fps = self.config.get(

            "visualization",

            "show_fps",

            True,

        )

        # Per-track-id color cache. Using a dedicated RandomState (rather
        # than mutating the global np.random seed on every draw call, which
        # is not thread-safe and silently affects unrelated code) and
        # caching the result avoids recomputing the same color every frame.
        self._color_cache: dict[int, Tuple[int, int, int]] = {}

        # Renders the optional, feature-driven overlays (trails, target
        # lock, counting line, zones, zone-editor draft polygon).
        self.overlays = FeatureOverlayRenderer()

    # =========================================================
    # Color Utility
    # =========================================================

    def get_color(
        self,
        track_id: int | None,
    ) -> Tuple[int, int, int]:
        """
        Return a consistent, cached color for a given track ID.

        Detection-only mode (tracking disabled) may pass track_id=None;
        that case is given a fixed neutral color instead of a random one.
        """

        if track_id is None:
            return (0, 200, 255)

        cached = self._color_cache.get(track_id)

        if cached is not None:
            return cached

        rng = np.random.RandomState(track_id)

        color = rng.randint(0, 255, size=3)

        result = (int(color[0]), int(color[1]), int(color[2]))

        self._color_cache[track_id] = result

        return result

    # =========================================================
    # Draw Bounding Box
    # =========================================================

    def draw_box(

        self,

        frame: np.ndarray,

        track: Track,

    ) -> np.ndarray:
        """
        Draw one tracked object's bounding box.
        """

        color = self.get_color(

            track.track_id

        )

        cv2.rectangle(

            frame,

            (int(track.x1), int(track.y1)),

            (int(track.x2), int(track.y2)),

            color,

            self.line_thickness,

        )

        return frame

    # =========================================================
    # Draw Label
    # =========================================================

    def draw_label(

        self,

        frame: np.ndarray,

        track: Track,

    ) -> np.ndarray:
        """
        Draw label above bounding box.
        """

        label = ""

        if self.show_tracking_id and track.track_id is not None:

            label += f"ID:{track.track_id} "

        if self.show_class_name:

            label += track.class_name

        if self.show_confidence:

            label += f" {track.confidence:.2f}"

        color = self.get_color(

            track.track_id

        )

        cv2.putText(

            frame,

            label,

            (

                int(track.x1),

                int(track.y1) - 10,

            ),

            self.font,

            self.font_scale,

            color,

            2,

            cv2.LINE_AA,

        )

        return frame
    
    # =========================================================
    # Draw Center Point
    # =========================================================

    def draw_center(

        self,

        frame: np.ndarray,

        track: Track,

    ) -> np.ndarray:
        """
        Draw center point of tracked object.
        """

        color = self.get_color(

            track.track_id

        )

        cv2.circle(

            frame,

            (

                int(track.center_x),

                int(track.center_y),

            ),

            4,

            color,

            -1,

            cv2.LINE_AA,

        )

        return frame

    # =========================================================
    # Draw All Tracks
    # =========================================================

    def draw_tracks(

        self,

        frame: np.ndarray,

        tracks: list[Track],

    ) -> np.ndarray:
        """
        Draw all tracked objects.
        """

        for track in tracks:

            frame = self.draw_box(

                frame,

                track,

            )

            frame = self.draw_label(

                frame,

                track,

            )

            frame = self.draw_center(

                frame,

                track,

            )

        return frame

    # =========================================================
    # Draw FPS
    # =========================================================

    def draw_fps(

        self,

        frame: np.ndarray,

        fps_counter: FPSCounter,

    ) -> np.ndarray:
        """
        Draw FPS on screen.
        """

        if not self.show_fps:

            return frame

        fps = fps_counter.get_current_fps()

        cv2.putText(

            frame,

            f"FPS : {fps:.2f}",

            (15, 35),

            self.font,

            0.8,

            (0, 255, 0),

            2,

            cv2.LINE_AA,

        )

        return frame

    # =========================================================
    # Draw Average FPS
    # =========================================================

    def draw_average_fps(

        self,

        frame: np.ndarray,

        fps_counter: FPSCounter,

    ) -> np.ndarray:
        """
        Draw average FPS on screen, alongside the instantaneous value
        drawn by `draw_fps`.
        """

        if not self.show_fps:
            return frame

        average_fps = fps_counter.get_average_fps()

        cv2.putText(
            frame,
            f"Avg FPS : {average_fps:.2f}",
            (200, 35),
            self.font,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        return frame

    # =========================================================
    # Draw Model Name
    # =========================================================

    def draw_model_name(

        self,

        frame: np.ndarray,

        model_name: str,

    ) -> np.ndarray:
        """
        Draw the active model's filename.
        """

        cv2.putText(
            frame,
            f"Model : {model_name}",
            (frame.shape[1] - 260, 35),
            self.font,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return frame

    # =========================================================
    # Draw GPU Information
    # =========================================================

    def draw_gpu_info(

        self,

        frame: np.ndarray,

    ) -> np.ndarray:
        """
        Draw GPU / CPU information.
        """

        device = self.gpu.get_device_name()

        cv2.putText(

            frame,

            f"Device : {device}",

            (15, 65),

            self.font,

            0.6,

            (255, 255, 0),

            2,

            cv2.LINE_AA,

        )

        return frame

    # =========================================================
    # Draw Object Count
    # =========================================================

    def draw_object_count(

        self,

        frame: np.ndarray,

        tracks: list[Track],

    ) -> np.ndarray:
        """
        Display number of tracked objects.
        """

        cv2.putText(

            frame,

            f"Objects : {len(tracks)}",

            (15, 95),

            self.font,

            0.6,

            (0, 255, 255),

            2,

            cv2.LINE_AA,

        )

        return frame
    
    # =========================================================
    # Draw Resolution
    # =========================================================

    def draw_resolution(

        self,

        frame: np.ndarray,

    ) -> np.ndarray:
        """
        Draw frame resolution.
        """

        height, width = frame.shape[:2]

        cv2.putText(

            frame,

            f"Resolution : {width} x {height}",

            (15, 125),

            self.font,

            0.6,

            (255, 200, 0),

            2,

            cv2.LINE_AA,

        )

        return frame

    # =========================================================
    # Draw Inference Time
    # =========================================================

    def draw_inference_time(

        self,

        frame: np.ndarray,

        fps_counter: FPSCounter,

    ) -> np.ndarray:
        """
        Draw average inference time.
        """

        inference = (

            fps_counter.get_average_inference_time()

        )

        cv2.putText(

            frame,

            f"Inference : {inference:.2f} ms",

            (15, 155),

            self.font,

            0.6,

            (0, 200, 255),

            2,

            cv2.LINE_AA,

        )

        return frame

    # =========================================================
    # Draw Timestamp
    # =========================================================

    def draw_timestamp(

        self,

        frame: np.ndarray,

    ) -> np.ndarray:
        """
        Draw current timestamp.
        """

        from datetime import datetime

        timestamp = datetime.now().strftime(

            "%Y-%m-%d %H:%M:%S"

        )

        cv2.putText(

            frame,

            timestamp,

            (15, 185),

            self.font,

            0.6,

            (255, 255, 255),

            2,

            cv2.LINE_AA,

        )

        return frame

    # =========================================================
    # Draw Status
    # =========================================================

    def draw_status(

        self,

        frame: np.ndarray,

        tracking_enabled: bool = True,

    ) -> np.ndarray:
        """
        Draw system status.
        """

        status = (

            "TRACKING : ON"

            if tracking_enabled

            else

            "TRACKING : OFF"

        )

        color = (

            (0, 255, 0)

            if tracking_enabled

            else

            (0, 0, 255)

        )

        cv2.putText(

            frame,

            status,

            (15, 215),

            self.font,

            0.7,

            color,

            2,

            cv2.LINE_AA,

        )

        return frame

    # =========================================================
    # Complete Overlay
    # =========================================================

    def draw_overlay(

        self,

        frame: np.ndarray,

        tracks: list[Track],

        fps_counter: FPSCounter,

        tracking_enabled: bool = True,

        trail_manager: "TrailManager | None" = None,

        target_state: "TargetState | None" = None,

        counter: "EntryExitCounter | None" = None,

        zone_manager: "ZoneManager | None" = None,

        zone_editor: "ZoneEditor | None" = None,

        model_name: str | None = None,

    ) -> np.ndarray:
        """
        Draw every visualization component: the always-on per-object
        boxes/labels plus every optional feature overlay that was
        supplied (trails, target lock, counting line, zones).
        """

        # Feature overlays that should sit *under* the per-object boxes.
        if trail_manager is not None:
            frame = self.overlays.draw_trails(frame, trail_manager)

        if zone_manager is not None:
            frame = self.overlays.draw_zones(frame, zone_manager)

        if counter is not None:
            frame = self.overlays.draw_counting_line(frame, counter)

        frame = self.draw_tracks(

            frame,

            tracks,

        )

        # Feature overlays that should sit *above* the per-object boxes.
        if target_state is not None:
            frame = self.overlays.draw_target(frame, target_state)

        if zone_editor is not None and zone_editor.active:
            frame = self.overlays.draw_zone_draft(frame, zone_editor)

        if model_name:
            frame = self.draw_model_name(frame, model_name)

        frame = self.draw_fps(

            frame,

            fps_counter,

        )

        frame = self.draw_average_fps(

            frame,

            fps_counter,

        )

        frame = self.draw_gpu_info(

            frame,

        )

        frame = self.draw_object_count(

            frame,

            tracks,

        )

        frame = self.draw_resolution(

            frame,

        )

        frame = self.draw_inference_time(

            frame,

            fps_counter,

        )

        frame = self.draw_timestamp(

            frame,

        )

        frame = self.draw_status(

            frame,

            tracking_enabled,

        )

        return frame
    
    # =========================================================
    # Visualization Configuration
    # =========================================================

    def set_show_fps(
        self,
        enabled: bool,
    ) -> None:
        """
        Enable or disable FPS display.
        """

        self.show_fps = enabled

    def set_show_confidence(
        self,
        enabled: bool,
    ) -> None:
        """
        Enable or disable confidence display.
        """

        self.show_confidence = enabled

    def set_show_tracking_id(
        self,
        enabled: bool,
    ) -> None:
        """
        Enable or disable tracking ID display.
        """

        self.show_tracking_id = enabled

    def set_show_class_name(
        self,
        enabled: bool,
    ) -> None:
        """
        Enable or disable class name display.
        """

        self.show_class_name = enabled

    # =========================================================
    # Reset
    # =========================================================

    def reset(self) -> None:
        """
        Restore visualization settings from configuration.
        """

        self.show_confidence = self.config.get(
            "visualization",
            "show_confidence",
            True,
        )

        self.show_tracking_id = self.config.get(
            "visualization",
            "show_tracking_id",
            True,
        )

        self.show_class_name = self.config.get(
            "visualization",
            "show_class_name",
            True,
        )

        self.show_fps = self.config.get(
            "visualization",
            "show_fps",
            True,
        )

        self.logger.info(
            "Visualization settings reset."
        )

    # =========================================================
    # Frame Rendering
    # =========================================================

    def render(
        self,
        frame: np.ndarray,
        tracks: list[Track],
        fps_counter: FPSCounter,
        tracking_enabled: bool = True,
        trail_manager: "TrailManager | None" = None,
        target_state: "TargetState | None" = None,
        counter: "EntryExitCounter | None" = None,
        zone_manager: "ZoneManager | None" = None,
        zone_editor: "ZoneEditor | None" = None,
        model_name: str | None = None,
    ) -> np.ndarray:
        """
        Render a complete annotated frame, including every optional
        feature overlay that was supplied.
        """

        return self.draw_overlay(
            frame=frame,
            tracks=tracks,
            fps_counter=fps_counter,
            tracking_enabled=tracking_enabled,
            trail_manager=trail_manager,
            target_state=target_state,
            counter=counter,
            zone_manager=zone_manager,
            zone_editor=zone_editor,
            model_name=model_name,
        )

    # =========================================================
    # String Representation
    # =========================================================

    def __repr__(self) -> str:

        return (
            f"{self.__class__.__name__}("
            f"fps={self.show_fps}, "
            f"confidence={self.show_confidence}, "
            f"track_id={self.show_tracking_id})"
        )

    def __str__(self) -> str:

        return (
            "Visualizer("
            f"FPS={self.show_fps}, "
            f"Confidence={self.show_confidence}, "
            f"ClassName={self.show_class_name}, "
            f"TrackingID={self.show_tracking_id})"
        )