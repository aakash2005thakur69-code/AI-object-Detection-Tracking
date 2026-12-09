"""
WebVisualizer: the existing Visualizer minus the desktop HUD.

The desktop app burns FPS / device / resolution / timestamp text into every
frame. In the dashboard those values are shown in the UI (from real pipeline
numbers), so repeating them on the video would be clutter. Everything that is
actual detection output is still drawn by the ORIGINAL Visualizer methods:
boxes, labels, IDs, trails, target lock, zones and the counting line.
"""

from __future__ import annotations

from visualization.draw import Visualizer


class WebVisualizer(Visualizer):
    """Same drawing code as Visualizer; the HUD text is optional (off by default)."""

    show_hud: bool = False

    def draw_overlay(  # noqa: PLR0913 - signature mirrors the parent
        self,
        frame,
        tracks,
        fps_counter,
        tracking_enabled=True,
        trail_manager=None,
        target_state=None,
        counter=None,
        zone_manager=None,
        zone_editor=None,
        model_name=None,
    ):
        if self.show_hud:
            return super().draw_overlay(
                frame, tracks, fps_counter, tracking_enabled, trail_manager,
                target_state, counter, zone_manager, zone_editor, model_name,
            )

        if trail_manager is not None and trail_manager.enabled:
            frame = self.overlays.draw_trails(frame, trail_manager)
        if zone_manager is not None:
            frame = self.overlays.draw_zones(frame, zone_manager)
        if counter is not None:
            frame = self.overlays.draw_counting_line(frame, counter)

        frame = self.draw_tracks(frame, tracks)

        if target_state is not None:
            frame = self.overlays.draw_target(frame, target_state)
        return frame
