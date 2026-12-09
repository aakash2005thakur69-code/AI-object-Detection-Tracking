"""
AI Object Detection and Multi-Object Tracking System
Module: FPS Utility

Provides FPS and frame-timing utilities for monitoring the
real-time performance of the application.
"""

from __future__ import annotations

import time
from collections import deque
from statistics import mean

from utils.logger import ProjectLogger


class FPSCounter:
    """Tracks current/average/min/max FPS and inference timing."""

    def __init__(self, averaging_window: int = 30) -> None:
        self.logger = ProjectLogger.get_logger()

        self.window = averaging_window
        self.frame_times: deque[float] = deque(maxlen=self.window)
        self.inference_times: deque[float] = deque(maxlen=self.window)

        self.current_fps = 0.0
        self.average_fps = 0.0
        self.min_fps = float("inf")
        self.max_fps = 0.0
        self.total_frames = 0

        self.start_time = time.perf_counter()
        self._frame_start = 0.0
        self._inference_start = 0.0

    # ------------------------------------------------------------------
    # Frame timing (public API used by the pipeline's main loop)
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start timing the current frame."""
        self._frame_start = time.perf_counter()

    def stop(self) -> None:
        """Stop timing the current frame and update statistics."""
        elapsed = time.perf_counter() - self._frame_start
        self.frame_times.append(elapsed)
        self.total_frames += 1

        if elapsed > 0:
            self.current_fps = 1.0 / elapsed
            self.average_fps = len(self.frame_times) / sum(self.frame_times)
            self.min_fps = min(self.min_fps, self.current_fps)
            self.max_fps = max(self.max_fps, self.current_fps)

    # ------------------------------------------------------------------
    # Inference-only timing (narrower window around detector/tracker call)
    # ------------------------------------------------------------------
    def start_inference(self) -> None:
        """Start timing the model inference step only."""
        self._inference_start = time.perf_counter()

    def end_inference(self) -> None:
        """Stop timing the model inference step only."""
        elapsed = time.perf_counter() - self._inference_start
        self.inference_times.append(elapsed)

    # ------------------------------------------------------------------
    # Getters
    # ------------------------------------------------------------------
    def get_current_fps(self) -> float:
        """Return the most recent instantaneous FPS."""
        return round(self.current_fps, 2)

    def get_average_fps(self) -> float:
        """Return the rolling-average FPS."""
        return round(self.average_fps, 2)

    def get_min_fps(self) -> float:
        """Return the minimum observed FPS."""
        if self.min_fps == float("inf"):
            return 0.0
        return round(self.min_fps, 2)

    def get_max_fps(self) -> float:
        """Return the maximum observed FPS."""
        return round(self.max_fps, 2)

    def get_frame_time_ms(self) -> float:
        """Return the latest full-frame time in milliseconds."""
        if not self.frame_times:
            return 0.0
        return round(self.frame_times[-1] * 1000, 2)

    def get_average_inference_time(self) -> float:
        """Return the rolling-average inference time in milliseconds."""
        if not self.inference_times:
            return 0.0
        return round(mean(self.inference_times) * 1000, 2)

    def get_elapsed_time(self) -> float:
        """Return total elapsed runtime in seconds since creation/reset."""
        return round(time.perf_counter() - self.start_time, 2)

    def get_total_frames(self) -> int:
        """Return the total number of frames processed."""
        return self.total_frames

    def get_performance_summary(self) -> dict[str, float | int]:
        """Return a full snapshot of performance statistics."""
        return {
            "current_fps": self.get_current_fps(),
            "average_fps": self.get_average_fps(),
            "minimum_fps": self.get_min_fps(),
            "maximum_fps": self.get_max_fps(),
            "frame_time_ms": self.get_frame_time_ms(),
            "average_inference_ms": self.get_average_inference_time(),
            "elapsed_time_sec": self.get_elapsed_time(),
            "total_frames": self.get_total_frames(),
        }

    # ------------------------------------------------------------------
    # Reset / logging
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset all performance statistics."""
        self.frame_times.clear()
        self.inference_times.clear()
        self.current_fps = 0.0
        self.average_fps = 0.0
        self.min_fps = float("inf")
        self.max_fps = 0.0
        self.total_frames = 0
        self.start_time = time.perf_counter()
        self._frame_start = 0.0
        self._inference_start = 0.0
        self.logger.info("FPS statistics reset.")

    def log_summary(self) -> None:
        """Log the current performance summary."""
        summary = self.get_performance_summary()

        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("Performance Summary")
        self.logger.info("=" * 60)
        self.logger.info("Current FPS          : %.2f", summary["current_fps"])
        self.logger.info("Average FPS          : %.2f", summary["average_fps"])
        self.logger.info("Minimum FPS          : %.2f", summary["minimum_fps"])
        self.logger.info("Maximum FPS          : %.2f", summary["maximum_fps"])
        self.logger.info("Frame Time           : %.2f ms", summary["frame_time_ms"])
        self.logger.info(
            "Average Inference    : %.2f ms", summary["average_inference_ms"]
        )
        self.logger.info("Elapsed Time         : %.2f sec", summary["elapsed_time_sec"])
        self.logger.info("Processed Frames     : %d", summary["total_frames"])
        self.logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(fps={self.get_current_fps():.2f})"

    def __str__(self) -> str:
        return (
            f"FPSCounter(Current={self.get_current_fps():.2f}, "
            f"Average={self.get_average_fps():.2f}, Frames={self.total_frames})"
        )
