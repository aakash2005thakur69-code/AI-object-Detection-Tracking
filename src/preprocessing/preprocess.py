"""
AI Object Detection and Multi-Object Tracking System
Module: Frame Preprocessor

Performs lightweight preprocessing before a frame is handed to
YOLO. Note that Ultralytics' predict()/track() already performs
its own internal letterbox resize to `imgsz` before inference, so
this module intentionally does NOT force a resize on every frame
by default -- doing so would be a redundant CPU-side resize/copy
on every single frame, which matters on a Ryzen 7 + RTX 3050
laptop budget. Letterboxing is still available (e.g. for a
consistent display size) but is opt-in.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from core.config import ConfigManager
from utils.logger import ProjectLogger


class FramePreprocessor:
    """Handles optional preprocessing operations before YOLO inference."""

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.target_width = self.config.get("camera", "width", 1280)
        self.target_height = self.config.get("camera", "height", 720)

        # All disabled by default: YOLO handles resizing internally, and
        # blur/CLAHE are optional enhancements for degraded input sources.
        self.enable_letterbox = False
        self.enable_blur = False
        self.enable_clahe = False

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validate_frame(self, frame: np.ndarray) -> bool:
        """Return True if the frame is non-empty and usable."""
        if frame is None:
            return False
        if frame.size == 0:
            return False
        return True

    # ------------------------------------------------------------------
    # Resize
    # ------------------------------------------------------------------
    def resize(self, frame: np.ndarray, width: int, height: int) -> np.ndarray:
        """Resize a frame to an explicit width/height (no aspect preservation)."""
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

    # ------------------------------------------------------------------
    # Color conversion
    # ------------------------------------------------------------------
    def bgr_to_rgb(self, frame: np.ndarray) -> np.ndarray:
        """Convert a BGR frame to RGB."""
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def rgb_to_bgr(self, frame: np.ndarray) -> np.ndarray:
        """Convert an RGB frame to BGR."""
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------------
    # Image enhancement
    # ------------------------------------------------------------------
    def apply_gaussian_blur(self, frame: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """Apply a Gaussian blur (useful to suppress sensor noise)."""
        return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)

    def apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        """Improve local contrast using CLAHE (helps in low-light input)."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)

        merged = cv2.merge((l_channel, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # ------------------------------------------------------------------
    # Letterbox resize (opt-in)
    # ------------------------------------------------------------------
    def letterbox(
        self,
        frame: np.ndarray,
        color: tuple[int, int, int] = (114, 114, 114),
    ) -> np.ndarray:
        """Resize while preserving aspect ratio, padding to target size."""
        height, width = frame.shape[:2]

        scale = min(self.target_width / width, self.target_height / height)
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        resized = cv2.resize(
            frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR
        )

        canvas = np.full(
            (self.target_height, self.target_width, 3), color, dtype=np.uint8
        )

        x_offset = (self.target_width - new_width) // 2
        y_offset = (self.target_height - new_height) // 2

        canvas[
            y_offset:y_offset + new_height, x_offset:x_offset + new_width
        ] = resized

        return canvas

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def get_metadata(self, frame: np.ndarray) -> dict[str, Any]:
        """Return basic metadata about a frame."""
        height, width = frame.shape[:2]
        channels = frame.shape[2] if len(frame.shape) == 3 else 1

        return {
            "width": width,
            "height": height,
            "channels": channels,
            "dtype": str(frame.dtype),
            "size": frame.size,
        }

    # ------------------------------------------------------------------
    # Complete pipeline
    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply the configured (opt-in) preprocessing steps.

        By default this only validates the frame and returns it
        unchanged, since YOLO performs its own resize internally.
        """
        if not self.validate_frame(frame):
            raise ValueError("Invalid input frame.")

        if self.enable_letterbox:
            frame = self.letterbox(frame)

        if self.enable_blur:
            frame = self.apply_gaussian_blur(frame)

        if self.enable_clahe:
            frame = self.apply_clahe(frame)

        return frame

    # ------------------------------------------------------------------
    # Configuration toggles
    # ------------------------------------------------------------------
    def enable_letterbox_resize(self, enabled: bool = True) -> None:
        """Enable/disable letterbox resizing to camera width/height."""
        self.enable_letterbox = enabled

    def enable_gaussian_blur(self, enabled: bool = True) -> None:
        """Enable/disable Gaussian blur."""
        self.enable_blur = enabled

    def enable_clahe_enhancement(self, enabled: bool = True) -> None:
        """Enable/disable CLAHE contrast enhancement."""
        self.enable_clahe = enabled

    def reset(self) -> None:
        """Restore default (all-disabled) preprocessing settings."""
        self.enable_letterbox = False
        self.enable_blur = False
        self.enable_clahe = False
        self.logger.info("Preprocessing settings reset.")

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}"
            f"(width={self.target_width}, height={self.target_height})"
        )

    def __str__(self) -> str:
        return (
            f"FramePreprocessor({self.target_width}x{self.target_height}, "
            f"letterbox={self.enable_letterbox}, blur={self.enable_blur}, "
            f"clahe={self.enable_clahe})"
        )
