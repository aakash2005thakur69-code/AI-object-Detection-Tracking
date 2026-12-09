"""
AI Object Detection and Multi-Object Tracking System
Module: GPU Utility

Provides CUDA/CPU device selection, GPU information, and
memory monitoring for the inference pipeline.
"""

from __future__ import annotations

from typing import Any

import torch

from core.config import ConfigManager
from utils.logger import ProjectLogger


class GPUManager:
    """Selects and monitors the compute device used for inference."""

    def __init__(self) -> None:
        self.logger = ProjectLogger.get_logger()
        self.config = ConfigManager()

        self.preferred_device = self.config.get(
            "model", "device", "auto"
        ).lower()

        self.device = self._select_device()

        # Cached once at startup: querying the driver every frame is wasteful.
        self._device_name = self._resolve_device_name()

    # ------------------------------------------------------------------
    # Device selection
    # ------------------------------------------------------------------
    def _select_device(self) -> torch.device:
        """Resolve the torch device based on config and hardware."""
        if self.preferred_device == "cpu":
            self.logger.info("Using CPU for inference (forced by config).")
            return torch.device("cpu")

        if self.preferred_device == "cuda" and not torch.cuda.is_available():
            self.logger.warning(
                "Config requested CUDA but no CUDA device is available. "
                "Falling back to CPU."
            )
            return torch.device("cpu")

        if torch.cuda.is_available():
            self.logger.info("CUDA device detected.")
            return torch.device("cuda")

        self.logger.warning("CUDA unavailable. Falling back to CPU.")
        return torch.device("cpu")

    def _resolve_device_name(self) -> str:
        if not self.is_cuda_available() or self.device.type != "cuda":
            return "CPU"
        return torch.cuda.get_device_name(0)

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------
    def get_device(self) -> torch.device:
        """Return the selected torch.device."""
        return self.device

    def is_cuda_available(self) -> bool:
        """Return True if CUDA is available on this machine."""
        return torch.cuda.is_available()

    def get_device_name(self) -> str:
        """Return the (cached) human-readable device name."""
        return self._device_name

    def get_cuda_version(self) -> str:
        """Return the CUDA runtime version used by torch."""
        return torch.version.cuda or "Unavailable"

    def get_device_count(self) -> int:
        """Return number of visible CUDA devices."""
        if not self.is_cuda_available():
            return 0
        return torch.cuda.device_count()

    def get_total_memory(self) -> float:
        """Return total GPU memory in GB."""
        if not self.is_cuda_available():
            return 0.0
        properties = torch.cuda.get_device_properties(0)
        return properties.total_memory / (1024 ** 3)

    def get_allocated_memory(self) -> float:
        """Return currently allocated GPU memory in GB."""
        if not self.is_cuda_available():
            return 0.0
        return torch.cuda.memory_allocated() / (1024 ** 3)

    def get_reserved_memory(self) -> float:
        """Return currently reserved (cached) GPU memory in GB."""
        if not self.is_cuda_available():
            return 0.0
        return torch.cuda.memory_reserved() / (1024 ** 3)

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------
    def clear_cache(self) -> None:
        """Release cached (unused) GPU memory back to the driver."""
        if self.is_cuda_available():
            torch.cuda.empty_cache()
            self.logger.info("GPU cache cleared successfully.")

    # ------------------------------------------------------------------
    # Information
    # ------------------------------------------------------------------
    def get_gpu_info(self) -> dict[str, Any]:
        """Return a snapshot of GPU state."""
        return {
            "device": str(self.device),
            "gpu_name": self.get_device_name(),
            "cuda_available": self.is_cuda_available(),
            "cuda_version": self.get_cuda_version(),
            "device_count": self.get_device_count(),
            "total_memory_gb": round(self.get_total_memory(), 2),
            "allocated_memory_gb": round(self.get_allocated_memory(), 2),
            "reserved_memory_gb": round(self.get_reserved_memory(), 2),
        }

    def print_gpu_info(self) -> None:
        """Log a formatted GPU information block."""
        info = self.get_gpu_info()

        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("GPU Information")
        self.logger.info("=" * 60)
        self.logger.info("Device           : %s", info["device"])
        self.logger.info("GPU Name         : %s", info["gpu_name"])
        self.logger.info("CUDA Available   : %s", info["cuda_available"])
        self.logger.info("CUDA Version     : %s", info["cuda_version"])
        self.logger.info("Device Count     : %d", info["device_count"])
        self.logger.info("Total Memory     : %.2f GB", info["total_memory_gb"])
        self.logger.info("Allocated Memory : %.2f GB", info["allocated_memory_gb"])
        self.logger.info("Reserved Memory  : %.2f GB", info["reserved_memory_gb"])
        self.logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(device='{self.device}')"

    def __str__(self) -> str:
        info = self.get_gpu_info()
        return (
            f"GPUManager(device={info['device']}, "
            f"gpu={info['gpu_name']}, cuda={info['cuda_available']})"
        )
