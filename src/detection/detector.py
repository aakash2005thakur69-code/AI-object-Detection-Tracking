"""
=============================================================
AI Object Detection and Multi-Object Tracking System

Module:
    YOLO11 Object Detector

Author:
    Aakash Thakur

Description
-----------
This module is responsible for loading the YOLO11 model,
performing inference, parsing detections, and preparing
results for the tracking pipeline.

Features
--------
• Automatic model loading
• CUDA / CPU support
• FP16 inference
• Config-driven parameters
• Detection parsing
• Exception handling
• Future-ready for tracking
=============================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from core.config import ConfigManager
from utils.gpu import GPUManager
from utils.logger import ProjectLogger


# ============================================================
# Detection Data Structure
# ============================================================

@dataclass(slots=True)
class Detection:
    """
    Represents one detected object.
    """

    class_id: int

    class_name: str

    confidence: float

    x1: float

    y1: float

    x2: float

    y2: float


# ============================================================
# Detector Class
# ============================================================

class YOLODetector:
    """
    YOLO11 Object Detector.
    """

    def __init__(self) -> None:

        self.logger = ProjectLogger.get_logger()

        self.config = ConfigManager()

        self.gpu = GPUManager()

        self.device = self.gpu.get_device()

        self.model = None

        self.model_path = Path(

            self.config.get(
                "model",
                "weights",
                "yolo11n.pt",
            )

        )

        self.confidence = self.config.get(

            "detection",

            "confidence_threshold",

            0.5,

        )

        self.iou = self.config.get(

            "detection",

            "iou_threshold",

            0.45,

        )

        self.image_size = self.config.get(

            "model",

            "image_size",

            640,

        )

        self.max_detections = self.config.get(

            "detection",

            "max_detections",

            100,

        )

        self.use_half = (

            self.device.type == "cuda"

            and

            self.config.get(

                "model",

                "half_precision",

                True,

            )

        )

        self.class_filter = self.config.get(

            "detection",

            "classes",

            [],

        )

        self.load_model()

    # =========================================================
    # Model Loading
    # =========================================================

    def load_model(self) -> None:
        """
        Load YOLO model.
        """

        self.logger.info(

            "Loading YOLO model..."

        )

        try:

            self.model = YOLO(

                str(self.model_path)

            )

            self.model.to(

                self.device

            )

            if self.use_half:

                self.model.model.half()

                self.logger.info(

                    "FP16 inference enabled."

                )

            self.logger.info(

                "Model loaded successfully."

            )

            self.logger.info(

                "Model: %s",

                self.model_path.name,

            )

        except Exception as error:

            self.logger.exception(

                "Failed to load model."

            )

            raise RuntimeError(

                "Unable to initialize YOLO."

            ) from error

    # =========================================================
    # Shared Inference Parameters
    # =========================================================

    def get_inference_kwargs(self) -> dict:
        """
        Return the exact inference parameters this detector was
        configured with (confidence, IoU, image size, class filter,
        half precision, device, max detections).

        This is consumed by ByteTracker so that Ultralytics' built-in
        `.track()` call uses the SAME configuration as plain `.predict()`
        detection -- otherwise config-driven detection settings would
        silently have no effect whenever tracking is enabled.
        """

        return {
            "conf": self.confidence,
            "iou": self.iou,
            "imgsz": self.image_size,
            "max_det": self.max_detections,
            "classes": self.class_filter if self.class_filter else None,
            # Ultralytics >= 8.4 deprecated the `half=` flag in favor of a
            # unified `quantize` scheme (quantize=16 == FP16, matching
            # the old half=True behavior; None == FP32).
            "quantize": 16 if self.use_half else None,
            "device": self.device,
            "verbose": False,
        }

    # =========================================================
    # Information
    # =========================================================

    def get_class_names(self) -> dict:

        """
        Return YOLO class dictionary.
        """

        return self.model.names

    def get_number_of_classes(self) -> int:

        """
        Return number of supported classes.
        """

        return len(

            self.model.names

        )
        # =========================================================
    # Inference
    # =========================================================

    @torch.inference_mode()
    def predict(
        self,
        frame: np.ndarray,
    ):
        """
        Perform object detection on a single frame.

        Parameters
        ----------
        frame : np.ndarray
            Input BGR image.

        Returns
        -------
        ultralytics.engine.results.Results
            YOLO prediction results.
        """

        if frame is None:

            raise ValueError(
                "Input frame is None."
            )

        if frame.size == 0:

            raise ValueError(
                "Input frame is empty."
            )

        try:

            results = self.model.predict(

                source=frame,

                conf=self.confidence,

                iou=self.iou,

                imgsz=self.image_size,

                max_det=self.max_detections,

                classes=self.class_filter
                if self.class_filter
                else None,

                device=self.device,

                quantize=16 if self.use_half else None,

                verbose=False,

                stream=False,

            )

            return results

        except Exception as error:

            self.logger.exception(

                "Inference failed."

            )

            raise RuntimeError(

                "YOLO inference failed."

            ) from error

    # =========================================================
    # Detection Parsing
    # =========================================================

    def parse_detections(
        self,
        results,
    ) -> List[Detection]:
        """
        Convert YOLO output into Detection objects.

        Parameters
        ----------
        results
            YOLO prediction output.

        Returns
        -------
        List[Detection]
        """

        detections: List[Detection] = []

        if not results:

            return detections

        result = results[0]

        boxes = result.boxes

        if boxes is None:

            return detections

        names = result.names

        for box in boxes:

            xyxy = box.xyxy[0].cpu().numpy()

            confidence = float(

                box.conf.item()

            )

            class_id = int(

                box.cls.item()

            )

            detection = Detection(

                class_id=class_id,

                class_name=names[class_id],

                confidence=confidence,

                x1=float(xyxy[0]),

                y1=float(xyxy[1]),

                x2=float(xyxy[2]),

                y2=float(xyxy[3]),

            )

            detections.append(

                detection

            )

        return detections

    # =========================================================
    # High-Level Detection
    # =========================================================

    def detect(
        self,
        frame: np.ndarray,
    ) -> List[Detection]:
        """
        Complete detection pipeline.

        Parameters
        ----------
        frame : np.ndarray

        Returns
        -------
        List[Detection]
        """

        results = self.predict(

            frame

        )

        detections = self.parse_detections(

            results

        )

        return detections
        # =========================================================
    # Detection Filtering
    # =========================================================

    def filter_by_confidence(
        self,
        detections: List[Detection],
        threshold: float,
    ) -> List[Detection]:
        """
        Filter detections using a confidence threshold.

        Parameters
        ----------
        detections : List[Detection]
        threshold : float

        Returns
        -------
        List[Detection]
        """

        return [

            detection

            for detection in detections

            if detection.confidence >= threshold

        ]

    def filter_by_class(
        self,
        detections: List[Detection],
        class_ids: List[int],
    ) -> List[Detection]:
        """
        Filter detections by class IDs.

        Parameters
        ----------
        detections : List[Detection]
        class_ids : List[int]

        Returns
        -------
        List[Detection]
        """

        if not class_ids:

            return detections

        return [

            detection

            for detection in detections

            if detection.class_id in class_ids

        ]

    # =========================================================
    # Detection Statistics
    # =========================================================

    def count_detections(
        self,
        detections: List[Detection],
    ) -> int:
        """
        Return total number of detections.
        """

        return len(

            detections

        )

    def class_statistics(
        self,
        detections: List[Detection],
    ) -> dict[str, int]:
        """
        Count detections per class.

        Returns
        -------
        dict
        """

        statistics: dict[str, int] = {}

        for detection in detections:

            statistics.setdefault(

                detection.class_name,

                0,

            )

            statistics[

                detection.class_name

            ] += 1

        return statistics

    # =========================================================
    # Export Utilities
    # =========================================================

    def detections_to_dict(
        self,
        detections: List[Detection],
    ) -> list[dict]:
        """
        Convert Detection objects into dictionaries.
        """

        output: list[dict] = []

        for detection in detections:

            output.append(

                {

                    "class_id": detection.class_id,

                    "class_name": detection.class_name,

                    "confidence": round(

                        detection.confidence,

                        4,

                    ),

                    "bbox": [

                        detection.x1,

                        detection.y1,

                        detection.x2,

                        detection.y2,

                    ],

                }

            )

        return output

    # =========================================================
    # Detection Summary
    # =========================================================

    def print_summary(
        self,
        detections: List[Detection],
    ) -> None:
        """
        Print detection summary.
        """

        statistics = self.class_statistics(

            detections

        )

        self.logger.info("")

        self.logger.info("=" * 60)

        self.logger.info(

            "Detection Summary"

        )

        self.logger.info("=" * 60)

        self.logger.info(

            "Total Objects : %d",

            self.count_detections(

                detections

            ),

        )

        if not statistics:

            self.logger.info(

                "No objects detected."

            )

        else:

            for class_name, count in statistics.items():

                self.logger.info(

                    "%-20s : %d",

                    class_name,

                    count,

                )

        self.logger.info("=" * 60)
        
# =========================================================
# Model Information
# =========================================================

    def get_model_information(self) -> dict:
        """
        Return detector configuration information.
        """

        return {

            "model_name": self.model_path.name,

            "device": str(self.device),

            "image_size": self.image_size,

            "confidence_threshold": self.confidence,

            "iou_threshold": self.iou,

            "maximum_detections": self.max_detections,

            "half_precision": self.use_half,

            "number_of_classes": self.get_number_of_classes(),

        }

    # =========================================================
    # Reload Model
    # =========================================================

    def reload_model(self) -> None:
        """
        Reload the YOLO model.
        """

        self.logger.info(
            "Reloading YOLO model..."
        )

        self.model = None

        if self.device.type == "cuda":

            torch.cuda.empty_cache()

        self.load_model()

    # =========================================================
    # Device Management
    # =========================================================

    def change_device(
        self,
        device: str,
    ) -> None:
        """
        Change inference device.

        Parameters
        ----------
        device : str
            "cpu" or "cuda"
        """

        device = device.lower()

        if device not in ("cpu", "cuda"):

            raise ValueError(
                "Device must be either 'cpu' or 'cuda'."
            )

        if device == "cuda" and not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is not available on this system."
            )

        self.device = torch.device(device)

        self.model.to(self.device)

        self.logger.info(
            "Inference device changed to %s.",
            self.device,
        )

    # =========================================================
    # Warmup
    # =========================================================

    @torch.inference_mode()
    def warmup(
        self,
        iterations: int = 5,
    ) -> None:
        """
        Warm up the model to reduce the latency of the
        first real inference.
        """

        self.logger.info(
            "Running detector warmup..."
        )

        dummy = np.zeros(
            (
                self.image_size,
                self.image_size,
                3,
            ),
            dtype=np.uint8,
        )

        for _ in range(iterations):

            self.predict(dummy)

        if self.device.type == "cuda":

            torch.cuda.synchronize()

        self.logger.info(
            "Warmup completed."
        )

    # =========================================================
    # Cleanup
    # =========================================================

    def cleanup(self) -> None:
        """
        Release detector resources.
        """

        self.logger.info(
            "Cleaning detector resources..."
        )

        self.model = None

        if self.device.type == "cuda":

            torch.cuda.empty_cache()

        self.logger.info(
            "Detector cleanup completed."
        )

    # =========================================================
    # String Representation
    # =========================================================

    def __repr__(self) -> str:

        return (
            f"{self.__class__.__name__}("
            f"model='{self.model_path.name}', "
            f"device='{self.device}')"
        )

    def __str__(self) -> str:

        information = self.get_model_information()

        return (
            "YOLODetector("
            f"Model={information['model_name']}, "
            f"Device={information['device']}, "
            f"ImageSize={information['image_size']}, "
            f"Confidence={information['confidence_threshold']}, "
            f"IOU={information['iou_threshold']})"
        )