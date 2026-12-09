"""
=============================================================
AI Object Detection and Multi-Object Tracking System

Module:
    Logger Utility

Author:
    Aakash Thakur

Description
-----------
Provides centralized logging for the application.

Features
--------
• Console logging
• File logging
• Automatic log directory creation
• Configurable log level
• Singleton logger
=============================================================
"""

from __future__ import annotations

import logging
from pathlib import Path
from datetime import datetime

from core.config import ConfigManager


class ProjectLogger:
    """
    Singleton logger used throughout the project.
    """

    _logger: logging.Logger | None = None

    @classmethod
    def get_logger(cls) -> logging.Logger:
        """
        Return configured logger instance.
        """

        if cls._logger is not None:
            return cls._logger

        config = ConfigManager()

        log_directory = Path(
            config.get(
                "logging",
                "log_directory",
            )
        )

        log_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        log_level = config.get(
            "logging",
            "level",
            "INFO",
        ).upper()

        logger = logging.getLogger(
            "AI_Object_Detection"
        )

        logger.setLevel(
            getattr(logging, log_level)
        )

        logger.propagate = False

        if logger.handlers:
            cls._logger = logger
            return logger

        # ============================================
        # Formatter
        # ============================================

        formatter = logging.Formatter(

            fmt=(
                "%(asctime)s | "
                "%(levelname)-8s | "
                "%(message)s"
            ),

            datefmt="%Y-%m-%d %H:%M:%S",

        )

        # ============================================
        # Console Handler
        # ============================================

        console_handler = logging.StreamHandler()

        console_handler.setFormatter(
            formatter
        )

        logger.addHandler(
            console_handler
        )

        # ============================================
        # File Handler
        # ============================================

        log_file = log_directory / (
            datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )
            + ".log"
        )

        file_handler = logging.FileHandler(
            log_file,
            encoding="utf-8",
        )

        file_handler.setFormatter(
            formatter
        )

        logger.addHandler(
            file_handler
        )

        logger.info(
            "=" * 60
        )

        logger.info(
            "Logger Initialized"
        )

        logger.info(
            "=" * 60
        )

        cls._logger = logger

        return logger
    
        # =========================================================
    # Logger Shutdown
    # =========================================================

    @classmethod
    def shutdown(cls) -> None:
        """
        Close all logger handlers gracefully.
        """

        if cls._logger is None:
            return

        handlers = cls._logger.handlers[:]

        for handler in handlers:

            try:
                handler.close()

            except Exception:
                pass

            cls._logger.removeHandler(handler)

        logging.shutdown()

        cls._logger = None

    # =========================================================
    # Utility Methods
    # =========================================================

    @classmethod
    def log_exception(
        cls,
        exception: Exception,
    ) -> None:
        """
        Log an exception with traceback.
        """

        logger = cls.get_logger()

        logger.exception(
            "Unhandled Exception: %s",
            exception,
        )

    @classmethod
    def log_system_info(cls) -> None:
        """
        Log basic system information.
        """

        import platform
        import sys

        logger = cls.get_logger()

        logger.info("")

        logger.info("=" * 60)

        logger.info("System Information")

        logger.info("=" * 60)

        logger.info(
            "Operating System : %s",
            platform.system(),
        )

        logger.info(
            "OS Version       : %s",
            platform.release(),
        )

        logger.info(
            "Python Version   : %s",
            sys.version.split()[0],
        )

        logger.info(
            "Machine          : %s",
            platform.machine(),
        )

        logger.info(
            "Processor        : %s",
            platform.processor(),
        )

        logger.info("=" * 60)

    @classmethod
    def log_separator(
        cls,
        length: int = 60,
    ) -> None:
        """
        Log a separator line.
        """

        logger = cls.get_logger()

        logger.info("=" * length)

    @classmethod
    def log_title(
        cls,
        title: str,
    ) -> None:
        """
        Log a formatted title.
        """

        logger = cls.get_logger()

        logger.info("")

        logger.info("=" * 60)

        logger.info(title)

        logger.info("=" * 60)

    @classmethod
    def log_configuration(cls) -> None:
        """
        Log project configuration summary.
        """

        logger = cls.get_logger()

        config = ConfigManager()

        logger.info("")

        logger.info("=" * 60)

        logger.info("Configuration Summary")

        logger.info("=" * 60)

        logger.info(
            "Project Name     : %s",
            config.get(
                "project",
                "name",
            ),
        )

        logger.info(
            "Version          : %s",
            config.get(
                "project",
                "version",
            ),
        )

        logger.info(
            "Model            : %s",
            config.get(
                "model",
                "weights",
            ),
        )

        logger.info(
            "Device           : %s",
            config.get(
                "model",
                "device",
            ),
        )

        logger.info(
            "Image Size       : %s",
            config.get(
                "model",
                "image_size",
            ),
        )

        logger.info("=" * 60)

