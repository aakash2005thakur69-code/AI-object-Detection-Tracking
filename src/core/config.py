"""
=============================================================
AI Object Detection and Multi-Object Tracking System

Module:
    Configuration Manager

Author:
    Aakash Thakur

Description:
------------
This module provides centralized configuration management
for the entire application.

Responsibilities
----------------
• Load YAML configuration
• Validate required sections
• Provide type-safe configuration access
• Prevent multiple configuration loads (Singleton)
• Easy access from every module

Example
-------
from core.config import ConfigManager

config = ConfigManager()

confidence = config.get(
    section="detection",
    key="confidence_threshold"
)

=============================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import threading

import yaml


class ConfigurationError(Exception):
    """
    Raised when the configuration file
    contains invalid or missing values.
    """

    pass


class ConfigManager:
    """
    Singleton Configuration Manager.

    Only one configuration object
    exists during the application's lifetime.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):

        with cls._lock:

            if cls._instance is None:

                cls._instance = super().__new__(cls)

                cls._instance._initialized = False

        return cls._instance

    def __init__(
        self,
        config_path: str | Path | None = None,
    ) -> None:

        if self._initialized:

            if config_path is not None:

                self._warn_ignored_path(config_path)

            return

        self._config_path = Path(
            config_path
        ) if config_path is not None else self._default_config_path()

        self._config: dict[str, Any] = {}

        self.load()

        self._initialized = True

    @staticmethod
    def _default_config_path() -> Path:
        """
        Resolve the default config path relative to the project root
        (src/core/config.py -> project root is two levels up), rather
        than the process's current working directory. This makes the
        application runnable from any directory.
        """

        project_root = Path(__file__).resolve().parents[2]

        return project_root / "configs" / "config.yaml"

    @staticmethod
    def _warn_ignored_path(ignored_path: str | Path) -> None:
        """
        ConfigManager is a singleton: once loaded, a later call with a
        different config_path is a no-op. Warn instead of failing silently.
        """

        import logging

        logging.getLogger("AI_Object_Detection").warning(
            "ConfigManager already initialized; ignoring new config_path=%s",
            ignored_path,
        )

    # =========================================================
    # Configuration Loading
    # =========================================================

    def load(self) -> None:
        """
        Load YAML configuration.
        """

        if not self._config_path.exists():

            raise FileNotFoundError(
                f"Configuration file not found:\n"
                f"{self._config_path}"
            )

        try:

            with open(
                self._config_path,
                "r",
                encoding="utf-8"
            ) as file:

                self._config = yaml.safe_load(file)

        except yaml.YAMLError as error:

            raise ConfigurationError(
                "Invalid YAML configuration."
            ) from error

        self.validate()

    # =========================================================
    # Validation
    # =========================================================

    def validate(self) -> None:
        """
        Validate configuration.
        """

        required_sections = [

            "project",

            "model",

            "detection",

            "tracking",

            "camera",

            "video",

            "visualization",

            "performance",

            "logging",

            "output",

            "debug"

        ]

        for section in required_sections:

            if section not in self._config:

                raise ConfigurationError(

                    f"Missing configuration "

                    f"section: {section}"

                )

    # =========================================================
    # Configuration Access
    # =========================================================

    def get(
        self,
        section: str,
        key: str,
        default: Any = None,
    ) -> Any:
        """
        Retrieve configuration value.

        Parameters
        ----------
        section : str

        key : str

        default : Any

        Returns
        -------
        Any
        """

        if section not in self._config:

            return default

        return self._config[section].get(
            key,
            default,
        )

    def get_section(
        self,
        section: str,
    ) -> dict[str, Any]:
        """
        Returns complete section.
        """

        if section not in self._config:

            raise ConfigurationError(

                f"Section '{section}' "

                "does not exist."

            )

        return self._config[section]

    @property
    def data(self) -> dict[str, Any]:
        """
        Returns entire configuration.
        """

        return self._config
    # =========================================================
    # Reload Configuration
    # =========================================================

    def reload(self) -> None:
        """
        Reload configuration from disk.
        """

        self.load()

    @classmethod
    def reset_singleton(cls) -> None:
        """
        Destroy the current singleton instance.

        Intended for unit tests only, so that each test can construct
        a fresh ConfigManager pointed at its own fixture file.
        """

        with cls._lock:
            cls._instance = None

    # =========================================================
    # Save Configuration
    # =========================================================

    def save(self) -> None:
        """
        Save current configuration to disk.
        """

        try:

            with open(
                self._config_path,
                "w",
                encoding="utf-8",
            ) as file:

                yaml.safe_dump(
                    self._config,
                    file,
                    default_flow_style=False,
                    sort_keys=False,
                )

        except Exception as error:

            raise ConfigurationError(
                f"Failed to save configuration:\n{error}"
            ) from error

    # =========================================================
    # Dictionary Helpers
    # =========================================================

    def __getitem__(
        self,
        section: str,
    ) -> dict[str, Any]:
        """
        Allows:

        config["model"]
        """

        return self.get_section(section)

    def __contains__(
        self,
        section: str,
    ) -> bool:
        """
        Allows:

        if "model" in config
        """

        return section in self._config

    def keys(self):
        """
        Return all configuration sections.
        """

        return self._config.keys()

    def values(self):
        """
        Return configuration values.
        """

        return self._config.values()

    def items(self):
        """
        Return configuration items.
        """

        return self._config.items()

    # =========================================================
    # Information
    # =========================================================

    def get_project_name(self) -> str:
        """
        Returns project name.
        """

        return self.get(
            "project",
            "name",
            "Unknown Project",
        )

    def get_project_version(self) -> str:
        """
        Returns project version.
        """

        return self.get(
            "project",
            "version",
            "1.0.0",
        )

    def get_author(self) -> str:
        """
        Returns author name.
        """

        return self.get(
            "project",
            "author",
            "Unknown",
        )

    # =========================================================
    # String Representation
    # =========================================================

    def __repr__(self) -> str:

        return (
            f"{self.__class__.__name__}"
            f"(project='{self.get_project_name()}', "
            f"version='{self.get_project_version()}')"
        )

    def __str__(self) -> str:

        lines = [
            "=" * 55,
            "Configuration Manager",
            "=" * 55,
            f"Project : {self.get_project_name()}",
            f"Version : {self.get_project_version()}",
            f"Author  : {self.get_author()}",
            "",
            "Available Sections:",
        ]

        for section in self._config.keys():

            lines.append(f"  • {section}")

        lines.append("=" * 55)

        return "\n".join(lines)