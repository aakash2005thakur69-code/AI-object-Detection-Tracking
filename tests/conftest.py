"""Shared pytest fixtures for the test suite."""

import sys
from pathlib import Path

import pytest

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_PATH))

from core.config import ConfigManager  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_config_singleton():
    """Ensure each test starts with a fresh ConfigManager singleton."""
    ConfigManager.reset_singleton()
    yield
    ConfigManager.reset_singleton()
