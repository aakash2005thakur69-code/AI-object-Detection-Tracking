"""Unit tests for core.config.ConfigManager."""

from core.config import ConfigManager, ConfigurationError


def test_config_loads_default_path():
    config = ConfigManager()
    assert config.get_project_name() == "AI Object Detection and Tracking"


def test_config_is_singleton():
    first = ConfigManager()
    second = ConfigManager()
    assert first is second


def test_config_default_path_is_project_root_relative():
    config = ConfigManager()
    assert config._config_path.is_absolute()
    assert config._config_path.name == "config.yaml"


def test_get_section_returns_dict():
    config = ConfigManager()
    model_section = config.get_section("model")
    assert isinstance(model_section, dict)
    assert "weights" in model_section


def test_get_missing_key_returns_default():
    config = ConfigManager()
    assert config.get("model", "does_not_exist", "fallback") == "fallback"


def test_get_section_missing_raises():
    config = ConfigManager()
    try:
        config.get_section("not_a_real_section")
        assert False, "Expected ConfigurationError"
    except ConfigurationError:
        pass


def test_contains_operator():
    config = ConfigManager()
    assert "model" in config
    assert "not_a_real_section" not in config


def test_getitem_operator():
    config = ConfigManager()
    assert config["model"]["weights"] == "yolo11n.pt"
