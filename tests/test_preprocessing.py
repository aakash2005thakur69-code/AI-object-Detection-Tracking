"""Unit tests for preprocessing.preprocess.FramePreprocessor."""

import numpy as np
import pytest

from preprocessing.preprocess import FramePreprocessor


@pytest.fixture
def preprocessor():
    return FramePreprocessor()


@pytest.fixture
def sample_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_validate_frame_rejects_none(preprocessor):
    assert preprocessor.validate_frame(None) is False


def test_validate_frame_rejects_empty(preprocessor):
    assert preprocessor.validate_frame(np.array([])) is False


def test_validate_frame_accepts_valid(preprocessor, sample_frame):
    assert preprocessor.validate_frame(sample_frame) is True


def test_process_raises_on_invalid_frame(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.process(None)


def test_process_does_not_resize_by_default(preprocessor, sample_frame):
    result = preprocessor.process(sample_frame)
    assert result.shape == sample_frame.shape


def test_letterbox_preserves_target_dimensions(preprocessor, sample_frame):
    result = preprocessor.letterbox(sample_frame)
    assert result.shape[0] == preprocessor.target_height
    assert result.shape[1] == preprocessor.target_width


def test_letterbox_toggle(preprocessor, sample_frame):
    preprocessor.enable_letterbox_resize(True)
    result = preprocessor.process(sample_frame)
    assert result.shape[:2] == (preprocessor.target_height, preprocessor.target_width)


def test_get_metadata(preprocessor, sample_frame):
    metadata = preprocessor.get_metadata(sample_frame)
    assert metadata["width"] == 640
    assert metadata["height"] == 480
    assert metadata["channels"] == 3


def test_bgr_rgb_roundtrip(preprocessor, sample_frame):
    rgb = preprocessor.bgr_to_rgb(sample_frame)
    bgr = preprocessor.rgb_to_bgr(rgb)
    assert bgr.shape == sample_frame.shape
