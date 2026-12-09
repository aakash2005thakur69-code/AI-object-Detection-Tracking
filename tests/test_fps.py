"""Unit tests for utils.fps.FPSCounter."""

import time

from utils.fps import FPSCounter


def test_fps_counter_initial_state():
    counter = FPSCounter()
    assert counter.get_current_fps() == 0.0
    assert counter.get_total_frames() == 0


def test_fps_counter_start_stop_updates_stats():
    counter = FPSCounter()
    counter.start()
    time.sleep(0.01)
    counter.stop()

    assert counter.get_total_frames() == 1
    assert counter.get_current_fps() > 0
    assert counter.get_frame_time_ms() > 0


def test_fps_counter_inference_timing():
    counter = FPSCounter()
    counter.start_inference()
    time.sleep(0.005)
    counter.end_inference()

    assert counter.get_average_inference_time() > 0


def test_fps_counter_reset():
    counter = FPSCounter()
    counter.start()
    counter.stop()
    counter.reset()

    assert counter.get_total_frames() == 0
    assert counter.get_current_fps() == 0.0


def test_fps_counter_performance_summary_keys():
    counter = FPSCounter()
    counter.start()
    counter.stop()
    summary = counter.get_performance_summary()

    expected_keys = {
        "current_fps", "average_fps", "minimum_fps", "maximum_fps",
        "frame_time_ms", "average_inference_ms", "elapsed_time_sec",
        "total_frames",
    }
    assert expected_keys.issubset(summary.keys())
