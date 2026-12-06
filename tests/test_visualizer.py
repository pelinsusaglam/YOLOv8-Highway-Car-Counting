"""Smoke tests for FrameVisualizer across multiple resolutions."""

import numpy as np
import pytest

from highway_car_counting.config import CounterConfig
from highway_car_counting.counter import Detection, VehicleCounter
from highway_car_counting.visualizer import FrameVisualizer


@pytest.mark.parametrize("width,height", [(640, 360), (1280, 720), (1920, 1080)])
def test_visualizer_renders_without_error_at_various_resolutions(width: int, height: int):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    counter = VehicleCounter(CounterConfig(line_ratio=0.6), frame_height=height)

    det_near_edge = Detection(
        x1=width - 60,
        y1=2,
        x2=width - 5,
        y2=50,
        track_id=12,
        confidence=0.88,
        class_id=2,
        class_name="car",
    )
    counter.update([det_near_edge], frame_index=0)
    det_crossed = Detection(
        x1=100,
        y1=int(height * 0.65),
        x2=180,
        y2=int(height * 0.75),
        track_id=12,
        confidence=0.91,
        class_id=2,
        class_name="car",
    )
    filtered, _ = counter.update([det_crossed], frame_index=1)

    visualizer = FrameVisualizer()
    output = visualizer.draw(frame, filtered, counter, fps=30.0)

    assert output.shape == frame.shape
    assert output.dtype == np.uint8
    assert not np.array_equal(output, frame)
