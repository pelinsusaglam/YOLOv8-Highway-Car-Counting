"""Tests for configuration validation and line resolution."""

import pytest

from highway_car_counting.config import CounterConfig, PipelineConfig


def test_counter_config_resolves_line_ratio():
    cfg = CounterConfig(line_ratio=0.5)
    assert cfg.resolve_line_y(720) == 360
    assert cfg.resolve_line_y(1080) == 540


def test_counter_config_explicit_line_y_overrides_ratio():
    cfg = CounterConfig(line_ratio=0.5, line_y=450)
    assert cfg.resolve_line_y(720) == 450


def test_counter_config_invalid_values():
    with pytest.raises(ValueError, match="line_ratio"):
        CounterConfig(line_ratio=1.0)
    with pytest.raises(ValueError, match="line_ratio"):
        CounterConfig(line_ratio=0.0)
    with pytest.raises(ValueError, match="line_y"):
        CounterConfig(line_y=-5)
    with pytest.raises(ValueError, match="trail_length"):
        CounterConfig(trail_length=0)
    with pytest.raises(ValueError, match="vehicle_classes"):
        CounterConfig(vehicle_classes={})

    cfg = CounterConfig(line_y=800)
    with pytest.raises(ValueError, match="frame_height"):
        cfg.resolve_line_y(720)


def test_pipeline_config_invalid_values():
    with pytest.raises(ValueError, match="source"):
        PipelineConfig(source="   ")
    with pytest.raises(ValueError, match="target_width"):
        PipelineConfig(source="video.mp4", target_width=0)
    with pytest.raises(ValueError, match="conf_threshold"):
        PipelineConfig(source="video.mp4", conf_threshold=1.5)
    with pytest.raises(ValueError, match="iou_threshold"):
        PipelineConfig(source="video.mp4", iou_threshold=0.0)
    with pytest.raises(ValueError, match="max_frames"):
        PipelineConfig(source="video.mp4", max_frames=0)
