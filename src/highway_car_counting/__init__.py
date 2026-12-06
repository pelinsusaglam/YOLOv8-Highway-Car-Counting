"""Highway Car Counting — YOLOv8 vehicle detection, tracking, and directional counting."""

from highway_car_counting.config import (
    DEFAULT_VEHICLE_CLASSES,
    CounterConfig,
    PipelineConfig,
    VisualizerConfig,
)
from highway_car_counting.counter import (
    CrossingEvent,
    Detection,
    VehicleCounter,
    parse_ultralytics_result,
)
from highway_car_counting.pipeline import HighwayCountingPipeline
from highway_car_counting.visualizer import FrameVisualizer

__all__ = [
    "DEFAULT_VEHICLE_CLASSES",
    "CounterConfig",
    "CrossingEvent",
    "Detection",
    "FrameVisualizer",
    "HighwayCountingPipeline",
    "PipelineConfig",
    "VehicleCounter",
    "VisualizerConfig",
    "parse_ultralytics_result",
]

__version__ = "1.0.0"
