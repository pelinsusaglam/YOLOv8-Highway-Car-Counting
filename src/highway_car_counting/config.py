"""Configuration dataclasses and validation for Highway Car Counting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union

# COCO class IDs for road vehicles
DEFAULT_VEHICLE_CLASSES: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class CounterConfig:
    """Configuration for directional line-crossing vehicle counting."""

    line_ratio: float = 0.625
    line_y: Optional[int] = None
    trail_length: int = 20
    min_track_frames: int = 1
    allow_recount: bool = False
    vehicle_classes: Dict[int, str] = field(
        default_factory=lambda: dict(DEFAULT_VEHICLE_CLASSES)
    )

    def __post_init__(self) -> None:
        if not 0.0 < self.line_ratio < 1.0:
            raise ValueError(
                f"line_ratio must be strictly between 0.0 and 1.0, got {self.line_ratio}"
            )
        if self.line_y is not None and self.line_y < 0:
            raise ValueError(f"line_y must be non-negative, got {self.line_y}")
        if self.trail_length < 1:
            raise ValueError(f"trail_length must be >= 1, got {self.trail_length}")
        if self.min_track_frames < 1:
            raise ValueError(
                f"min_track_frames must be >= 1, got {self.min_track_frames}"
            )
        if not self.vehicle_classes:
            raise ValueError("vehicle_classes cannot be empty")

    def resolve_line_y(self, frame_height: int) -> int:
        """Compute the horizontal reference line Y-coordinate for a given frame height."""
        if frame_height <= 0:
            raise ValueError(f"frame_height must be positive, got {frame_height}")
        if self.line_y is not None:
            if self.line_y >= frame_height:
                raise ValueError(
                    f"line_y ({self.line_y}) must be less than frame_height ({frame_height})"
                )
            return self.line_y
        return int(round(frame_height * self.line_ratio))


@dataclass
class VisualizerConfig:
    """Styling options for frame annotations and HUD overlay."""

    show_trails: bool = True
    show_hud: bool = True
    show_fps: bool = True
    show_confidence: bool = True
    line_color: Tuple[int, int, int] = (0, 220, 120)
    incoming_color: Tuple[int, int, int] = (255, 190, 0)  # Cyan-blue in BGR
    outgoing_color: Tuple[int, int, int] = (0, 165, 255)  # Amber-orange in BGR
    default_box_color: Tuple[int, int, int] = (80, 220, 100)
    trail_color: Tuple[int, int, int] = (60, 90, 255)
    box_thickness: int = 2
    font_scale: float = 0.55


@dataclass
class PipelineConfig:
    """End-to-end configuration for the video processing pipeline."""

    source: Union[str, int]
    model_path: str = "models/yolov8n.pt"
    output_path: Optional[str] = "outputs/counted.mp4"
    export_json_path: Optional[str] = None
    export_csv_path: Optional[str] = None
    target_width: Optional[int] = 1280
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    agnostic_nms: bool = True
    tracker: str = "bytetrack.yaml"
    device: Optional[str] = None
    show: bool = False
    max_frames: Optional[int] = None
    counter: CounterConfig = field(default_factory=CounterConfig)
    visualizer: VisualizerConfig = field(default_factory=VisualizerConfig)

    def __post_init__(self) -> None:
        if isinstance(self.source, str) and not self.source.strip():
            raise ValueError("source cannot be an empty string")
        if self.target_width is not None and self.target_width <= 0:
            raise ValueError(
                f"target_width must be positive, got {self.target_width}"
            )
        if not 0.0 < self.conf_threshold <= 1.0:
            raise ValueError(
                f"conf_threshold must be in (0.0, 1.0], got {self.conf_threshold}"
            )
        if not 0.0 < self.iou_threshold <= 1.0:
            raise ValueError(
                f"iou_threshold must be in (0.0, 1.0], got {self.iou_threshold}"
            )
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError(
                f"max_frames must be positive, got {self.max_frames}"
            )
