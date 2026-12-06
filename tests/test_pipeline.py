"""Integration tests for HighwayCountingPipeline and YOLOv8 model loading."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from highway_car_counting.config import CounterConfig, PipelineConfig
from highway_car_counting.pipeline import (
    HighwayCountingPipeline,
    compute_output_dimensions,
)


class _FakeDetector:
    """Deterministic fake Ultralytics YOLO tracker for end-to-end pipeline testing."""

    def __init__(self) -> None:
        self.frame_idx = 0

    def track(self, frame, **kwargs):
        cy_car = 100 + self.frame_idx * 45  # Moves downward across line_y=180
        cy_truck = 260 - self.frame_idx * 45  # Moves upward across line_y=180
        self.frame_idx += 1

        # Simulate an empty frame on frame 4 to verify null-ID safety
        if self.frame_idx == 5:
            return [SimpleNamespace(boxes=SimpleNamespace(id=None), names={})]

        boxes = SimpleNamespace(
            xyxy=torch.tensor(
                [
                    [100.0, cy_car - 20, 180.0, cy_car + 20],
                    [400.0, cy_truck - 25, 500.0, cy_truck + 25],
                ]
            ),
            id=torch.tensor([1, 2]),
            cls=torch.tensor([2.0, 7.0]),
            conf=torch.tensor([0.91, 0.84]),
        )
        return [SimpleNamespace(boxes=boxes, names={2: "car", 7: "truck"})]


def _write_synthetic_video(path: Path, width: int = 640, height: int = 360, frames: int = 6) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 20.0, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((height, width, 3), 40 + i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_compute_output_dimensions_preserves_aspect_ratio():
    assert compute_output_dimensions(1920, 1080, 1280) == (1280, 720)
    assert compute_output_dimensions(640, 480, 1280) == (1280, 960)
    assert compute_output_dimensions(800, 600, None) == (800, 600)


def test_pipeline_end_to_end_with_fake_detector_and_exports(tmp_path: Path):
    input_video = tmp_path / "synthetic.mp4"
    output_video = tmp_path / "out.mp4"
    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "events.csv"
    _write_synthetic_video(input_video, width=640, height=360, frames=6)

    cfg = PipelineConfig(
        source=str(input_video),
        output_path=str(output_video),
        export_json_path=str(json_path),
        export_csv_path=str(csv_path),
        target_width=640,
        counter=CounterConfig(line_ratio=0.5),
    )

    summary = HighwayCountingPipeline(cfg, detector=_FakeDetector()).run()

    assert summary["frames_processed"] == 6
    assert summary["incoming_total"] == 1
    assert summary["outgoing_total"] == 1
    assert summary["total_vehicles"] == 2
    assert summary["resolution"] == {"width": 640, "height": 360}
    assert output_video.exists() and output_video.stat().st_size > 0

    exported = json.loads(json_path.read_text(encoding="utf-8"))
    assert exported["summary"]["total_vehicles"] == 2
    assert len(exported["events"]) == 2

    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {r["direction"] for r in rows} == {"incoming", "outgoing"}


def test_real_yolov8_model_loads_and_runs_forward_pass():
    model_path = Path("models/yolov8n.pt")
    assert model_path.exists()

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    assert model.names[2] == "car"
    assert model.names[3] == "motorcycle"
    assert model.names[5] == "bus"
    assert model.names[7] == "truck"

    dummy_input = torch.zeros(1, 3, 384, 640)
    with torch.no_grad():
        output = model.model(dummy_input)
    assert isinstance(output, tuple)
    assert output[0].shape[0] == 1
    assert output[0].shape[1] == 84
