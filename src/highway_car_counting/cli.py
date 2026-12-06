"""Command-line interface for Highway Car Counting."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional, Union

from highway_car_counting.config import (
    DEFAULT_VEHICLE_CLASSES,
    CounterConfig,
    PipelineConfig,
    VisualizerConfig,
)
from highway_car_counting.pipeline import HighwayCountingPipeline


def _parse_source(raw: str) -> Union[str, int]:
    return int(raw) if raw.isdigit() else raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="highway-count",
        description="Detect, track, and count highway vehicles across a reference line using YOLOv8.",
    )
    parser.add_argument(
        "-s",
        "--source",
        required=True,
        help="Input video path, RTSP/HTTP URL, or webcam index (e.g. 0).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="models/yolov8n.pt",
        help="Path to YOLOv8 weights (default: models/yolov8n.pt).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="outputs/counted.mp4",
        help="Output annotated video path. Pass 'none' to disable video export.",
    )
    parser.add_argument(
        "--export-json",
        default=None,
        help="Optional path to save summary and crossing events as JSON.",
    )
    parser.add_argument(
        "--export-csv",
        default=None,
        help="Optional path to save crossing events as CSV.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Target processing width preserving aspect ratio; 0 keeps native resolution (default: 1280).",
    )
    parser.add_argument(
        "--line-ratio",
        type=float,
        default=0.625,
        help="Relative vertical position (0.0-1.0) of the reference line (default: 0.625).",
    )
    parser.add_argument(
        "--line-y",
        type=int,
        default=None,
        help="Explicit pixel Y coordinate for the reference line (overrides --line-ratio).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum detection confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45).",
    )
    parser.add_argument(
        "--tracker",
        default="bytetrack.yaml",
        help="Tracker backend ('bytetrack.yaml', 'botsort.yaml', or built-in 'iou'; default: bytetrack.yaml).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device (e.g. 'cpu', 'mps', '0').",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=20,
        help="Number of historical centroid points drawn per track (default: 20).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on number of frames to process.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live annotated frames in a window (press 'q' or ESC to quit).",
    )
    parser.add_argument(
        "--no-trails",
        action="store_true",
        help="Disable motion trajectory trails.",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Disable top-left summary HUD overlay.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    output_path = None if str(args.output).lower() == "none" else args.output
    target_width = None if args.width == 0 else args.width

    config = PipelineConfig(
        source=_parse_source(args.source),
        model_path=args.model,
        output_path=output_path,
        export_json_path=args.export_json,
        export_csv_path=args.export_csv,
        target_width=target_width,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        tracker=args.tracker,
        device=args.device,
        show=args.show,
        max_frames=args.max_frames,
        counter=CounterConfig(
            line_ratio=args.line_ratio,
            line_y=args.line_y,
            trail_length=args.trail_length,
            vehicle_classes=dict(DEFAULT_VEHICLE_CLASSES),
        ),
        visualizer=VisualizerConfig(
            show_trails=not args.no_trails,
            show_hud=not args.no_hud,
        ),
    )

    pipeline = HighwayCountingPipeline(config)
    summary = pipeline.run()

    print("\n=== Highway Vehicle Counting Summary ===")
    print(f"Frames processed : {summary['frames_processed']}")
    print(f"Average FPS      : {summary['avg_fps']}")
    print(f"Incoming vehicles: {summary['incoming_total']}")
    print(f"Outgoing vehicles: {summary['outgoing_total']}")
    print(f"Total counted    : {summary['total_vehicles']}")
    for cls_name, counts in summary["by_class"].items():
        if counts["total"] > 0:
            print(
                f"  - {cls_name:<10}: {counts['total']} "
                f"(in: {counts['incoming']}, out: {counts['outgoing']})"
            )
    if summary.get("output_path"):
        print(f"Saved video      : {summary['output_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
