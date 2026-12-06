"""Video ingestion, YOLOv8 tracking, counting orchestration, and export."""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from highway_car_counting.config import PipelineConfig
from highway_car_counting.counter import Detection, VehicleCounter, parse_ultralytics_result
from highway_car_counting.tracker import IOUTracker
from highway_car_counting.visualizer import FrameVisualizer

logger = logging.getLogger(__name__)


def compute_output_dimensions(
    source_width: int, source_height: int, target_width: Optional[int]
) -> Tuple[int, int]:
    """Compute output (width, height) preserving aspect ratio."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError(
            f"Invalid source frame dimensions: {source_width}x{source_height}"
        )
    if target_width is None or target_width == source_width:
        return source_width, source_height

    scale = target_width / float(source_width)
    target_height = max(2, int(round(source_height * scale)))
    return target_width, target_height


def resize_frame(
    frame: np.ndarray, target_size: Tuple[int, int]
) -> np.ndarray:
    """Resize a frame to ``(width, height)`` only when dimensions differ."""
    target_w, target_h = target_size
    current_h, current_w = frame.shape[:2]
    if current_w == target_w and current_h == target_h:
        return frame
    interpolation = cv2.INTER_AREA if target_w < current_w else cv2.INTER_LINEAR
    return cv2.resize(frame, (target_w, target_h), interpolation=interpolation)


def _create_video_writer(
    output_path: Path, fps: float, frame_size: Tuple[int, int]
) -> cv2.VideoWriter:
    """Open a VideoWriter with codec matched to the output extension."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower()
    codec_candidates = ["XVID", "MJPG"] if ext == ".avi" else ["mp4v", "avc1", "XVID"]

    for codec in codec_candidates:
        fourcc_fn = getattr(cv2, "VideoWriter_fourcc")
        fourcc = fourcc_fn(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
        if writer.isOpened():
            return writer
        writer.release()

    raise RuntimeError(
        f"Failed to initialize VideoWriter for '{output_path}' with codecs {codec_candidates}"
    )


class HighwayCountingPipeline:
    """Runs end-to-end vehicle detection, tracking, counting, and export on a video."""

    def __init__(
        self,
        config: PipelineConfig,
        detector: Optional[Any] = None,
        visualizer: Optional[FrameVisualizer] = None,
    ) -> None:
        self.config = config
        self._detector = detector
        self.visualizer = visualizer or FrameVisualizer(config.visualizer)
        self._fallback_iou_tracker: Optional[IOUTracker] = None

    def _get_detector(self) -> Any:
        if self._detector is not None:
            return self._detector

        from ultralytics import YOLO

        model_path = Path(self.config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model weights not found at '{model_path}'. "
                "Provide a valid --model path or place yolov8n.pt under models/."
            )
        logger.info("Loading YOLO model from %s", model_path)
        self._detector = YOLO(str(model_path))
        return self._detector

    def run(self) -> Dict[str, Any]:
        """Execute the full counting pipeline and return a summary dictionary."""
        source = self.config.source
        if isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://")):
            if not Path(source).exists():
                raise FileNotFoundError(f"Input video source not found: '{source}'")

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: '{source}'")

        writer: Optional[cv2.VideoWriter] = None
        frames_processed = 0
        start_time = time.perf_counter()

        try:
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0:
                fps = 25.0

            if src_w <= 0 or src_h <= 0:
                ok, first_frame = cap.read()
                if not ok or first_frame is None:
                    raise RuntimeError(f"Video source '{source}' contains no readable frames.")
                first_arr = np.asarray(first_frame)
                src_h, src_w = int(first_arr.shape[0]), int(first_arr.shape[1])
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            out_w, out_h = compute_output_dimensions(
                src_w, src_h, self.config.target_width
            )
            counter = VehicleCounter(self.config.counter, frame_height=out_h)

            if self.config.output_path:
                writer = _create_video_writer(
                    Path(self.config.output_path), fps, (out_w, out_h)
                )

            detector = self._get_detector()
            use_iou_tracker = self.config.tracker.lower() == "iou"
            iou_tracker: Optional[IOUTracker] = IOUTracker() if use_iou_tracker else None

            track_kwargs: Dict[str, Any] = {
                "persist": True,
                "verbose": False,
                "conf": self.config.conf_threshold,
                "iou": self.config.iou_threshold,
                "agnostic_nms": self.config.agnostic_nms,
                "tracker": self.config.tracker,
                "classes": sorted(self.config.counter.vehicle_classes.keys()),
            }
            predict_kwargs: Dict[str, Any] = {
                "verbose": False,
                "conf": self.config.conf_threshold,
                "iou": self.config.iou_threshold,
                "agnostic_nms": self.config.agnostic_nms,
                "classes": sorted(self.config.counter.vehicle_classes.keys()),
            }
            if self.config.device:
                track_kwargs["device"] = self.config.device
                predict_kwargs["device"] = self.config.device

            while True:
                if (
                    self.config.max_frames is not None
                    and frames_processed >= self.config.max_frames
                ):
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                frame_resized = resize_frame(frame, (out_w, out_h))
                detections = self._detect_and_track(
                    detector=detector,
                    frame=frame_resized,
                    track_kwargs=track_kwargs,
                    predict_kwargs=predict_kwargs,
                    iou_tracker=iou_tracker,
                )
                if iou_tracker is None and getattr(self, "_fallback_iou_tracker", None) is not None:
                    iou_tracker = self._fallback_iou_tracker
                    self._fallback_iou_tracker = None
                timestamp_sec = frames_processed / fps
                tracked_detections, _ = counter.update(
                    detections,
                    frame_index=frames_processed,
                    timestamp_sec=timestamp_sec,
                )

                elapsed = max(time.perf_counter() - start_time, 1e-6)
                live_fps = (frames_processed + 1) / elapsed
                annotated = self.visualizer.draw(
                    frame_resized, tracked_detections, counter, fps=live_fps
                )

                if writer is not None:
                    writer.write(annotated)

                if self.config.show:
                    cv2.imshow("Highway Car Counting", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # 'q' or ESC
                        logger.info("Playback interrupted by user.")
                        break

                frames_processed += 1

        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if self.config.show:
                cv2.destroyAllWindows()

        total_elapsed = max(time.perf_counter() - start_time, 1e-6)
        summary = counter.summary()
        summary.update(
            {
                "source": str(source),
                "output_path": self.config.output_path,
                "frames_processed": frames_processed,
                "processing_time_sec": round(total_elapsed, 3),
                "avg_fps": round(frames_processed / total_elapsed, 2),
                "resolution": {"width": out_w, "height": out_h},
            }
        )

        if self.config.export_json_path:
            self._export_json(Path(self.config.export_json_path), summary, counter)
        if self.config.export_csv_path:
            self._export_csv(Path(self.config.export_csv_path), counter)

        return summary

    def _detect_and_track(
        self,
        detector: Any,
        frame: np.ndarray,
        track_kwargs: Dict[str, Any],
        predict_kwargs: Dict[str, Any],
        iou_tracker: Optional[IOUTracker],
    ) -> List[Detection]:
        if iou_tracker is not None:
            return self._predict_with_iou_tracker(detector, frame, predict_kwargs, iou_tracker)

        try:
            results = detector.track(frame, **track_kwargs)
            result = results[0] if results else None
            return parse_ultralytics_result(result, self.config.counter.vehicle_classes)
        except ModuleNotFoundError as exc:
            if "lap" not in str(exc):
                raise
            logger.warning(
                "Optional tracker dependency 'lap' is not installed; falling back to built-in IoU tracker."
            )
            fallback = IOUTracker()
            self._fallback_iou_tracker = fallback
            return self._predict_with_iou_tracker(detector, frame, predict_kwargs, fallback)

    def _predict_with_iou_tracker(
        self,
        detector: Any,
        frame: np.ndarray,
        predict_kwargs: Dict[str, Any],
        iou_tracker: IOUTracker,
    ) -> List[Detection]:
        results = detector.predict(frame, **predict_kwargs)
        result = results[0] if results else None
        if result is None or getattr(result, "boxes", None) is None:
            return iou_tracker.update([], [], [], self.config.counter.vehicle_classes, {})
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().tolist() if boxes.xyxy is not None else []
        confs = boxes.conf.float().cpu().tolist() if boxes.conf is not None else []
        cids = boxes.cls.int().cpu().tolist() if boxes.cls is not None else []
        names = getattr(result, "names", {}) or {}
        return iou_tracker.update(
            xyxy, confs, cids, self.config.counter.vehicle_classes, names
        )

    @staticmethod
    def _export_json(
        path: Path, summary: Dict[str, Any], counter: VehicleCounter
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": summary,
            "events": [asdict(event) for event in counter.events],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def _export_csv(path: Path, counter: VehicleCounter) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "frame_index",
            "timestamp_sec",
            "track_id",
            "class_id",
            "class_name",
            "direction",
            "confidence",
            "center_x",
            "center_y",
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for event in counter.events:
                writer.writerow(
                    {
                        "frame_index": event.frame_index,
                        "timestamp_sec": event.timestamp_sec,
                        "track_id": event.track_id,
                        "class_id": event.class_id,
                        "class_name": event.class_name,
                        "direction": event.direction,
                        "confidence": event.confidence,
                        "center_x": event.center[0],
                        "center_y": event.center[1],
                    }
                )
