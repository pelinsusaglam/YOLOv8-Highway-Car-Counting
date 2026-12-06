"""Vehicle tracking state and directional line-crossing counter."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from highway_car_counting.config import CounterConfig

Direction = str  # "incoming" or "outgoing"


@dataclass(frozen=True)
class Detection:
    """A single tracked vehicle detection in a frame."""

    x1: int
    y1: int
    x2: int
    y2: int
    track_id: int
    confidence: float
    class_id: int
    class_name: str

    @property
    def center(self) -> Tuple[int, int]:
        """Bounding-box centroid (cx, cy)."""
        return (int((self.x1 + self.x2) / 2), int((self.y1 + self.y2) / 2))


@dataclass(frozen=True)
class CrossingEvent:
    """Recorded event when a tracked vehicle crosses the reference line."""

    frame_index: int
    timestamp_sec: float
    track_id: int
    class_id: int
    class_name: str
    direction: Direction
    confidence: float
    center: Tuple[int, int]


def parse_ultralytics_result(
    result: Any,
    vehicle_classes: Mapping[int, str],
) -> List[Detection]:
    """Safely convert an Ultralytics tracking result into a list of Detection objects.

    Handles empty frames and frames where ``boxes.id`` is ``None`` without raising.
    """
    if result is None or getattr(result, "boxes", None) is None:
        return []

    boxes = result.boxes
    if boxes.id is None or boxes.xyxy is None or boxes.cls is None or boxes.conf is None:
        return []

    xyxy_list = boxes.xyxy.int().cpu().tolist()
    track_ids = boxes.id.int().cpu().tolist()
    class_ids = boxes.cls.int().cpu().tolist()
    confidences = boxes.conf.float().cpu().tolist()
    names = getattr(result, "names", {}) or {}

    detections: List[Detection] = []
    for coords, track_id, class_id, conf in zip(
        xyxy_list, track_ids, class_ids, confidences
    ):
        if class_id not in vehicle_classes:
            continue
        x1, y1, x2, y2 = coords
        class_name = str(vehicle_classes.get(class_id) or names.get(class_id, class_id))
        detections.append(
            Detection(
                x1=int(x1),
                y1=int(y1),
                x2=int(x2),
                y2=int(y2),
                track_id=int(track_id),
                confidence=float(conf),
                class_id=int(class_id),
                class_name=class_name,
            )
        )
    return detections


class VehicleCounter:
    """Counts tracked vehicles crossing a horizontal reference line in two directions.

    Uses previous-to-current centroid transitions (``prev_cy < line_y <= cy`` for
    incoming and ``prev_cy > line_y >= cy`` for outgoing) so fast-moving vehicles
    cannot skip the line and stationary vehicles are never double-counted.
    """

    def __init__(self, config: CounterConfig, frame_height: int) -> None:
        self.config = config
        self.frame_height = frame_height
        self.line_y = config.resolve_line_y(frame_height)

        self.prev_centers: Dict[int, Tuple[int, int]] = {}
        self.track_history: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=self.config.trail_length)
        )
        self.track_observations: Dict[int, int] = defaultdict(int)
        self.track_directions: Dict[int, Direction] = {}

        self.counted_incoming: Set[int] = set()
        self.counted_outgoing: Set[int] = set()
        self.class_counts: Dict[str, Dict[str, int]] = {
            name: {"incoming": 0, "outgoing": 0}
            for name in dict.fromkeys(self.config.vehicle_classes.values())
        }
        self.events: List[CrossingEvent] = []

    @property
    def incoming_count(self) -> int:
        return sum(counts["incoming"] for counts in self.class_counts.values())

    @property
    def outgoing_count(self) -> int:
        return sum(counts["outgoing"] for counts in self.class_counts.values())

    @property
    def total_count(self) -> int:
        return self.incoming_count + self.outgoing_count

    def update(
        self,
        detections: Sequence[Detection],
        frame_index: int,
        timestamp_sec: float = 0.0,
    ) -> Tuple[List[Detection], List[CrossingEvent]]:
        """Process a frame's detections, update trails, and detect line crossings."""
        filtered: List[Detection] = []
        new_events: List[CrossingEvent] = []

        for det in detections:
            if det.class_id not in self.config.vehicle_classes:
                continue

            filtered.append(det)
            cx, cy = det.center
            tid = det.track_id

            self.track_history[tid].append((cx, cy))
            self.track_observations[tid] += 1

            prev_center = self.prev_centers.get(tid)
            if (
                prev_center is not None
                and self.track_observations[tid] >= self.config.min_track_frames
            ):
                _, prev_cy = prev_center
                direction: Optional[Direction] = None

                if prev_cy < self.line_y <= cy:
                    direction = "incoming"
                elif prev_cy > self.line_y >= cy:
                    direction = "outgoing"

                if direction is not None:
                    if self._should_count(tid, direction):
                        self._record_crossing(
                            det=det,
                            direction=direction,
                            frame_index=frame_index,
                            timestamp_sec=timestamp_sec,
                            new_events=new_events,
                        )
                    self.track_directions[tid] = direction

            self.prev_centers[tid] = (cx, cy)

        return filtered, new_events

    def _should_count(self, track_id: int, direction: Direction) -> bool:
        if self.config.allow_recount:
            return True
        if direction == "incoming":
            return track_id not in self.counted_incoming
        return track_id not in self.counted_outgoing

    def _record_crossing(
        self,
        det: Detection,
        direction: Direction,
        frame_index: int,
        timestamp_sec: float,
        new_events: List[CrossingEvent],
    ) -> None:
        if direction == "incoming":
            self.counted_incoming.add(det.track_id)
        else:
            self.counted_outgoing.add(det.track_id)

        if det.class_name not in self.class_counts:
            self.class_counts[det.class_name] = {"incoming": 0, "outgoing": 0}
        self.class_counts[det.class_name][direction] += 1

        event = CrossingEvent(
            frame_index=frame_index,
            timestamp_sec=round(timestamp_sec, 3),
            track_id=det.track_id,
            class_id=det.class_id,
            class_name=det.class_name,
            direction=direction,
            confidence=round(det.confidence, 4),
            center=det.center,
        )
        self.events.append(event)
        new_events.append(event)

    def summary(self) -> Dict[str, Any]:
        """Return a structured summary of vehicle counts and per-class breakdown."""
        return {
            "incoming_total": self.incoming_count,
            "outgoing_total": self.outgoing_count,
            "total_vehicles": self.total_count,
            "line_y": self.line_y,
            "frame_height": self.frame_height,
            "by_class": {
                name: {
                    "incoming": counts["incoming"],
                    "outgoing": counts["outgoing"],
                    "total": counts["incoming"] + counts["outgoing"],
                }
                for name, counts in self.class_counts.items()
            },
            "total_events": len(self.events),
        }
