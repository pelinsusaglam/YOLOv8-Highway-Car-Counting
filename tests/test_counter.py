"""Unit tests for VehicleCounter and Ultralytics result parsing."""

from types import SimpleNamespace

import torch

from highway_car_counting.config import DEFAULT_VEHICLE_CLASSES, CounterConfig
from highway_car_counting.counter import (
    Detection,
    VehicleCounter,
    parse_ultralytics_result,
)


def _det(
    track_id: int,
    cy: int,
    cx: int = 200,
    class_id: int = 2,
    class_name: str = "car",
    conf: float = 0.9,
) -> Detection:
    return Detection(
        x1=cx - 20,
        y1=cy - 15,
        x2=cx + 20,
        y2=cy + 15,
        track_id=track_id,
        confidence=conf,
        class_id=class_id,
        class_name=class_name,
    )


def test_counts_incoming_and_outgoing_crossings():
    counter = VehicleCounter(CounterConfig(line_y=300), frame_height=600)

    # Frame 0: initial positions above & below line
    counter.update([_det(1, cy=250), _det(2, cy=350, class_id=7, class_name="truck")], frame_index=0)
    assert counter.total_count == 0

    # Frame 1: both cross the line in opposite directions
    _, events = counter.update(
        [_det(1, cy=320), _det(2, cy=280, class_id=7, class_name="truck")],
        frame_index=1,
        timestamp_sec=0.04,
    )
    assert len(events) == 2
    assert counter.incoming_count == 1
    assert counter.outgoing_count == 1
    assert counter.total_count == 2
    assert counter.class_counts["car"]["incoming"] == 1
    assert counter.class_counts["truck"]["outgoing"] == 1


def test_fast_vehicle_jumping_across_line_is_not_missed():
    counter = VehicleCounter(CounterConfig(line_y=300), frame_height=600)

    counter.update([_det(10, cy=200)], frame_index=0)
    _, events = counter.update([_det(10, cy=420)], frame_index=1)
    assert len(events) == 1
    assert events[0].direction == "incoming"
    assert counter.incoming_count == 1


def test_prevents_double_counting_when_vehicle_jitters_on_line():
    counter = VehicleCounter(CounterConfig(line_y=300, allow_recount=False), frame_height=600)

    counter.update([_det(5, cy=290)], frame_index=0)
    counter.update([_det(5, cy=305)], frame_index=1)
    counter.update([_det(5, cy=298)], frame_index=2)
    counter.update([_det(5, cy=302)], frame_index=3)

    # One incoming and at most one outgoing if it crossed back, never twice for incoming
    assert counter.incoming_count == 1
    assert counter.counted_incoming == {5}


def test_filters_non_vehicle_classes_and_caps_trail_length():
    counter = VehicleCounter(CounterConfig(line_y=300, trail_length=3), frame_height=600)

    person = _det(99, cy=280, class_id=0, class_name="person")
    for idx in range(5):
        filtered, _ = counter.update([person, _det(1, cy=200 + idx * 10)], frame_index=idx)
        assert all(d.track_id != 99 for d in filtered)

    assert len(counter.track_history[1]) == 3


def test_parse_ultralytics_result_handles_empty_and_none_ids():
    assert parse_ultralytics_result(None, DEFAULT_VEHICLE_CLASSES) == []

    no_ids_result = SimpleNamespace(
        boxes=SimpleNamespace(
            id=None,
            xyxy=torch.tensor([[10.0, 20.0, 50.0, 60.0]]),
            cls=torch.tensor([2.0]),
            conf=torch.tensor([0.85]),
        ),
        names={2: "car"},
    )
    assert parse_ultralytics_result(no_ids_result, DEFAULT_VEHICLE_CLASSES) == []

    valid_result = SimpleNamespace(
        boxes=SimpleNamespace(
            id=torch.tensor([7, 8]),
            xyxy=torch.tensor([[10.0, 20.0, 50.0, 60.0], [100.0, 100.0, 140.0, 180.0]]),
            cls=torch.tensor([2.0, 0.0]),  # car + person (filtered)
            conf=torch.tensor([0.92, 0.88]),
        ),
        names={2: "car", 0: "person"},
    )
    parsed = parse_ultralytics_result(valid_result, DEFAULT_VEHICLE_CLASSES)
    assert len(parsed) == 1
    assert parsed[0].track_id == 7
    assert parsed[0].class_name == "car"
    assert abs(parsed[0].confidence - 0.92) < 1e-4
