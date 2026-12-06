"""Unit tests for the built-in pure-NumPy IOUTracker."""

from highway_car_counting.config import DEFAULT_VEHICLE_CLASSES
from highway_car_counting.tracker import IOUTracker


def test_iou_tracker_maintains_ids_across_frames():
    tracker = IOUTracker(iou_threshold=0.3, max_age=3)

    d1 = tracker.update(
        boxes_xyxy=[[100, 100, 180, 160], [300, 200, 380, 260]],
        confidences=[0.9, 0.85],
        class_ids=[2, 7],
        vehicle_classes=DEFAULT_VEHICLE_CLASSES,
        names={2: "car", 7: "truck"},
    )
    assert [d.track_id for d in d1] == [1, 2]
    assert [d.class_name for d in d1] == ["car", "truck"]

    # Slight movement in next frame -> same track IDs preserved
    d2 = tracker.update(
        boxes_xyxy=[[105, 110, 185, 170], [295, 190, 375, 250]],
        confidences=[0.92, 0.86],
        class_ids=[2, 7],
        vehicle_classes=DEFAULT_VEHICLE_CLASSES,
        names={2: "car", 7: "truck"},
    )
    assert [d.track_id for d in d2] == [1, 2]


def test_iou_tracker_filters_non_vehicles_and_assigns_new_id_after_expiry():
    tracker = IOUTracker(iou_threshold=0.3, max_age=1)

    d1 = tracker.update(
        boxes_xyxy=[[100, 100, 160, 160], [200, 200, 240, 280]],
        confidences=[0.9, 0.8],
        class_ids=[2, 0],  # car + person
        vehicle_classes=DEFAULT_VEHICLE_CLASSES,
        names={2: "car", 0: "person"},
    )
    assert len(d1) == 1
    assert d1[0].track_id == 1

    # 2 empty frames expire track 1 (max_age=1)
    assert tracker.update([], [], [], DEFAULT_VEHICLE_CLASSES, {}) == []
    assert tracker.update([], [], [], DEFAULT_VEHICLE_CLASSES, {}) == []

    # Reappearing box gets new ID 2
    d4 = tracker.update(
        boxes_xyxy=[[100, 100, 160, 160]],
        confidences=[0.9],
        class_ids=[2],
        vehicle_classes=DEFAULT_VEHICLE_CLASSES,
        names={2: "car"},
    )
    assert d4[0].track_id == 2
