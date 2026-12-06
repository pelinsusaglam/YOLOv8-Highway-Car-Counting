"""Lightweight NumPy IoU multi-object tracker (zero external tracker deps)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from highway_car_counting.counter import Detection


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two ``(N, 4)`` and ``(M, 4)`` xyxy arrays."""
    ax1, ay1, ax2, ay2 = np.split(boxes_a, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(boxes_b, 4, axis=1)

    inter_x1 = np.maximum(ax1, bx1.T)
    inter_y1 = np.maximum(ay1, by1.T)
    inter_x2 = np.minimum(ax2, bx2.T)
    inter_y2 = np.minimum(ay2, by2.T)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b.T - inter_area

    return np.where(union > 0.0, inter_area / union, 0.0)


@dataclass
class _TrackState:
    track_id: int
    box: np.ndarray
    class_id: int
    confidence: float
    missed_frames: int = 0


class IOUTracker:
    """Pure-NumPy IoU tracker used when ``--tracker iou`` or as fallback."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 15) -> None:
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in (0.0, 1.0], got {iou_threshold}")
        if max_age < 1:
            raise ValueError(f"max_age must be >= 1, got {max_age}")
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._next_id = 1
        self._tracks: Dict[int, _TrackState] = {}

    def update(
        self,
        boxes_xyxy: Sequence[Sequence[float]],
        confidences: Sequence[float],
        class_ids: Sequence[int],
        vehicle_classes: Mapping[int, str],
        names: Mapping[int, str],
    ) -> List[Detection]:
        """Match detections to existing tracks via IoU and return tracked Detections."""
        filtered_indices = [
            idx for idx, cid in enumerate(class_ids) if int(cid) in vehicle_classes
        ]

        if not filtered_indices:
            self._age_unmatched(set())
            return []

        det_boxes = np.asarray(
            [boxes_xyxy[i] for i in filtered_indices], dtype=np.float32
        )
        det_confs = [float(confidences[i]) for i in filtered_indices]
        det_cids = [int(class_ids[i]) for i in filtered_indices]

        active_tracks = list(self._tracks.values())
        matched_det_indices: Dict[int, int] = {}  # det_idx -> track_id
        matched_track_ids = set()

        if active_tracks:
            track_boxes = np.stack([t.box for t in active_tracks], axis=0)
            iou_matrix = _compute_iou_matrix(track_boxes, det_boxes)

            # Greedy matching sorted by highest IoU
            candidates: List[Tuple[float, int, int]] = []
            for t_idx in range(len(active_tracks)):
                for d_idx in range(len(det_boxes)):
                    score = float(iou_matrix[t_idx, d_idx])
                    if score >= self.iou_threshold:
                        candidates.append((score, t_idx, d_idx))
            candidates.sort(key=lambda item: item[0], reverse=True)

            used_tracks = set()
            for _, t_idx, d_idx in candidates:
                if t_idx in used_tracks or d_idx in matched_det_indices:
                    continue
                track = active_tracks[t_idx]
                used_tracks.add(t_idx)
                matched_det_indices[d_idx] = track.track_id
                matched_track_ids.add(track.track_id)

                track.box = det_boxes[d_idx]
                track.class_id = det_cids[d_idx]
                track.confidence = det_confs[d_idx]
                track.missed_frames = 0

        self._age_unmatched(matched_track_ids)

        results: List[Detection] = []
        for d_idx in range(len(det_boxes)):
            if d_idx in matched_det_indices:
                tid = matched_det_indices[d_idx]
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _TrackState(
                    track_id=tid,
                    box=det_boxes[d_idx],
                    class_id=det_cids[d_idx],
                    confidence=det_confs[d_idx],
                )

            x1, y1, x2, y2 = [int(round(v)) for v in det_boxes[d_idx].tolist()]
            cid = det_cids[d_idx]
            cname = str(vehicle_classes.get(cid) or names.get(cid) or cid)
            results.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    track_id=tid,
                    confidence=det_confs[d_idx],
                    class_id=cid,
                    class_name=cname,
                )
            )

        return results

    def _age_unmatched(self, matched_track_ids: set) -> None:
        expired = []
        for tid, track in self._tracks.items():
            if tid not in matched_track_ids:
                track.missed_frames += 1
                if track.missed_frames > self.max_age:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]
