"""OpenCV frame annotation and semi-transparent HUD renderer."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from highway_car_counting.config import VisualizerConfig
from highway_car_counting.counter import Detection, VehicleCounter


class FrameVisualizer:
    """Renders bounding boxes, vehicle trails, reference line, and summary HUD."""

    FONT = cv2.FONT_HERSHEY_SIMPLEX

    def __init__(self, config: Optional[VisualizerConfig] = None) -> None:
        self.config = config or VisualizerConfig()

    def draw(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        counter: VehicleCounter,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Return an annotated copy of ``frame`` with tracks, line, and HUD."""
        canvas = frame.copy()
        height, width = canvas.shape[:2]

        self._draw_reference_line(canvas, width, counter.line_y)

        for det in detections:
            direction = counter.track_directions.get(det.track_id)
            if direction == "incoming":
                color = self.config.incoming_color
            elif direction == "outgoing":
                color = self.config.outgoing_color
            else:
                color = self.config.default_box_color

            if self.config.show_trails:
                trail = counter.track_history.get(det.track_id)
                if trail and len(trail) >= 2:
                    points = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
                    poly_pts: List[Any] = [points]
                    cv2.polylines(
                        canvas,
                        poly_pts,
                        isClosed=False,
                        color=self.config.trail_color,
                        thickness=self.config.box_thickness,
                        lineType=cv2.LINE_AA,
                    )

            self._draw_detection(canvas, det, color, width, height)

        if self.config.show_hud:
            self._draw_hud(canvas, counter, width, fps=fps)

        return canvas

    def _draw_reference_line(
        self, canvas: np.ndarray, frame_width: int, line_y: int
    ) -> None:
        cv2.line(
            canvas,
            (0, line_y),
            (frame_width, line_y),
            self.config.line_color,
            self.config.box_thickness,
            lineType=cv2.LINE_AA,
        )
        label = "Reference Line"
        scale = 0.55
        (text_w, text_h), baseline = cv2.getTextSize(label, self.FONT, scale, 1)
        pad_x, pad_y = 8, 4
        x1 = max(0, (frame_width - text_w) // 2 - pad_x)
        y1 = max(0, line_y - text_h - pad_y * 2 - 2)
        x2 = min(frame_width - 1, x1 + text_w + pad_x * 2)
        y2 = y1 + text_h + pad_y * 2

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (20, 24, 28), -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), self.config.line_color, 1)
        cv2.putText(
            canvas,
            label,
            (x1 + pad_x, y2 - pad_y - baseline // 2),
            self.FONT,
            scale,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    def _draw_detection(
        self,
        canvas: np.ndarray,
        det: Detection,
        color: Tuple[int, int, int],
        frame_width: int,
        frame_height: int,
    ) -> None:
        x1 = max(0, min(det.x1, frame_width - 1))
        y1 = max(0, min(det.y1, frame_height - 1))
        x2 = max(0, min(det.x2, frame_width - 1))
        y2 = max(0, min(det.y2, frame_height - 1))

        cv2.rectangle(
            canvas, (x1, y1), (x2, y2), color, self.config.box_thickness, cv2.LINE_AA
        )
        cx, cy = det.center
        if 0 <= cx < frame_width and 0 <= cy < frame_height:
            cv2.circle(canvas, (cx, cy), 4, color, -1, cv2.LINE_AA)

        if self.config.show_confidence:
            label = f"#{det.track_id} {det.class_name.upper()} {det.confidence:.2f}"
        else:
            label = f"#{det.track_id} {det.class_name.upper()}"

        scale = self.config.font_scale
        (text_w, text_h), baseline = cv2.getTextSize(label, self.FONT, scale, 1)
        pad_x, pad_y = 6, 4
        pill_w = text_w + pad_x * 2
        pill_h = text_h + pad_y * 2

        pill_x1 = max(0, min(x1, frame_width - pill_w - 1))
        pill_y1 = y1 - pill_h - 2
        if pill_y1 < 0:
            pill_y1 = min(frame_height - pill_h - 1, y1 + 2)
        pill_x2 = min(frame_width - 1, pill_x1 + pill_w)
        pill_y2 = min(frame_height - 1, pill_y1 + pill_h)

        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
        cv2.putText(
            canvas,
            label,
            (pill_x1 + pad_x, pill_y2 - pad_y - baseline // 2),
            self.FONT,
            scale,
            (15, 18, 22),
            1,
            cv2.LINE_AA,
        )

    def _draw_hud(
        self,
        canvas: np.ndarray,
        counter: VehicleCounter,
        frame_width: int,
        fps: Optional[float] = None,
    ) -> None:
        lines = [
            (f"INCOMING: {counter.incoming_count}", self.config.incoming_color),
            (f"OUTGOING: {counter.outgoing_count}", self.config.outgoing_color),
            (f"TOTAL:    {counter.total_count}", (240, 240, 240)),
        ]

        active_classes = [
            f"{name.upper()}: {counts['incoming'] + counts['outgoing']}"
            for name, counts in counter.class_counts.items()
            if counts["incoming"] + counts["outgoing"] > 0
        ]
        if active_classes:
            lines.append((" | ".join(active_classes), (190, 200, 210)))

        scale = 0.6
        row_h = 26
        margin = 14
        pad_x, pad_y = 14, 12

        max_text_w = max(
            cv2.getTextSize(text, self.FONT, scale, 2)[0][0] for text, _ in lines
        )
        panel_w = min(frame_width - margin * 2, max(230, max_text_w + pad_x * 2))
        panel_h = pad_y * 2 + row_h * len(lines)

        overlay = canvas.copy()
        cv2.rectangle(
            overlay,
            (margin, margin),
            (margin + panel_w, margin + panel_h),
            (18, 22, 28),
            -1,
        )
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(
            canvas,
            (margin, margin),
            (margin + panel_w, margin + panel_h),
            (70, 82, 96),
            1,
        )

        for idx, (text, color) in enumerate(lines):
            text_scale = 0.48 if idx == 3 else scale
            thickness = 1 if idx == 3 else 2
            y = margin + pad_y + 18 + idx * row_h
            cv2.putText(
                canvas,
                text,
                (margin + pad_x, y),
                self.FONT,
                text_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

        if self.config.show_fps and fps is not None and fps > 0:
            fps_text = f"FPS: {fps:.1f}"
            (tw, th), _ = cv2.getTextSize(fps_text, self.FONT, 0.55, 2)
            fx2 = frame_width - margin
            fx1 = max(margin + panel_w + 8, fx2 - tw - 20)
            if fx1 < fx2 - 40:
                fy1, fy2 = margin, margin + th + 16
                overlay = canvas.copy()
                cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), (18, 22, 28), -1)
                cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
                cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (70, 82, 96), 1)
                cv2.putText(
                    canvas,
                    fps_text,
                    (fx1 + 10, fy2 - 8),
                    self.FONT,
                    0.55,
                    (120, 235, 160),
                    2,
                    cv2.LINE_AA,
                )
