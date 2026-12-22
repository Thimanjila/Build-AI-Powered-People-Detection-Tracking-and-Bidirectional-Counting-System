"""OpenCV frame annotation helpers for people counting visualizations."""

from __future__ import annotations

import cv2
import numpy as np

from app.domain.entities.geometry import CrossingLine, EntryDirection, Point
from app.domain.entities.models import TrackedPerson

# BGR color palette
COLOR_LINE = (0, 220, 255)      # Amber-yellow counting boundary
COLOR_ZONE = (0, 220, 255)      # Translucent dead-zone ribbon
COLOR_IN = (60, 210, 90)        # Green for IN
COLOR_OUT = (65, 95, 240)       # Red-orange for OUT
COLOR_BOX = (255, 190, 40)      # Cyan-blue default person box
COLOR_TRAIL = (255, 215, 90)    # Motion trail
COLOR_WHITE = (255, 255, 255)
COLOR_DARK = (22, 24, 28)


class OpenCVFrameRenderer:
    """Draws counting line, direction arrow, dead zone, tracked people, and HUD."""

    def draw_counting_boundary(
        self,
        frame: np.ndarray,
        line: CrossingLine,
        entry_direction: EntryDirection,
        margin_px: float,
    ) -> None:
        h, w = frame.shape[:2]
        normal = line.unit_normal_to_side_b()
        p1, p2 = line.p1, line.p2

        # Translucent dead-zone band (±margin_px around the line)
        band = np.array(
            [
                [p1.x - normal.x * margin_px, p1.y - normal.y * margin_px],
                [p2.x - normal.x * margin_px, p2.y - normal.y * margin_px],
                [p2.x + normal.x * margin_px, p2.y + normal.y * margin_px],
                [p1.x + normal.x * margin_px, p1.y + normal.y * margin_px],
            ],
            dtype=np.int32,
        )
        overlay = frame.copy()
        cv2.fillPoly(overlay, [band], COLOR_ZONE)
        cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, dst=frame)

        for sign in (-1.0, 1.0):
            e1 = (int(round(p1.x + sign * normal.x * margin_px)), int(round(p1.y + sign * normal.y * margin_px)))
            e2 = (int(round(p2.x + sign * normal.x * margin_px)), int(round(p2.y + sign * normal.y * margin_px)))
            cv2.line(frame, e1, e2, COLOR_ZONE, 1, cv2.LINE_AA)

        # Main counting line & endpoint dots
        pt1 = (int(round(p1.x)), int(round(p1.y)))
        pt2 = (int(round(p2.x)), int(round(p2.y)))
        cv2.line(frame, pt1, pt2, COLOR_LINE, 3, cv2.LINE_AA)
        cv2.circle(frame, pt1, 5, COLOR_WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, pt2, 5, COLOR_WHITE, -1, cv2.LINE_AA)

        # Perpendicular arrow pointing into the configured IN direction
        in_sign = 1.0 if entry_direction == "A_TO_B" else -1.0
        arrow_len = max(32.0, min(64.0, 0.07 * min(w, h)))
        mid = line.midpoint
        start = (
            int(round(mid.x - in_sign * normal.x * arrow_len * 0.25)),
            int(round(mid.y - in_sign * normal.y * arrow_len * 0.25)),
        )
        end = (
            int(round(mid.x + in_sign * normal.x * arrow_len)),
            int(round(mid.y + in_sign * normal.y * arrow_len)),
        )
        cv2.arrowedLine(frame, start, end, COLOR_IN, 3, cv2.LINE_AA, tipLength=0.35)

        label_x = max(8, min(w - 38, int(round(end[0] + in_sign * normal.x * 16 - 10))))
        label_y = max(20, min(h - 10, int(round(end[1] + in_sign * normal.y * 16 + 5))))
        cv2.putText(frame, "IN", (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_DARK, 4, cv2.LINE_AA)
        cv2.putText(frame, "IN", (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_IN, 2, cv2.LINE_AA)

    def draw_tracked_person(
        self,
        frame: np.ndarray,
        person: TrackedPerson,
        anchor: Point,
        trail: list[Point],
        highlight_color: tuple[int, int, int] | None = None,
    ) -> None:
        x1 = int(round(person.bbox.x1))
        y1 = int(round(person.bbox.y1))
        x2 = int(round(person.bbox.x2))
        y2 = int(round(person.bbox.y2))
        color = highlight_color or COLOR_BOX

        if len(trail) >= 2:
            pts = np.array([(int(round(pt.x)), int(round(pt.y))) for pt in trail], dtype=np.int32)
            cv2.polylines(frame, [pts], False, highlight_color or COLOR_TRAIL, 2, cv2.LINE_AA)

        thickness = 3 if highlight_color is not None else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        cv2.circle(frame, (int(round(anchor.x)), int(round(anchor.y))), 4, color, -1, cv2.LINE_AA)

        label = f"ID {person.track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        badge_y1 = max(0, y1 - th - 10)
        badge_y2 = badge_y1 + th + 8
        cv2.rectangle(frame, (x1, badge_y1), (x1 + tw + 10, badge_y2), color, -1)
        cv2.putText(frame, label, (x1 + 5, badge_y2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_DARK, 2, cv2.LINE_AA)

    def draw_hud(
        self,
        frame: np.ndarray,
        total_in: int,
        total_out: int,
        timestamp_sec: float,
    ) -> None:
        h, w = frame.shape[:2]
        scale = max(0.55, min(0.9, min(w, h) / 900.0))
        pad = int(12 * scale + 6)
        box_w = int(285 * scale + 40)
        box_h = int(58 * scale + 18)
        x0, y0 = 14, 14

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), COLOR_DARK, -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, dst=frame)
        cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (80, 88, 98), 1)

        baseline_y = y0 + int(box_h * 0.50)
        cv2.putText(frame, f"IN: {total_in}", (x0 + pad, baseline_y), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.05, COLOR_IN, 2, cv2.LINE_AA)
        cv2.putText(frame, f"OUT: {total_out}", (x0 + int(box_w * 0.48), baseline_y), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.05, COLOR_OUT, 2, cv2.LINE_AA)
        cv2.putText(frame, f"t = {timestamp_sec:0.1f}s", (x0 + pad, y0 + box_h - int(8 * scale + 3)), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.7, (210, 215, 222), 1, cv2.LINE_AA)
