"""Domain entities and 2D geometry helpers for bidirectional line crossing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Side = Literal["A", "B"]
EntryDirection = Literal["A_TO_B", "B_TO_A"]
AnchorMode = Literal["bottom_center", "center"]


@dataclass(frozen=True)
class Point:
    """Immutable 2D point in pixel coordinates."""

    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class BoundingBox:
    """Person bounding box (x1, y1, x2, y2) in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Invalid bounding box coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )

    def anchor_point(self, mode: AnchorMode = "bottom_center") -> Point:
        """Return the counting anchor point for this box.

        - "bottom_center": feet position on the floor (default for angled/doorway cameras).
        - "center": box center (useful for strict top-down overhead cameras).
        """
        center_x = (self.x1 + self.x2) / 2.0
        if mode == "center":
            return Point(x=center_x, y=(self.y1 + self.y2) / 2.0)
        return Point(x=center_x, y=self.y2)


def auto_dead_zone_px(
    frame_width: int,
    frame_height: int,
    ratio: float = 0.025,
    min_px: int = 10,
    max_px: int = 35,
) -> int:
    """Scale hysteresis dead-zone half-width proportionally to video resolution.

    Example: at 720p (1280x720), 0.025 * 720 = 18 px on each side (36 px band).
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    raw = round(ratio * min(frame_width, frame_height))
    return max(min_px, min(max_px, raw))


def _orientation(a: Point, b: Point, c: Point) -> float:
    """2D cross product orientation test for ordered triplet (a, b, c)."""
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _point_on_segment(a: Point, b: Point, c: Point, eps: float = 1e-9) -> bool:
    """Return True if collinear point b lies on closed segment a-c."""
    return (
        min(a.x, c.x) - eps <= b.x <= max(a.x, c.x) + eps
        and min(a.y, c.y) - eps <= b.y <= max(a.y, c.y) + eps
    )


def segments_intersect(
    p1: Point,
    p2: Point,
    q1: Point,
    q2: Point,
    eps: float = 1e-9,
) -> bool:
    """Return True if closed line segment p1-p2 intersects closed segment q1-q2."""
    o1 = _orientation(p1, p2, q1)
    o2 = _orientation(p1, p2, q2)
    o3 = _orientation(q1, q2, p1)
    o4 = _orientation(q1, q2, p2)

    proper_cross = (
        ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps))
        and ((o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps))
    )
    if proper_cross:
        return True

    if abs(o1) <= eps and _point_on_segment(p1, q1, p2, eps):
        return True
    if abs(o2) <= eps and _point_on_segment(p1, q2, p2, eps):
        return True
    if abs(o3) <= eps and _point_on_segment(q1, p1, q2, eps):
        return True
    if abs(o4) <= eps and _point_on_segment(q1, p2, q2, eps):
        return True
    return False


@dataclass(frozen=True)
class CrossingLine:
    """Directed finite counting boundary defined by endpoints P1 -> P2.

    Works identically for horizontal, vertical, and diagonal lines using
    signed perpendicular distance:
    - distance < 0  => Side A
    - distance > 0  => Side B
    """

    p1: Point
    p2: Point
    segment_pad_ratio: float = 0.05

    def __post_init__(self) -> None:
        if self.length < 1.0:
            raise ValueError("Counting line endpoints must be at least 1 pixel apart.")
        if self.segment_pad_ratio < 0.0:
            raise ValueError("segment_pad_ratio must be non-negative.")

    @property
    def dx(self) -> float:
        return self.p2.x - self.p1.x

    @property
    def dy(self) -> float:
        return self.p2.y - self.p1.y

    @property
    def length(self) -> float:
        return math.hypot(self.dx, self.dy)

    @property
    def midpoint(self) -> Point:
        return Point(x=(self.p1.x + self.p2.x) / 2.0, y=(self.p1.y + self.p2.y) / 2.0)

    def unit_normal_to_side_b(self) -> Point:
        """Return unit vector perpendicular to P1->P2 pointing into Side B (d > 0)."""
        length = self.length
        return Point(x=-self.dy / length, y=self.dx / length)

    def signed_distance(self, point: Point) -> float:
        """Compute signed perpendicular distance from point to infinite line P1->P2."""
        return (self.dx * (point.y - self.p1.y) - self.dy * (point.x - self.p1.x)) / self.length

    def padded_endpoints(self) -> tuple[Point, Point]:
        """Extend the finite segment slightly to tolerate boundary-edge jitter."""
        length = self.length
        ux, uy = self.dx / length, self.dy / length
        pad = self.segment_pad_ratio * length
        start = Point(x=self.p1.x - ux * pad, y=self.p1.y - uy * pad)
        end = Point(x=self.p2.x + ux * pad, y=self.p2.y + uy * pad)
        return start, end

    def intersects_segment(self, start: Point, end: Point) -> bool:
        """Return True if movement start->end crosses the finite (padded) counting line."""
        seg_start, seg_end = self.padded_endpoints()
        return segments_intersect(start, end, seg_start, seg_end)
