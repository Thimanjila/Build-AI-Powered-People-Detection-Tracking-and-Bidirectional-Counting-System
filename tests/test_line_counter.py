"""Automated unit tests for the pure-Python domain layer and LineCrossingCounter.

Covers all 14 required scenarios plus geometry/validation helpers.
"""

from __future__ import annotations

import pytest

from app.domain.entities.geometry import (
    BoundingBox,
    CrossingLine,
    Point,
    auto_dead_zone_px,
    segments_intersect,
)
from app.domain.services.line_counter import LineCrossingCounter


def _horizontal_line() -> CrossingLine:
    """Horizontal line y=200 from x=100 to x=500.

    Side A is ABOVE (y < 200), Side B is BELOW (y > 200).
    """
    return CrossingLine(p1=Point(100, 200), p2=Point(500, 200), segment_pad_ratio=0.05)


def _feed(
    counter: LineCrossingCounter,
    track_id: int,
    frames_and_points: list[tuple[int, tuple[float, float]]],
    fps: float = 30.0,
):
    events = []
    for frame_idx, (x, y) in frames_and_points:
        event = counter.update(
            track_id=track_id,
            point=Point(x, y),
            frame_idx=frame_idx,
            timestamp_sec=frame_idx / fps,
        )
        if event is not None:
            events.append(event)
    return events


def _sequential(points: list[tuple[float, float]], start_frame: int = 0):
    return [(start_frame + i, pt) for i, pt in enumerate(points)]


# 1. IN crossing
def test_01_simple_in_crossing():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    path = [(300, y) for y in (120, 140, 165, 190, 200, 218, 235, 255)]
    events = _feed(counter, track_id=1, frames_and_points=_sequential(path))

    assert len(events) == 1
    assert events[0].direction == "IN"
    assert events[0].from_side == "A"
    assert events[0].to_side == "B"
    assert (counter.total_in, counter.total_out) == (1, 0)


# 2. OUT crossing
def test_02_simple_out_crossing():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    path = [(300, y) for y in (280, 260, 230, 205, 195, 175, 150, 130)]
    events = _feed(counter, track_id=2, frames_and_points=_sequential(path))

    assert len(events) == 1
    assert events[0].direction == "OUT"
    assert events[0].from_side == "B"
    assert events[0].to_side == "A"
    assert (counter.total_in, counter.total_out) == (0, 1)


# 3. Enter and then exit (same person / same ID)
def test_03_enter_then_exit_same_id():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=5
    )
    path = [
        (300, 120), (300, 135), (300, 170), (300, 200), (300, 230), (300, 250),  # IN
        (300, 260), (300, 260), (300, 260), (300, 250),
        (300, 220), (300, 195), (300, 170), (300, 140),  # OUT
    ]
    events = _feed(counter, track_id=7, frames_and_points=_sequential(path))

    assert [e.direction for e in events] == ["IN", "OUT"]
    assert (counter.total_in, counter.total_out) == (1, 1)


# 4. Repeated crossings by the same tracking ID
def test_04_repeated_crossings_same_id():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=3
    )
    path = [
        (300, 120), (300, 130), (300, 230), (300, 240),  # IN #1
        (300, 245), (300, 245), (300, 245),
        (300, 150), (300, 140),  # OUT #1
        (300, 135), (300, 135), (300, 135),
        (300, 235), (300, 245),  # IN #2
        (300, 250), (300, 250), (300, 250),
        (300, 145), (300, 130),  # OUT #2
    ]
    events = _feed(counter, track_id=3, frames_and_points=_sequential(path))

    assert [e.direction for e in events] == ["IN", "OUT", "IN", "OUT"]
    assert (counter.total_in, counter.total_out) == (2, 2)


# 5. Jitter near the counting line
def test_05_jitter_near_counting_line_no_count():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    ys = [120, 130, 194, 206, 190, 210, 196, 204, 189, 211, 198, 202]
    events = _feed(counter, track_id=4, frames_and_points=_sequential([(300, y) for y in ys]))

    assert events == []
    assert (counter.total_in, counter.total_out) == (0, 0)


# 6. Person approaches and turns back (including brief 1-frame toe over the margin)
def test_06_approach_and_turn_back_no_count():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    ys = [120, 130, 160, 195, 205, 222, 198, 175, 150, 120]
    events = _feed(counter, track_id=5, frames_and_points=_sequential([(300, y) for y in ys]))

    assert events == []
    assert (counter.total_in, counter.total_out) == (0, 0)


# 7. Fast crossing jumping completely across the dead zone between consecutive frames
def test_07_fast_crossing_between_frames():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    ys = [110, 130, 275, 300]
    events = _feed(counter, track_id=6, frames_and_points=_sequential([(300, y) for y in ys]))

    assert len(events) == 1
    assert events[0].direction == "IN"
    assert (counter.total_in, counter.total_out) == (1, 0)


# 8. Simultaneous crossings in opposite directions
def test_08_simultaneous_opposite_crossings():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    in_ys = [120, 135, 190, 210, 235, 260]
    out_ys = [280, 265, 210, 190, 165, 140]
    for frame_idx, (y_in, y_out) in enumerate(zip(in_ys, out_ys)):
        counter.update(track_id=10, point=Point(250, y_in), frame_idx=frame_idx, timestamp_sec=frame_idx / 30.0)
        counter.update(track_id=11, point=Point(350, y_out), frame_idx=frame_idx, timestamp_sec=frame_idx / 30.0)

    assert (counter.total_in, counter.total_out) == (1, 1)
    assert {ev.track_id for ev in counter.events} == {10, 11}


# 9. Crossing outside the finite counting line segment
def test_09_crossing_outside_finite_segment_no_count():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    # Line covers x in [100, 500] (padded ~[80, 520]). Person crosses at x=600.
    ys = [120, 135, 180, 200, 230, 260]
    events = _feed(counter, track_id=12, frames_and_points=_sequential([(600, y) for y in ys]))

    assert events == []
    assert (counter.total_in, counter.total_out) == (0, 0)

    # Confirm state advanced to Side B so later exiting back THROUGH the line counts OUT properly.
    return_ys = [260, 230, 200, 175, 145]
    return_events = _feed(counter, track_id=12, frames_and_points=_sequential([(300, y) for y in return_ys], start_frame=20))
    assert [e.direction for e in return_events] == ["OUT"]


# 10. New track appearing inside the dead zone
def test_10_new_track_appearing_inside_dead_zone_no_count():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    ys = [200, 205, 198, 225, 245, 270]
    events = _feed(counter, track_id=13, frames_and_points=_sequential([(300, y) for y in ys]))

    assert events == []
    assert (counter.total_in, counter.total_out) == (0, 0)


# 11. Vertical and diagonal counting lines
def test_11_vertical_and_diagonal_counting_lines():
    # Vertical line top-to-bottom at x=300: Side A is RIGHT (x>300), Side B is LEFT (x<300).
    vline = CrossingLine(p1=Point(300, 50), p2=Point(300, 450))
    normal = vline.unit_normal_to_side_b()
    assert normal.x == pytest.approx(-1.0)
    assert normal.y == pytest.approx(0.0)

    v_counter = LineCrossingCounter(vline, entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=5)
    xs = [380, 360, 320, 295, 270, 240]
    assert [e.direction for e in _feed(v_counter, track_id=1, frames_and_points=_sequential([(x, 250) for x in xs]))] == ["IN"]

    # Diagonal line from (100, 100) to (400, 400)
    dline = CrossingLine(p1=Point(100, 100), p2=Point(400, 400))
    d_counter = LineCrossingCounter(dline, entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=5)
    diag_path = [(320, 120), (300, 140), (250, 200), (200, 260), (160, 300), (140, 320)]
    assert [e.direction for e in _feed(d_counter, track_id=2, frames_and_points=_sequential(diag_path))] == ["IN"]


# 12. Reversed IN/OUT direction
def test_12_reversed_in_out_direction():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="B_TO_A", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    a_to_b = [(300, y) for y in (120, 140, 225, 250)]
    events = _feed(counter, track_id=1, frames_and_points=_sequential(a_to_b))

    assert [e.direction for e in events] == ["OUT"]
    assert (counter.total_in, counter.total_out) == (0, 1)


# 13. Brief missing frames (gap across boundary and gap during confirmation)
def test_13_brief_missing_frames_across_crossing():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=10
    )
    # Frames 3..7 are missing while the person passes behind an occlusion across the line.
    sparse = [
        (0, (300, 120)),
        (1, (300, 140)),
        (2, (300, 170)),
        # missing frames 3, 4, 5, 6, 7
        (8, (300, 230)),
        # missing frame 9 during confirmation
        (10, (300, 250)),
    ]
    events = _feed(counter, track_id=14, frames_and_points=sparse)

    assert len(events) == 1
    assert events[0].direction == "IN"
    assert (counter.total_in, counter.total_out) == (1, 0)


# 14. Complete state reset for a new video
def test_14_complete_state_reset():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=5
    )
    _feed(counter, track_id=1, frames_and_points=_sequential([(300, 120), (300, 130), (300, 230), (300, 250)]))
    assert (counter.total_in, counter.total_out) == (1, 0)
    assert len(counter.get_trail(1)) > 0

    counter.reset()
    assert (counter.total_in, counter.total_out) == (0, 0)
    assert counter.events == []
    assert counter.get_trail(1) == []

    # Reusing the same track_id after reset starts completely clean.
    events_after = _feed(
        counter, track_id=1, frames_and_points=_sequential([(300, 120), (300, 130), (300, 230), (300, 250)])
    )
    assert len(events_after) == 1
    assert (counter.total_in, counter.total_out) == (1, 0)


# Extra safety checks: cooldown, geometry helpers, and invalid arguments
def test_cooldown_prevents_duplicate_bounce():
    counter = LineCrossingCounter(
        _horizontal_line(), entry_direction="A_TO_B", margin_px=15, confirm_frames=2, cooldown_frames=15
    )
    ys = [120, 130, 195, 220, 235, 175, 170, 230, 245]
    events = _feed(counter, track_id=9, frames_and_points=_sequential([(300, y) for y in ys]))

    assert len(events) == 1
    assert (counter.total_in, counter.total_out) == (1, 0)


def test_geometry_helpers_and_validation():
    bbox = BoundingBox(100, 50, 200, 250)
    assert bbox.anchor_point("bottom_center") == Point(150.0, 250.0)
    assert bbox.anchor_point("center") == Point(150.0, 150.0)

    assert auto_dead_zone_px(1280, 720) == 18
    assert auto_dead_zone_px(640, 360) == 10
    assert auto_dead_zone_px(3840, 2160) == 35

    assert segments_intersect(Point(0, 0), Point(10, 10), Point(0, 10), Point(10, 0)) is True
    assert segments_intersect(Point(0, 0), Point(10, 0), Point(0, 5), Point(10, 5)) is False

    with pytest.raises(ValueError):
        CrossingLine(p1=Point(10, 10), p2=Point(10, 10))
    with pytest.raises(ValueError):
        BoundingBox(200, 50, 100, 250)
