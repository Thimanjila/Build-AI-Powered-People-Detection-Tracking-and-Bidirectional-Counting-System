"""Pure-Python bidirectional line-crossing state machine.

This module intentionally has zero imports from YOLO, ByteTrack, OpenCV, or
FastAPI so it can be understood easily, verified in isolation, and modified
live during a technical interview.

Algorithm summary:
1. Compute signed perpendicular distance `d` from the counting line P1 -> P2:
   - d < 0  => Side A
   - d > 0  => Side B
2. Classify `d` into three zones using a hysteresis dead zone `±margin_px`:
   - d <= -margin_px  => firmly Side A
   - |d| < margin_px  => dead zone (prevents boundary jitter counts)
   - d >= +margin_px  => firmly Side B
3. Maintain a lightweight state machine per tracking ID:
   - Rule 1 (Starting side): Ignore crossings until a track is firmly observed
     on Side A or Side B (prevents fake counts when a track spawns in the dead zone).
   - Rule 2 (Stable confirmation): Require `confirm_frames` consecutive firm
     observations on the opposite side before confirming (stops flickers & turn-backs).
   - Rule 3 (Finite segment gate): Require the movement path (either any
     consecutive step or direct last_confirmed -> current jump) to intersect the
     finite counting line segment (catches fast jumps, ignores off-line traffic).
   - Rule 4 (Cooldown): Enforce `cooldown_frames` between consecutive events for
     the same tracking ID to prevent rapid bounce duplicates.
   - Rule 5 (No permanent ID lock): Always update `confirmed_side` to the new
     firm side so the same person can enter (IN) and later exit (OUT) repeatedly,
     and walking around the line endpoints does not leave a stale side behind.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.domain.entities.geometry import CrossingLine, EntryDirection, Point, Side
from app.domain.entities.models import CrossingEvent, EventDirection


@dataclass
class _TrackState:
    """Internal per-track crossing state."""

    confirmed_side: Side | None = None
    last_confirmed_pos: Point | None = None
    prev_pos: Point | None = None
    pending_side: Side | None = None
    pending_count: int = 0
    pending_crossed_segment: bool = False
    last_event_frame: int | None = None
    trail: list[Point] = field(default_factory=list)

    def clear_pending(self) -> None:
        self.pending_side = None
        self.pending_count = 0
        self.pending_crossed_segment = False


class LineCrossingCounter:
    """Counts completed IN and OUT crossings across a directed CrossingLine."""

    def __init__(
        self,
        line: CrossingLine,
        entry_direction: EntryDirection = "A_TO_B",
        margin_px: float = 18.0,
        confirm_frames: int = 2,
        cooldown_frames: int = 18,
        trail_max_points: int = 20,
    ) -> None:
        self._validate_params(entry_direction, margin_px, confirm_frames, cooldown_frames, trail_max_points)

        self.line = line
        self.entry_direction: EntryDirection = entry_direction
        self.margin_px = float(margin_px)
        self.confirm_frames = int(confirm_frames)
        self.cooldown_frames = int(cooldown_frames)
        self.trail_max_points = int(trail_max_points)

        self.total_in: int = 0
        self.total_out: int = 0
        self.events: list[CrossingEvent] = []
        self._tracks: dict[int, _TrackState] = {}

    @staticmethod
    def _validate_params(
        entry_direction: EntryDirection,
        margin_px: float,
        confirm_frames: int,
        cooldown_frames: int,
        trail_max_points: int,
    ) -> None:
        if entry_direction not in ("A_TO_B", "B_TO_A"):
            raise ValueError(f"Invalid entry_direction: {entry_direction}")
        if margin_px < 0:
            raise ValueError("margin_px must be non-negative.")
        if confirm_frames < 1:
            raise ValueError("confirm_frames must be at least 1.")
        if cooldown_frames < 0:
            raise ValueError("cooldown_frames must be non-negative.")
        if trail_max_points < 0:
            raise ValueError("trail_max_points must be non-negative.")

    def reset(self) -> None:
        """Reset all counters, crossing events, and track states for a fresh video."""
        self.total_in = 0
        self.total_out = 0
        self.events.clear()
        self._tracks.clear()

    def get_trail(self, track_id: int) -> list[Point]:
        """Return recent anchor points for optional trail visualization."""
        state = self._tracks.get(track_id)
        return list(state.trail) if state else []

    def update(
        self,
        track_id: int,
        point: Point,
        frame_idx: int,
        timestamp_sec: float,
    ) -> CrossingEvent | None:
        """Update state with one tracked person position and emit an event if crossed."""
        state = self._get_or_create_track(track_id)
        step_crossed = self._did_step_cross_line(state.prev_pos, point)
        zone = self._classify_zone(self.line.signed_distance(point))

        event: CrossingEvent | None = None
        if state.confirmed_side is None:
            self._initialize_starting_side(state, zone, point)
        elif zone is None:
            self._handle_dead_zone(state, step_crossed)
        elif zone == state.confirmed_side:
            self._handle_same_side(state, point)
        else:
            event = self._handle_opposite_side(
                track_id=track_id,
                state=state,
                target_side=zone,
                point=point,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                step_crossed=step_crossed,
            )

        state.prev_pos = point
        self._append_trail(state, point)
        return event

    def _get_or_create_track(self, track_id: int) -> _TrackState:
        state = self._tracks.get(track_id)
        if state is None:
            state = _TrackState()
            self._tracks[track_id] = state
        return state

    def _classify_zone(self, signed_distance: float) -> Side | None:
        if signed_distance <= -self.margin_px:
            return "A"
        if signed_distance >= self.margin_px:
            return "B"
        return None  # Inside the hysteresis dead zone

    def _did_step_cross_line(self, prev_pos: Point | None, curr_pos: Point) -> bool:
        return prev_pos is not None and self.line.intersects_segment(prev_pos, curr_pos)

    def _initialize_starting_side(
        self,
        state: _TrackState,
        zone: Side | None,
        point: Point,
    ) -> None:
        if zone is None:
            state.clear_pending()
            return

        self._increment_pending(state, zone)
        if state.pending_count >= self.confirm_frames:
            state.confirmed_side = zone
            state.last_confirmed_pos = point
            state.clear_pending()

    def _handle_dead_zone(self, state: _TrackState, step_crossed: bool) -> None:
        # Preserve segment-crossing flag while waiting for a firm exit from the dead zone.
        if step_crossed:
            state.pending_crossed_segment = True
        state.pending_side = None
        state.pending_count = 0

    def _handle_same_side(self, state: _TrackState, point: Point) -> None:
        # Returning to the same side represents normal motion or a turn-back (no count).
        state.last_confirmed_pos = point
        state.clear_pending()

    def _handle_opposite_side(
        self,
        track_id: int,
        state: _TrackState,
        target_side: Side,
        point: Point,
        frame_idx: int,
        timestamp_sec: float,
        step_crossed: bool,
    ) -> CrossingEvent | None:
        direct_crossed = (
            state.last_confirmed_pos is not None
            and self.line.intersects_segment(state.last_confirmed_pos, point)
        )
        self._increment_pending(state, target_side)
        state.pending_crossed_segment = (
            state.pending_crossed_segment or step_crossed or direct_crossed
        )

        if state.pending_count < self.confirm_frames:
            return None

        event: CrossingEvent | None = None
        from_side = state.confirmed_side
        assert from_side is not None  # Guaranteed by caller

        if state.pending_crossed_segment and self._cooldown_elapsed(state, frame_idx):
            event = self._record_event(
                track_id=track_id,
                from_side=from_side,
                to_side=target_side,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
            )
            state.last_event_frame = frame_idx

        # Always advance confirmed_side to enable re-entry and avoid stale off-line state.
        state.confirmed_side = target_side
        state.last_confirmed_pos = point
        state.clear_pending()
        return event

    def _increment_pending(self, state: _TrackState, side: Side) -> None:
        if state.pending_side == side:
            state.pending_count += 1
        else:
            state.pending_side = side
            state.pending_count = 1

    def _cooldown_elapsed(self, state: _TrackState, frame_idx: int) -> bool:
        if state.last_event_frame is None:
            return True
        return (frame_idx - state.last_event_frame) >= self.cooldown_frames

    def _record_event(
        self,
        track_id: int,
        from_side: Side,
        to_side: Side,
        frame_idx: int,
        timestamp_sec: float,
    ) -> CrossingEvent:
        direction = self._map_direction(from_side, to_side)
        if direction == "IN":
            self.total_in += 1
        else:
            self.total_out += 1

        event = CrossingEvent(
            frame_idx=frame_idx,
            timestamp_sec=round(timestamp_sec, 3),
            track_id=track_id,
            direction=direction,
            from_side=from_side,
            to_side=to_side,
        )
        self.events.append(event)
        return event

    def _map_direction(self, from_side: Side, to_side: Side) -> EventDirection:
        transition = f"{from_side}_TO_{to_side}"
        return "IN" if transition == self.entry_direction else "OUT"

    def _append_trail(self, state: _TrackState, point: Point) -> None:
        if self.trail_max_points <= 0:
            return
        state.trail.append(point)
        overflow = len(state.trail) - self.trail_max_points
        if overflow > 0:
            del state.trail[0:overflow]
