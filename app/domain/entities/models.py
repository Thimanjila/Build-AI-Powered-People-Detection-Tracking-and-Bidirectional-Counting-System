"""Domain data models for detections, tracking, events, and video results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.domain.entities.geometry import BoundingBox, Side

EventDirection = Literal["IN", "OUT"]


@dataclass(frozen=True)
class TrackedPerson:
    """Single tracked person observation produced for one video frame."""

    track_id: int
    bbox: BoundingBox
    confidence: float


@dataclass(frozen=True)
class CrossingEvent:
    """Completed bidirectional crossing emitted by LineCrossingCounter."""

    frame_idx: int
    timestamp_sec: float
    track_id: int
    direction: EventDirection
    from_side: Side
    to_side: Side


@dataclass(frozen=True)
class TimelinePoint:
    """Cumulative IN/OUT counts valid from the given video timestamp onward."""

    frame_idx: int
    timestamp_sec: float
    total_in: int
    total_out: int


@dataclass(frozen=True)
class VideoMetadata:
    """Validated metadata extracted from an uploaded MP4 file."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    file_size_bytes: int


@dataclass(frozen=True)
class ProcessingMetrics:
    """Measured runtime performance for a completed video job."""

    elapsed_sec: float
    frames_processed: int
    processing_fps: float


@dataclass(frozen=True)
class EnvironmentInfo:
    """Actual runtime environment details captured during processing."""

    python_version: str
    platform_name: str
    cpu_count: int | None
    memory_total_gb: float | None
    device: str
    model_name: str
    tracker_name: str
    conf_threshold: float
    iou_threshold: float
    imgsz: int
    anchor_mode: str
    dead_zone_px: float
    confirm_frames: int
    cooldown_frames: int
    track_buffer_frames: int


@dataclass(frozen=True)
class ProcessingResult:
    """Complete output returned after processing a video."""

    total_in: int
    total_out: int
    net: int
    timeline: list[TimelinePoint]
    events: list[CrossingEvent]
    video: VideoMetadata
    metrics: ProcessingMetrics
    environment: EnvironmentInfo
    line_x1: float
    line_y1: float
    line_x2: float
    line_y2: float
    entry_direction: str
