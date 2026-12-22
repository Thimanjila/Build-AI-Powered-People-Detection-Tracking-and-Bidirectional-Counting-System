"""Lightweight DTOs for upload, processing commands, and job status responses."""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.entities.geometry import AnchorMode, EntryDirection
from app.domain.entities.models import ProcessingResult, VideoMetadata


@dataclass(frozen=True)
class LineConfigDTO:
    """Default or user-specified counting line configuration."""

    x1: float
    y1: float
    x2: float
    y2: float
    entry_direction: EntryDirection = "A_TO_B"


@dataclass(frozen=True)
class UploadVideoResult:
    """Returned after validating and registering a newly uploaded video."""

    job_id: str
    filename: str
    metadata: VideoMetadata
    default_margin_px: int
    default_line: LineConfigDTO


@dataclass(frozen=True)
class ProcessVideoCommand:
    """Parameters needed to process an uploaded video job."""

    job_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    entry_direction: EntryDirection = "A_TO_B"
    anchor_mode: AnchorMode = "bottom_center"


@dataclass(frozen=True)
class JobStatusDTO:
    """Snapshot of a job's current state, progress, error, or final result."""

    job_id: str
    state: str
    progress: float
    stage: str
    error: str | None = None
    result: ProcessingResult | None = None
    updated_at: float = 0.0
