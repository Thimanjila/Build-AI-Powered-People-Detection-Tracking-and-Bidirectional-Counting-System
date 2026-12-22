"""Pydantic HTTP request/response models for the FastAPI presentation layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ProcessLineRequest(BaseModel):
    """Counting line coordinates and direction sent from the frontend."""

    job_id: str = Field(..., min_length=1)
    x1: float
    y1: float
    x2: float
    y2: float
    entry_direction: Literal["A_TO_B", "B_TO_A"] = "A_TO_B"
    anchor_mode: Literal["bottom_center", "center"] = "bottom_center"


class HealthResponse(BaseModel):
    """Service health and configured validation limits."""

    status: str
    model: str
    max_file_size_mb: int
    max_duration_sec: float
    max_resolution: str


class JobStartedResponse(BaseModel):
    """Immediate response returned after queuing background processing."""

    job_id: str
    state: str


class JobStatusResponse(BaseModel):
    """Current progress snapshot or completed result payload."""

    job_id: str
    state: str
    progress: float
    stage: str
    error: str | None = None
    result: dict[str, Any] | None = None
    video_url: str | None = None


class ResetResponse(BaseModel):
    """Response confirming job reset and temp-file cleanup."""

    status: str
    deleted: bool
