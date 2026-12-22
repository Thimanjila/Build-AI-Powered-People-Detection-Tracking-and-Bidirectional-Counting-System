"""Minimal Protocol ports separating domain/application from infrastructure.

Keeping these small and concrete avoids unnecessary abstractions while letting
the application layer stay decoupled from YOLO, ByteTrack, OpenCV, and FFmpeg.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from app.domain.entities.models import TrackedPerson, VideoMetadata


class PersonTracker(Protocol):
    """Detects and tracks people across sequential video frames."""

    def configure_for_video(self, fps: float) -> int:
        """Prepare fresh per-video tracker settings and return active track_buffer."""
        ...

    def reset(self) -> None:
        """Clear internal tracking state so IDs never leak between videos."""
        ...

    def track_frame(self, frame: Any) -> list[TrackedPerson]:
        """Return tracked person detections for a single video frame."""
        ...


class VideoValidator(Protocol):
    """Validates uploaded video files and optionally saves a first-frame preview."""

    def validate(self, video_path: Path, preview_path: Path | None = None) -> VideoMetadata:
        """Validate video integrity and limits, returning VideoMetadata."""
        ...


class VideoEncoder(Protocol):
    """Re-encodes rendered video frames into a browser-compatible MP4."""

    def encode_h264(self, input_path: Path, output_path: Path) -> None:
        """Transcode input video to H.264 MP4 (yuv420p) at output_path."""
        ...
