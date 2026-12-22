"""Video upload validation using OpenCV (implements domain VideoValidator port)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2

from app.domain.entities.models import VideoMetadata
from app.infrastructure.config import AppConfig


class VideoValidationError(ValueError):
    """Raised when an uploaded video violates format, size, duration, or integrity rules."""


class OpenCVVideoValidator:
    """Validates MP4 format, size, readability, FPS, strict duration, and 720p resolution."""

    def __init__(self, cfg: AppConfig) -> None:
        self._cfg = cfg

    def validate_filename_and_size(self, filename: str | None, file_size_bytes: int) -> None:
        """Validate extension and byte size before decoding the video stream."""
        if not filename or not filename.strip():
            raise VideoValidationError("Please select an MP4 video file to upload.")

        suffix = Path(filename).suffix.lower()
        if suffix not in self._cfg.allowed_extensions:
            raise VideoValidationError(
                f"Unsupported file type '{suffix or 'unknown'}'. Only .mp4 files are allowed."
            )

        if file_size_bytes < self._cfg.min_file_size_bytes:
            raise VideoValidationError("The uploaded file is empty (0 bytes).")

        if file_size_bytes > self._cfg.max_file_size_bytes:
            size_mb = file_size_bytes / (1024 * 1024)
            raise VideoValidationError(
                f"File is too large ({size_mb:.2f} MB). Maximum allowed size is "
                f"{self._cfg.max_file_size_mb} MB."
            )

    def _validate_resolution(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise VideoValidationError("Invalid video dimensions.")

        max_w = self._cfg.max_landscape_width
        max_h = self._cfg.max_landscape_height
        fits_landscape = width <= max_w and height <= max_h
        fits_portrait = width <= max_h and height <= max_w
        if not (fits_landscape or fits_portrait):
            raise VideoValidationError(
                f"Resolution {width}x{height} exceeds the maximum allowed "
                f"({max_w}x{max_h} landscape or {max_h}x{max_w} portrait)."
            )

    def validate(self, video_path: Path, preview_path: Path | None = None) -> VideoMetadata:
        """Decode and validate an MP4 file, optionally writing a JPEG preview of frame 0."""
        if not video_path.exists():
            raise VideoValidationError("Uploaded video file could not be found on the server.")

        if video_path.suffix.lower() not in self._cfg.allowed_extensions:
            raise VideoValidationError(
                f"Unsupported file type '{video_path.suffix or 'unknown'}'. Only .mp4 files are allowed."
            )

        file_size_bytes = video_path.stat().st_size
        self.validate_filename_and_size(video_path.name, file_size_bytes)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise VideoValidationError(
                "Could not open this MP4 file. It may be corrupted or use an unsupported codec."
            )

        try:
            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise VideoValidationError(
                    "Could not read frames from this MP4 file. The video may be corrupted or empty."
                )

            height, width = first_frame.shape[:2]
            self._validate_resolution(width, height)

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(fps) or fps <= 0.0 or fps > self._cfg.max_fps:
                raise VideoValidationError(
                    f"Invalid or unsupported frame rate (FPS: {fps})."
                )

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if frame_count <= 0:
                frame_count = self._count_frames(cap, fps)

            if frame_count <= 0:
                raise VideoValidationError("Video contains no decodable frames.")

            # Strictly enforce duration BEFORE rounding for display.
            raw_duration = frame_count / fps
            if raw_duration < self._cfg.min_video_duration_sec:
                raise VideoValidationError(
                    f"Video is too short ({raw_duration:.2f}s). Minimum duration is "
                    f"{self._cfg.min_video_duration_sec:.1f} seconds."
                )
            if raw_duration > self._cfg.max_video_duration_sec:
                raise VideoValidationError(
                    f"Video is too long ({raw_duration:.2f}s). Maximum allowed duration is "
                    f"{self._cfg.max_video_duration_sec:.1f} seconds."
                )

            if preview_path is not None:
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                saved = cv2.imwrite(str(preview_path), first_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not saved:
                    raise VideoValidationError("Failed to generate first-frame preview image.")

            return VideoMetadata(
                width=width,
                height=height,
                fps=round(fps, 3),
                frame_count=frame_count,
                duration_sec=round(raw_duration, 3),
                file_size_bytes=file_size_bytes,
            )
        finally:
            cap.release()

    def _count_frames(self, cap: cv2.VideoCapture, fps: float) -> int:
        """Count frames manually when MP4 metadata omits CAP_PROP_FRAME_COUNT."""
        count = 1  # first_frame was already read
        max_frames_to_scan = int(math.ceil(self._cfg.max_video_duration_sec * fps)) + 1
        while count <= max_frames_to_scan:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
        return count
