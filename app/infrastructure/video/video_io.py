"""Minimal OpenCV VideoCapture / VideoWriter helpers to keep cv2 out of application layer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import cv2


class VideoIOError(RuntimeError):
    """Raised when opening or writing a video stream fails."""


def read_video_info(video_path: Path) -> tuple[int, int, float, int]:
    """Return (width, height, fps, frame_count_hint) for an openable video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoIOError(f"Could not open video for processing: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            raise VideoIOError("Video has invalid frame dimensions.")
        if fps <= 0.0 or fps > 240.0:
            raise VideoIOError(f"Video has invalid FPS: {fps}")
        return width, height, fps, frame_count
    finally:
        cap.release()


def iter_video_frames(video_path: Path) -> Iterator[tuple[int, Any]]:
    """Yield (frame_idx, frame) pairs from a video file and always release the handle."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoIOError(f"Could not open video for reading: {video_path}")
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame_idx, frame
            frame_idx += 1
    finally:
        cap.release()


class RawVideoWriter:
    """Context-managed OpenCV VideoWriter for intermediate annotated MP4 frames."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        self._writer: cv2.VideoWriter | None = None

    def __enter__(self) -> "RawVideoWriter":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            str(self.output_path), fourcc, self.fps, (self.width, self.height)
        )
        if not self._writer.isOpened():
            raise VideoIOError(f"Could not initialize video writer: {self.output_path}")
        return self

    def write(self, frame: Any) -> None:
        if self._writer is None:
            raise VideoIOError("Video writer is not open.")
        self._writer.write(frame)

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
