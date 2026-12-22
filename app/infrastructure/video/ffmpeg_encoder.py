"""FFmpeg H.264 encoder adapter (implements domain VideoEncoder port).

Uses system `ffmpeg` first (Docker / Linux hosting) and falls back to the
static FFmpeg binary bundled by `imageio-ffmpeg` for local development.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class VideoEncodingError(RuntimeError):
    """Raised when FFmpeg fails to encode a browser-compatible H.264 MP4."""


def resolve_ffmpeg_binary() -> str:
    """Return path to system ffmpeg or fall back to imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise VideoEncodingError(
            "FFmpeg is not available. Install system ffmpeg or imageio-ffmpeg."
        ) from exc


class FFmpegVideoEncoder:
    """Transcodes OpenCV output to browser-compatible H.264 MP4 (yuv420p + faststart)."""

    def __init__(self, preset: str = "fast", crf: int = 23, timeout_sec: int = 120) -> None:
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive.")
        self.preset = preset
        self.crf = crf
        self.timeout_sec = timeout_sec

    def encode_h264(self, input_path: Path, output_path: Path) -> None:
        if not input_path.exists():
            raise VideoEncodingError(f"Intermediate video file not found: {input_path}")

        ffmpeg = resolve_ffmpeg_binary()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(input_path),
            "-c:v",
            "libx264",
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(output_path),
        ]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            if output_path.exists():
                output_path.unlink(missing_ok=True)
            raise VideoEncodingError(
                f"FFmpeg H.264 encoding timed out after {self.timeout_sec} seconds."
            ) from exc
        if result.returncode != 0:
            raise VideoEncodingError(f"FFmpeg H.264 encoding failed: {result.stderr[-500:]}")
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise VideoEncodingError("FFmpeg produced an empty output video file.")
