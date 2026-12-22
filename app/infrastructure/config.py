"""Central infrastructure configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppConfig:
    """Single source of truth for validation limits, model, and runtime paths."""

    runtime_dir: Path = Path(os.getenv("RUNTIME_DIR", str(PROJECT_ROOT / "runtime")))
    static_dir: Path = PROJECT_ROOT / "app" / "presentation" / "static"

    # Upload validation limits (strictly enforced per assessment requirements)
    allowed_extensions: frozenset[str] = frozenset({".mp4"})
    min_file_size_bytes: int = 1
    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "25"))
    max_file_size_bytes: int = max_file_size_mb * 1024 * 1024
    min_video_duration_sec: float = 0.5
    max_video_duration_sec: float = float(os.getenv("MAX_VIDEO_DURATION_SEC", "15.0"))
    max_landscape_width: int = 1280
    max_landscape_height: int = 720
    max_fps: float = 240.0

    # Detection & tracking
    yolo_model_name: str = os.getenv("YOLO_MODEL", "yolo11n.pt")
    detection_conf: float = float(os.getenv("DETECTION_CONF", "0.35"))
    detection_iou: float = float(os.getenv("DETECTION_IOU", "0.50"))
    detection_imgsz: int = int(os.getenv("DETECTION_IMGSZ", "640"))
    device: str = os.getenv("INFERENCE_DEVICE", "cpu")
    track_buffer_seconds: float = float(os.getenv("TRACK_BUFFER_SECONDS", "1.5"))

    # Bidirectional line-crossing defaults
    default_anchor_mode: str = os.getenv("ANCHOR_MODE", "bottom_center")
    dead_zone_ratio: float = float(os.getenv("DEAD_ZONE_RATIO", "0.025"))
    dead_zone_min_px: int = 10
    dead_zone_max_px: int = 35
    confirm_seconds: float = float(os.getenv("CONFIRM_SECONDS", "0.07"))
    confirm_min_frames: int = 2
    cooldown_seconds: float = float(os.getenv("COOLDOWN_SECONDS", "0.60"))
    segment_pad_ratio: float = float(os.getenv("SEGMENT_PAD_RATIO", "0.05"))
    trail_max_points: int = 20

    # Temporary job cleanup
    job_ttl_seconds: int = int(os.getenv("JOB_TTL_SECONDS", "1800"))
