"""Automated tests for video validation, rendering, FFmpeg encoding, and JobStore."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from app.domain.entities.geometry import BoundingBox, CrossingLine, Point
from app.domain.entities.models import TrackedPerson, VideoMetadata
from app.infrastructure.config import AppConfig
from app.infrastructure.storage.job_store import (
    JobBusyError,
    JobNotFoundError,
    JobRecord,
    JobStore,
)
from app.infrastructure.video.ffmpeg_encoder import (
    FFmpegVideoEncoder,
    VideoEncodingError,
    resolve_ffmpeg_binary,
)
from app.infrastructure.video.opencv_renderer import OpenCVFrameRenderer
from app.infrastructure.video.validator import OpenCVVideoValidator, VideoValidationError


def create_synthetic_mp4(
    path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    frame_count: int = 20,
) -> Path:
    """Create a real playable synthetic MP4 using OpenCV for tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic test MP4"
    try:
        for i in range(frame_count):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            x = int((i / max(frame_count - 1, 1)) * (width - 40))
            cv2.rectangle(frame, (x, height // 2 - 20), (x + 30, height // 2 + 20), (0, 200, 100), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _test_config(tmp_path: Path) -> AppConfig:
    return AppConfig(runtime_dir=tmp_path / "runtime")


def test_validator_accepts_valid_landscape_and_portrait_720p(tmp_path: Path):
    validator = OpenCVVideoValidator(_test_config(tmp_path))

    landscape = create_synthetic_mp4(tmp_path / "land.mp4", width=1280, height=720, fps=10.0, frame_count=20)
    preview = tmp_path / "land_preview.jpg"
    meta_land = validator.validate(landscape, preview_path=preview)
    assert meta_land.width == 1280
    assert meta_land.height == 720
    assert meta_land.duration_sec == pytest.approx(2.0, abs=0.05)
    assert preview.exists() and preview.stat().st_size > 0

    portrait = create_synthetic_mp4(tmp_path / "port.mp4", width=720, height=1280, fps=10.0, frame_count=15)
    meta_port = validator.validate(portrait)
    assert meta_port.width == 720
    assert meta_port.height == 1280


def test_validator_strictly_enforces_15_second_limit(tmp_path: Path):
    validator = OpenCVVideoValidator(_test_config(tmp_path))

    # Exactly 15.0s -> allowed
    exact_15 = create_synthetic_mp4(tmp_path / "exact15.mp4", fps=10.0, frame_count=150)
    meta = validator.validate(exact_15)
    assert meta.duration_sec == pytest.approx(15.0, abs=0.01)

    # 15.1s -> MUST be rejected (strictly 15.0s, no 15.2s tolerance!)
    over_15 = create_synthetic_mp4(tmp_path / "over15.mp4", fps=10.0, frame_count=151)
    with pytest.raises(VideoValidationError, match="15.0"):
        validator.validate(over_15)

    # 0.3s -> too short
    too_short = create_synthetic_mp4(tmp_path / "short.mp4", fps=10.0, frame_count=3)
    with pytest.raises(VideoValidationError, match="too short"):
        validator.validate(too_short)


def test_validator_rejects_bad_extension_size_resolution_and_corrupt_files(tmp_path: Path):
    validator = OpenCVVideoValidator(_test_config(tmp_path))

    with pytest.raises(VideoValidationError, match="Only .mp4"):
        validator.validate_filename_and_size("clip.avi", 1024)

    with pytest.raises(VideoValidationError, match="empty"):
        validator.validate_filename_and_size("clip.mp4", 0)

    with pytest.raises(VideoValidationError, match="25 MB"):
        validator.validate_filename_and_size("clip.mp4", 25 * 1024 * 1024 + 1)

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real mp4 file content")
    with pytest.raises(VideoValidationError, match="Could not open"):
        validator.validate(corrupt)

    too_big_res = create_synthetic_mp4(tmp_path / "1080p.mp4", width=1920, height=1080, fps=10.0, frame_count=10)
    with pytest.raises(VideoValidationError, match="Resolution"):
        validator.validate(too_big_res)


def test_opencv_renderer_draws_annotations_on_frame():
    renderer = OpenCVFrameRenderer()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    original = frame.copy()

    line = CrossingLine(Point(100, 180), Point(540, 180))
    person = TrackedPerson(track_id=5, bbox=BoundingBox(280, 100, 340, 220), confidence=0.92)
    anchor = person.bbox.anchor_point("bottom_center")

    renderer.draw_counting_boundary(frame, line, entry_direction="A_TO_B", margin_px=15.0)
    renderer.draw_tracked_person(frame, person, anchor, trail=[Point(310, 160), anchor])
    renderer.draw_hud(frame, total_in=2, total_out=1, timestamp_sec=3.5)

    assert not np.array_equal(frame, original)


def test_ffmpeg_encoder_produces_valid_h264_mp4(tmp_path: Path):
    ffmpeg_bin = resolve_ffmpeg_binary()
    assert Path(ffmpeg_bin).exists()

    raw_mp4 = create_synthetic_mp4(tmp_path / "raw.mp4", width=320, height=240, fps=10.0, frame_count=15)
    encoded_mp4 = tmp_path / "h264.mp4"

    encoder = FFmpegVideoEncoder()
    encoder.encode_h264(raw_mp4, encoded_mp4)

    assert encoded_mp4.exists() and encoded_mp4.stat().st_size > 0
    # Verify OpenCV can read back the encoded H.264 frames.
    cap = cv2.VideoCapture(str(encoded_mp4))
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame is not None
        assert frame.shape[:2] == (240, 320)
    finally:
        cap.release()

    with pytest.raises(VideoEncodingError):
        encoder.encode_h264(tmp_path / "does_not_exist.mp4", tmp_path / "out.mp4")


def test_ffmpeg_encoder_handles_timeout_and_cleans_partial_output(tmp_path: Path):
    raw_mp4 = create_synthetic_mp4(tmp_path / "raw_timeout.mp4", width=320, height=240, fps=10.0, frame_count=10)
    out_mp4 = tmp_path / "partial.mp4"
    out_mp4.write_bytes(b"partial")

    encoder = FFmpegVideoEncoder(timeout_sec=120)
    with patch(
        "app.infrastructure.video.ffmpeg_encoder.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=120),
    ) as mock_run:
        with pytest.raises(VideoEncodingError, match="timed out after 120 seconds"):
            encoder.encode_h264(raw_mp4, out_mp4)
        assert mock_run.call_args.kwargs["timeout"] == 120

    assert not out_mp4.exists()


def test_job_store_cleanup_stale_uuid_directories(tmp_path: Path):
    store = JobStore(runtime_dir=tmp_path / "runtime", ttl_seconds=60)
    meta = VideoMetadata(width=320, height=240, fps=10.0, frame_count=20, duration_sec=2.0, file_size_bytes=1234)

    # Tracked active job must NOT be deleted.
    active_id, active_dir, inp, prev, out = store.create_job_paths()
    store.save_job(JobRecord(job_id=active_id, filename="a.mp4", job_dir=active_dir, input_path=inp, preview_path=prev, output_path=out, metadata=meta))

    # Orphan UUID folder (not in memory) SHOULD be deleted on startup sweep.
    orphan_dir = store.runtime_dir / "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "input.mp4").write_bytes(b"stale")

    # Non-UUID folder must be left untouched.
    other_dir = store.runtime_dir / "keep_me"
    other_dir.mkdir(parents=True)

    # Respect age_limit when max_age_seconds > 0.
    assert store.cleanup_stale_directories(now=time.time(), max_age_seconds=3600) == 0
    assert orphan_dir.exists()

    # Startup sweep (max_age_seconds=0) removes only orphaned UUID folder.
    removed = store.cleanup_stale_directories(max_age_seconds=0)
    assert removed == 1
    assert not orphan_dir.exists()
    assert active_dir.exists()
    assert other_dir.exists()


def test_job_store_thread_safety_busy_protection_and_ttl_cleanup(tmp_path: Path):
    store = JobStore(runtime_dir=tmp_path / "runtime", ttl_seconds=60)
    meta = VideoMetadata(width=320, height=240, fps=10.0, frame_count=20, duration_sec=2.0, file_size_bytes=1234)

    # Create jobs concurrently from multiple threads.
    created_ids: list[str] = []
    lock = threading.Lock()

    def _create_one():
        jid, jdir, inp, prev, out = store.create_job_paths()
        rec = JobRecord(job_id=jid, filename="a.mp4", job_dir=jdir, input_path=inp, preview_path=prev, output_path=out, metadata=meta)
        store.save_job(rec)
        with lock:
            created_ids.append(jid)

    threads = [threading.Thread(target=_create_one) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(set(created_ids)) == 8

    # Busy protection while processing.
    first_id = created_ids[0]
    first_dir = store.get_job(first_id).job_dir
    store.update_job(first_id, state="processing")
    with pytest.raises(JobBusyError):
        store.delete_job(first_id)

    # TTL cleanup skips processing jobs and removes expired idle jobs.
    future = time.time() + 120
    removed = store.cleanup_expired(now=future)
    assert removed == 7
    assert first_dir.exists()
    assert store.get_job(first_id).state == "processing"

    # Force/completed deletion cleans up directory.
    store.update_job(first_id, state="completed")
    assert store.delete_job(first_id) is True
    assert not first_dir.exists()
    assert store.delete_job(first_id) is False
    with pytest.raises(JobNotFoundError):
        store.get_job(first_id)
