"""Automated tests for UploadVideoUseCase, ProcessVideoUseCase, and ResetJobUseCase."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import pytest

from app.application.dto.schemas import ProcessVideoCommand
from app.application.use_cases.process_video import InvalidLineConfigError, ProcessVideoUseCase
from app.application.use_cases.reset_job import ResetJobUseCase
from app.application.use_cases.upload_video import UploadVideoUseCase
from app.domain.entities.geometry import BoundingBox
from app.domain.entities.models import TrackedPerson
from app.infrastructure.config import AppConfig
from app.infrastructure.storage.job_store import JobNotFoundError, JobStore
from app.infrastructure.video.ffmpeg_encoder import FFmpegVideoEncoder
from app.infrastructure.video.opencv_renderer import OpenCVFrameRenderer
from app.infrastructure.video.validator import OpenCVVideoValidator, VideoValidationError
from tests.test_video_infrastructure import create_synthetic_mp4


class _ScriptedTracker:
    """Fake PersonTracker returning deterministic bounding boxes per frame."""

    def __init__(self, frame_people: list[list[TrackedPerson]]) -> None:
        self._frame_people = frame_people
        self._idx = 0
        self.configured_fps: list[float] = []
        self.reset_count = 0

    def configure_for_video(self, fps: float) -> int:
        self.configured_fps.append(fps)
        self._idx = 0
        return round(1.5 * fps)

    def reset(self) -> None:
        self.reset_count += 1
        self._idx = 0

    def track_frame(self, _frame) -> list[TrackedPerson]:
        if self._idx < len(self._frame_people):
            people = self._frame_people[self._idx]
        else:
            people = []
        self._idx += 1
        return people


class _FailingTracker(_ScriptedTracker):
    def track_frame(self, _frame) -> list[TrackedPerson]:
        raise RuntimeError("mock detector failure")


def _build_use_cases(tmp_path: Path, tracker):
    cfg = AppConfig(runtime_dir=tmp_path / "runtime")
    store = JobStore(runtime_dir=cfg.runtime_dir, ttl_seconds=cfg.job_ttl_seconds)
    validator = OpenCVVideoValidator(cfg)
    renderer = OpenCVFrameRenderer()
    encoder = FFmpegVideoEncoder()
    upload_uc = UploadVideoUseCase(store, validator, cfg)
    process_uc = ProcessVideoUseCase(store, tracker, renderer, encoder, cfg)
    reset_uc = ResetJobUseCase(store)
    return store, upload_uc, process_uc, reset_uc


def _person_at_feet(track_id: int, cx: float, feet_y: float) -> TrackedPerson:
    return TrackedPerson(
        track_id=track_id,
        bbox=BoundingBox(cx - 20, feet_y - 60, cx + 20, feet_y),
        confidence=0.9,
    )


def test_upload_process_timeline_and_reset_end_to_end(tmp_path: Path):
    # Horizontal line at y=160 (width=320, height=320). Side A is y<160, Side B is y>160.
    # Person 1 walks A->B (IN), stays briefly past cooldown, then walks B->A (OUT).
    ys = [
        80, 95, 110, 140, 160, 185, 205, 220,       # frames 0..7 -> IN confirmed around frame 6
        230, 230, 230, 230, 230, 230, 230, 230,     # frames 8..15 -> pause past cooldown
        200, 175, 155, 130, 110, 95,                # frames 16..21 -> OUT confirmed around frame 20
    ]
    scripted = [[_person_at_feet(track_id=1, cx=160, feet_y=y)] for y in ys]
    tracker = _ScriptedTracker(scripted)
    store, upload_uc, process_uc, reset_uc = _build_use_cases(tmp_path, tracker)

    src_mp4 = create_synthetic_mp4(tmp_path / "src.mp4", width=320, height=320, fps=10.0, frame_count=len(ys))
    with src_mp4.open("rb") as fh:
        upload_res = upload_uc.execute("sample.mp4", fh)

    assert upload_res.metadata.width == 320
    assert upload_res.default_margin_px == 10
    job = store.get_job(upload_res.job_id)
    assert job.preview_path.exists()

    cmd = ProcessVideoCommand(
        job_id=upload_res.job_id,
        x1=40.0,
        y1=160.0,
        x2=280.0,
        y2=160.0,
        entry_direction="A_TO_B",
        anchor_mode="bottom_center",
    )
    progress_updates: list[float] = []
    result = process_uc.execute(cmd, progress_callback=lambda pct, _stage: progress_updates.append(pct))

    # Counts, timeline sync, and events
    assert (result.total_in, result.total_out, result.net) == (1, 1, 0)
    assert [e.direction for e in result.events] == ["IN", "OUT"]
    assert result.timeline[0].total_in == 0 and result.timeline[0].total_out == 0
    assert result.timeline[-1].total_in == 1 and result.timeline[-1].total_out == 1
    assert any(p.total_in == 1 and p.total_out == 0 for p in result.timeline)
    assert result.environment.tracker_name == "ByteTrack"
    assert result.environment.memory_total_gb is not None
    assert progress_updates and max(progress_updates) >= 92.0

    # Tracker configured & always reset after job; raw temp MP4 cleaned up; final MP4 playable
    assert tracker.configured_fps == [10.0]
    assert tracker.reset_count == 1
    assert job.output_path.exists() and job.output_path.stat().st_size > 0
    assert not job.output_path.with_name(f"{job.output_path.stem}_raw.mp4").exists()

    cap = cv2.VideoCapture(str(job.output_path))
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame is not None
    finally:
        cap.release()

    # Reset removes state and temp directory completely
    job_dir = job.job_dir
    assert reset_uc.execute(upload_res.job_id) is True
    assert not job_dir.exists()
    with pytest.raises(JobNotFoundError):
        store.get_job(upload_res.job_id)


def test_upload_rejects_invalid_stream_and_cleans_temp_dir(tmp_path: Path):
    tracker = _ScriptedTracker([])
    store, upload_uc, _process_uc, _reset_uc = _build_use_cases(tmp_path, tracker)

    with pytest.raises(VideoValidationError, match="Only .mp4"):
        upload_uc.execute("bad.txt", io.BytesIO(b"hello"))

    with pytest.raises(VideoValidationError, match="empty"):
        upload_uc.execute("empty.mp4", io.BytesIO(b""))

    with pytest.raises(VideoValidationError, match="Could not open"):
        upload_uc.execute("fake.mp4", io.BytesIO(b"not a valid mp4"))

    # No leftover temp folders inside runtime/
    assert list(store.runtime_dir.iterdir()) == []


def test_process_rejects_out_of_bounds_line_and_handles_tracker_failure(tmp_path: Path):
    tracker = _FailingTracker([])
    store, upload_uc, process_uc, _reset_uc = _build_use_cases(tmp_path, tracker)

    src_mp4 = create_synthetic_mp4(tmp_path / "src.mp4", width=320, height=240, fps=10.0, frame_count=10)
    with src_mp4.open("rb") as fh:
        upload_res = upload_uc.execute("src.mp4", fh)

    bad_cmd = ProcessVideoCommand(job_id=upload_res.job_id, x1=0, y1=120, x2=999, y2=120)
    with pytest.raises(InvalidLineConfigError, match="outside video bounds"):
        process_uc.execute(bad_cmd)

    valid_cmd = ProcessVideoCommand(job_id=upload_res.job_id, x1=20, y1=120, x2=300, y2=120)
    with pytest.raises(RuntimeError, match="mock detector failure"):
        process_uc.execute(valid_cmd)

    job = store.get_job(upload_res.job_id)
    assert job.state == "failed"
    assert "mock detector failure" in (job.error or "")
    assert tracker.reset_count == 1
    assert not job.output_path.exists()
    assert not job.output_path.with_name(f"{job.output_path.stem}_raw.mp4").exists()


def test_upload_sanitizes_client_filename_to_basename(tmp_path: Path):
    tracker = _ScriptedTracker([])
    store, upload_uc, _process_uc, _reset_uc = _build_use_cases(tmp_path, tracker)

    src_mp4 = create_synthetic_mp4(tmp_path / "src.mp4", width=320, height=240, fps=10.0, frame_count=10)
    with src_mp4.open("rb") as fh:
        res = upload_uc.execute("../../secret/folder/clip.mp4", fh)

    assert res.filename == "clip.mp4"
    assert store.get_job(res.job_id).filename == "clip.mp4"


def test_process_enforces_strict_decoder_side_15s_duration_guard(tmp_path: Path):
    # Simulate a malformed header that passed upload validation claiming 14.0s
    # while the actual decoded stream has 151 frames at 10 fps (15.1s).
    tracker = _ScriptedTracker([])
    store, upload_uc, process_uc, _reset_uc = _build_use_cases(tmp_path, tracker)

    valid_mp4 = create_synthetic_mp4(tmp_path / "ok.mp4", width=320, height=240, fps=10.0, frame_count=10)
    with valid_mp4.open("rb") as fh:
        res = upload_uc.execute("ok.mp4", fh)

    job = store.get_job(res.job_id)
    # Replace input file with 15.1s stream to simulate header/stream mismatch.
    create_synthetic_mp4(job.input_path, width=320, height=240, fps=10.0, frame_count=151)

    cmd = ProcessVideoCommand(job_id=res.job_id, x1=20, y1=120, x2=300, y2=120)
    with pytest.raises(RuntimeError, match="15.0 seconds"):
        process_uc.execute(cmd)

    updated = store.get_job(res.job_id)
    assert updated.state == "failed"
    assert tracker.reset_count == 1
    assert not updated.output_path.exists()
