"""Automated API and frontend contract tests for FastAPI presentation layer."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.domain.entities.geometry import BoundingBox
from app.domain.entities.models import TrackedPerson
from app.infrastructure.config import AppConfig
from app.main import create_app
from tests.test_video_infrastructure import create_synthetic_mp4


class _ApiMockTracker:
    """Deterministic PersonTracker for fast API integration tests."""

    def __init__(self, frame_people: list[list[TrackedPerson]] | None = None) -> None:
        self._frame_people = frame_people or []
        self._idx = 0
        self.reset_calls = 0

    def configure_for_video(self, fps: float) -> int:
        self._idx = 0
        return round(1.5 * fps)

    def reset(self) -> None:
        self.reset_calls += 1
        self._idx = 0

    def track_frame(self, _frame) -> list[TrackedPerson]:
        people = self._frame_people[self._idx] if self._idx < len(self._frame_people) else []
        self._idx += 1
        return people


def _person(track_id: int, cx: float, feet_y: float) -> TrackedPerson:
    return TrackedPerson(
        track_id=track_id,
        bbox=BoundingBox(cx - 20, feet_y - 60, cx + 20, feet_y),
        confidence=0.92,
    )


def _make_client(tmp_path: Path, tracker=None) -> tuple[TestClient, AppConfig]:
    cfg = AppConfig(runtime_dir=tmp_path / "runtime")
    app = create_app(cfg=cfg, tracker_override=tracker or _ApiMockTracker())
    return TestClient(app), cfg


def test_health_and_frontend_html_served(tmp_path: Path):
    client, _cfg = _make_client(tmp_path)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["max_duration_sec"] == 15.0
        assert body["max_file_size_mb"] == 25

        page = client.get("/")
        assert page.status_code == 200
        html = page.text
        for marker in [
            "videoInput",
            "x1Input",
            "directionSelect",
            "liveIn",
            "liveOut",
            "finalIn",
            "finalOut",
            "finalNet",
            "resultVideo",
            "timeupdate",
            "seeked",
            "resetBtn",
        ]:
            assert marker in html


def test_startup_cleanup_removes_orphan_uuid_folders_only(tmp_path: Path):
    runtime_dir = tmp_path / "runtime"
    orphan = runtime_dir / "deadbeefdeadbeefdeadbeefdeadbeef"
    orphan.mkdir(parents=True)
    (orphan / "input.mp4").write_bytes(b"stale")
    keep = runtime_dir / "not_a_uuid"
    keep.mkdir(parents=True)

    client, _cfg = _make_client(tmp_path)
    with client:
        assert client.get("/health").status_code == 200

    assert not orphan.exists()
    assert keep.exists()


def test_upload_validation_errors(tmp_path: Path):
    client, _cfg = _make_client(tmp_path)
    with client:
        # Wrong extension
        r_ext = client.post("/api/upload", files={"file": ("clip.avi", b"1234", "video/x-msvideo")})
        assert r_ext.status_code == 400
        assert "Only .mp4" in r_ext.json()["detail"]

        # Empty file
        r_empty = client.post("/api/upload", files={"file": ("empty.mp4", b"", "video/mp4")})
        assert r_empty.status_code == 400

        # Corrupt MP4
        r_corrupt = client.post("/api/upload", files={"file": ("bad.mp4", b"not-an-mp4", "video/mp4")})
        assert r_corrupt.status_code == 400

        # Strictly over 15.0s
        over15 = create_synthetic_mp4(tmp_path / "over15.mp4", width=320, height=240, fps=10.0, frame_count=151)
        with over15.open("rb") as fh:
            r_long = client.post("/api/upload", files={"file": ("over15.mp4", fh, "video/mp4")})
        assert r_long.status_code == 400
        assert "15.0" in r_long.json()["detail"]


def test_full_upload_process_stream_range_and_reset_flow(tmp_path: Path):
    ys = [80, 95, 115, 145, 165, 185, 205, 225, 235, 235, 235, 235, 235, 235, 200, 175, 150, 125, 100]
    tracker = _ApiMockTracker([[_person(1, 160, y)] for y in ys])
    client, cfg = _make_client(tmp_path, tracker=tracker)
    src = create_synthetic_mp4(tmp_path / "walk.mp4", width=320, height=320, fps=10.0, frame_count=len(ys))

    with client:
        with src.open("rb") as fh:
            up = client.post("/api/upload", files={"file": ("../../path/walk.mp4", fh, "video/mp4")})
        assert up.status_code == 200
        up_data = up.json()
        job_id = up_data["job_id"]
        assert up_data["filename"] == "walk.mp4"

        preview = client.get(up_data["preview_url"])
        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/jpeg"

        # Invalid line config -> 400
        bad_proc = client.post(
            "/api/process",
            json={"job_id": job_id, "x1": 0, "y1": 160, "x2": 999, "y2": 160, "entry_direction": "A_TO_B"},
        )
        assert bad_proc.status_code == 400

        # Valid processing request
        proc = client.post(
            "/api/process",
            json={"job_id": job_id, "x1": 40, "y1": 160, "x2": 280, "y2": 160, "entry_direction": "A_TO_B"},
        )
        assert proc.status_code == 200
        assert proc.json()["state"] == "processing"

        # BackgroundTasks runs before TestClient returns response in Starlette.
        status_data = None
        for _ in range(20):
            st = client.get(f"/api/status/{job_id}")
            assert st.status_code == 200
            status_data = st.json()
            if status_data["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status_data is not None
        assert status_data["state"] == "completed", status_data
        result = status_data["result"]
        assert (result["total_in"], result["total_out"], result["net"]) == (1, 1, 0)
        assert len(result["timeline"]) >= 3
        assert tracker.reset_calls == 1

        # Video streaming with HTTP Range header for browser timeline scrubbing
        video_url = status_data["video_url"]
        vid_full = client.get(video_url)
        assert vid_full.status_code == 200
        assert vid_full.headers["content-type"] == "video/mp4"
        vid_range = client.get(video_url, headers={"Range": "bytes=0-1023"})
        assert vid_range.status_code == 206

        # Uploading a new video with previous_job_id resets the old job cleanly
        with src.open("rb") as fh:
            up2 = client.post(
                "/api/upload",
                files={"file": ("walk2.mp4", fh, "video/mp4")},
                data={"previous_job_id": job_id},
            )
        assert up2.status_code == 200
        job2_id = up2.json()["job_id"]
        assert client.get(f"/api/status/{job_id}").status_code == 404
        assert not (cfg.runtime_dir / job_id).exists()

        # Explicit reset removes second job
        rst = client.post(f"/api/reset/{job2_id}")
        assert rst.status_code == 200
        assert rst.json() == {"status": "reset", "deleted": True}
        assert client.get(f"/api/status/{job2_id}").status_code == 404


def test_cors_disabled_by_default(tmp_path: Path):
    client, _cfg = _make_client(tmp_path)
    with client:
        res = client.get("/health", headers={"Origin": "https://example.com"})
        assert res.status_code == 200
        assert "access-control-allow-origin" not in res.headers
