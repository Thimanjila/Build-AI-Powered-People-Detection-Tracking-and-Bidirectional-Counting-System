"""Real end-to-end integration tests using actual pretrained YOLO11n + ByteTrack.

Unlike the unit/API tests, these tests do NOT mock the detector or tracker:
they load the real `yolo11n.pt` weights on CPU and run the full FastAPI,
OpenCV, ByteTrack, LineCrossingCounter, FFmpeg H.264, Range-streaming, and
job-isolation pipeline.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.infrastructure.config import PROJECT_ROOT, AppConfig
from app.infrastructure.detection.yolo_model import YoloModelProvider
from app.infrastructure.tracking.ultralytics_tracker import UltralyticsByteTrackTracker
from app.infrastructure.video.ffmpeg_encoder import resolve_ffmpeg_binary
from app.main import create_app
from tests.test_video_infrastructure import create_synthetic_mp4

MODEL_PATH = PROJECT_ROOT / "yolo11n.pt"
pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="Pretrained yolo11n.pt weights not present locally.",
)


def _wait_for_job(client: TestClient, job_id: str, timeout_sec: float = 90.0) -> dict:
    deadline = time.time() + timeout_sec
    last_payload: dict = {}
    while time.time() < deadline:
        resp = client.get(f"/api/status/{job_id}")
        assert resp.status_code == 200
        last_payload = resp.json()
        if last_payload["state"] in ("completed", "failed"):
            return last_payload
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_sec}s: {last_payload}")


def test_real_yolo11n_bytetrack_single_frame_inference():
    provider = YoloModelProvider(str(MODEL_PATH))
    tracker = UltralyticsByteTrackTracker(provider, conf_threshold=0.35, imgsz=640, device="cpu")
    buffer_frames = tracker.configure_for_video(fps=30.0)
    assert buffer_frames == 45

    sample_frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    people = tracker.track_frame(sample_frame)
    assert isinstance(people, list)

    # Second frame must reuse tracker with persist=True cleanly.
    people_next = tracker.track_frame(sample_frame)
    assert isinstance(people_next, list)

    tracker.reset()
    assert tracker._is_first_frame is True


def test_real_app_end_to_end_two_uploads_isolation_and_h264_output(tmp_path: Path):
    cfg = AppConfig(runtime_dir=tmp_path / "runtime", yolo_model_name=str(MODEL_PATH))
    app = create_app(cfg=cfg)  # Real YOLO11n + ByteTrack + FFmpeg (NO mocks!)

    clip_1 = create_synthetic_mp4(tmp_path / "clip1_10fps.mp4", width=640, height=360, fps=10.0, frame_count=15)
    clip_2 = create_synthetic_mp4(tmp_path / "clip2_20fps.mp4", width=640, height=360, fps=20.0, frame_count=20)

    with TestClient(app) as client:
        # --- Job 1: 10 FPS ---
        with clip_1.open("rb") as fh:
            up1 = client.post("/api/upload", files={"file": ("clip1.mp4", fh, "video/mp4")})
        assert up1.status_code == 200
        job1_id = up1.json()["job_id"]

        proc1 = client.post(
            "/api/process",
            json={
                "job_id": job1_id,
                "x1": 60,
                "y1": 180,
                "x2": 580,
                "y2": 180,
                "entry_direction": "A_TO_B",
                "anchor_mode": "bottom_center",
            },
        )
        assert proc1.status_code == 200

        st1 = _wait_for_job(client, job1_id)
        assert st1["state"] == "completed", st1
        res1 = st1["result"]
        assert res1["video"]["frames_processed"] == 15 if "frames_processed" in res1["video"] else res1["metrics"]["frames_processed"] == 15
        assert res1["environment"]["model_name"].endswith("yolo11n.pt")
        assert res1["environment"]["tracker_name"] == "ByteTrack"
        assert res1["environment"]["track_buffer_frames"] == 20  # clamp(round(1.5 * 10), 20, 90)
        assert res1["metrics"]["elapsed_sec"] > 0
        assert res1["timeline"][0]["time"] == 0.0
        assert res1["timeline"][-1]["time"] == pytest.approx(1.5, abs=0.05)

        # Verify actual playable H.264 MP4 + HTTP Range support (206 Partial Content)
        vid1_full = client.get(st1["video_url"])
        assert vid1_full.status_code == 200
        assert vid1_full.headers["content-type"] == "video/mp4"
        vid1_range = client.get(st1["video_url"], headers={"Range": "bytes=0-1023"})
        assert vid1_range.status_code == 206

        # Inspect output codec & pixel format using ffmpeg -i
        out1_path = cfg.runtime_dir / job1_id / "output.mp4"
        assert out1_path.exists()
        probe = subprocess.run(
            [resolve_ffmpeg_binary(), "-i", str(out1_path)],
            capture_output=True,
            text=True,
        )
        probe_text = probe.stderr.lower()
        assert "h264" in probe_text
        assert "yuv420p" in probe_text

        cap = cv2.VideoCapture(str(out1_path))
        try:
            assert cap.isOpened()
            ok, frame = cap.read()
            assert ok and frame is not None and frame.shape[:2] == (360, 640)
        finally:
            cap.release()

        # --- Job 2: 20 FPS with previous_job_id verifies cleanup & fresh tracker ---
        with clip_2.open("rb") as fh:
            up2 = client.post(
                "/api/upload",
                files={"file": ("clip2.mp4", fh, "video/mp4")},
                data={"previous_job_id": job1_id},
            )
        assert up2.status_code == 200
        job2_id = up2.json()["job_id"]
        assert client.get(f"/api/status/{job1_id}").status_code == 404
        assert not (cfg.runtime_dir / job1_id).exists()

        proc2 = client.post(
            "/api/process",
            json={
                "job_id": job2_id,
                "x1": 60,
                "y1": 180,
                "x2": 580,
                "y2": 180,
                "entry_direction": "B_TO_A",
            },
        )
        assert proc2.status_code == 200
        st2 = _wait_for_job(client, job2_id)
        assert st2["state"] == "completed", st2
        res2 = st2["result"]
        assert res2["metrics"]["frames_processed"] == 20
        assert res2["environment"]["track_buffer_frames"] == 30  # round(1.5 * 20)
        assert res2["line"]["entry_direction"] == "B_TO_A"

        # Explicit reset cleans up job 2
        rst = client.post(f"/api/reset/{job2_id}")
        assert rst.status_code == 200 and rst.json()["deleted"] is True
        assert not (cfg.runtime_dir / job2_id).exists()
