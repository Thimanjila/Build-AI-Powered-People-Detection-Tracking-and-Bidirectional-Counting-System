"""Unit tests for YOLO11 model provider and ByteTrack tracker adapter (mocked)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from app.domain.entities.geometry import BoundingBox
from app.domain.entities.models import TrackedPerson
from app.infrastructure.detection.yolo_model import (
    PERSON_CLASS_ID,
    DetectorLoadError,
    YoloModelProvider,
)
from app.infrastructure.tracking.ultralytics_tracker import (
    TrackingError,
    UltralyticsByteTrackTracker,
    compute_track_buffer_frames,
)


class _FakeTensor:
    """Minimal stand-in for a torch.Tensor supporting detach().cpu().tolist()."""

    def __init__(self, data):
        self._data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self._data


def _make_results(xyxy, ids, confs=None, classes=None):
    boxes = SimpleNamespace(
        xyxy=_FakeTensor(xyxy) if xyxy is not None else None,
        id=_FakeTensor(ids) if ids is not None else None,
        conf=_FakeTensor(confs) if confs is not None else None,
        cls=_FakeTensor(classes) if classes is not None else None,
    )
    return [SimpleNamespace(boxes=boxes)]


def _make_mock_provider(fake_model):
    provider = YoloModelProvider("yolo11n.pt")
    provider._model = fake_model
    return provider


def test_model_provider_validation_and_caching():
    with pytest.raises(ValueError):
        YoloModelProvider("   ")

    fake_model = MagicMock()
    provider = YoloModelProvider("yolo11n.pt")
    provider._model = fake_model
    assert provider.get_model() is fake_model

    provider.clear()
    assert provider._model is None


def test_model_provider_wraps_load_failure(monkeypatch):
    provider = YoloModelProvider("nonexistent_model.pt")

    def _boom(_name):
        raise RuntimeError("weights missing")

    import ultralytics

    monkeypatch.setattr(ultralytics, "YOLO", _boom)
    with pytest.raises(DetectorLoadError, match="nonexistent_model.pt"):
        provider.get_model()


def test_compute_track_buffer_scales_with_fps_and_clamps():
    assert compute_track_buffer_frames(15.0) == 22
    assert compute_track_buffer_frames(30.0) == 45
    assert compute_track_buffer_frames(60.0) == 90
    assert compute_track_buffer_frames(120.0) == 90
    assert compute_track_buffer_frames(5.0) == 20
    assert compute_track_buffer_frames(0.0) == 45
    assert compute_track_buffer_frames(float("nan")) == 45


def test_configure_writes_fps_scaled_yaml_and_cleans_up_on_reset():
    fake_tracker = MagicMock()
    fake_model = MagicMock()
    fake_model.predictor = SimpleNamespace(trackers=[fake_tracker])
    provider = _make_mock_provider(fake_model)
    tracker = UltralyticsByteTrackTracker(provider, track_buffer_seconds=1.5)

    buffer_frames = tracker.configure_for_video(fps=24.0)
    assert buffer_frames == 36
    yaml_path = tracker._job_yaml_path
    assert isinstance(yaml_path, Path) and yaml_path.exists()

    written = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert written["tracker_type"] == "bytetrack"
    assert written["track_buffer"] == 36

    tracker.reset()
    fake_tracker.reset.assert_called()
    assert fake_model.predictor.trackers == []
    assert not yaml_path.exists()


def test_track_frame_uses_person_class_and_isolates_jobs():
    fake_tracker = MagicMock()
    fake_model = MagicMock()
    fake_model.predictor = SimpleNamespace(trackers=[fake_tracker])
    fake_model.track.return_value = _make_results(
        xyxy=[[10.0, 20.0, 110.0, 220.0]],
        ids=[4.0],
        confs=[0.87],
        classes=[PERSON_CLASS_ID],
    )
    provider = _make_mock_provider(fake_model)
    tracker = UltralyticsByteTrackTracker(
        provider,
        conf_threshold=0.40,
        iou_threshold=0.55,
        imgsz=640,
        device="cpu",
    )

    # Job 1: frame 0 must pass persist=False; frame 1 must pass persist=True.
    tracker.configure_for_video(fps=30.0)
    first_out = tracker.track_frame(frame="frame_0")
    second_out = tracker.track_frame(frame="frame_1")

    assert first_out == [
        TrackedPerson(
            track_id=4,
            bbox=BoundingBox(10.0, 20.0, 110.0, 220.0),
            confidence=0.87,
        )
    ]
    assert len(second_out) == 1

    call_0 = fake_model.track.call_args_list[0].kwargs
    call_1 = fake_model.track.call_args_list[1].kwargs
    assert call_0["persist"] is False
    assert call_1["persist"] is True
    assert call_0["classes"] == [PERSON_CLASS_ID]
    assert call_0["conf"] == 0.40
    assert call_0["iou"] == 0.55
    assert call_0["imgsz"] == 640
    assert call_0["device"] == "cpu"

    # Job 2: after configure_for_video/reset, frame 0 MUST pass persist=False again.
    tracker.configure_for_video(fps=15.0)
    tracker.track_frame(frame="job2_frame_0")
    call_2 = fake_model.track.call_args_list[2].kwargs
    assert call_2["persist"] is False
    assert tracker.active_track_buffer == 22

    tracker.reset()


def test_missing_ids_and_empty_results_return_empty_list():
    fake_model = MagicMock()
    tracker = UltralyticsByteTrackTracker(_make_mock_provider(fake_model))

    fake_model.track.return_value = []
    assert tracker.track_frame(frame="f1") == []

    fake_model.track.return_value = [SimpleNamespace(boxes=None)]
    assert tracker.track_frame(frame="f2") == []

    fake_model.track.return_value = _make_results(
        xyxy=[[10, 20, 50, 100]],
        ids=None,
        confs=[0.9],
        classes=[0],
    )
    assert tracker.track_frame(frame="f3") == []


def test_skips_non_person_and_invalid_boxes():
    fake_model = MagicMock()
    fake_model.track.return_value = _make_results(
        xyxy=[
            [10, 20, 80, 160],            # valid person
            [20, 30, 90, 120],            # non-person (car = class 2)
            [100, 20, 50, 160],           # inverted x coordinates
            [float("nan"), 10, 50, 100],  # non-finite coordinate
        ],
        ids=[1, 2, 3, 4],
        confs=[0.91, 0.85, 0.77, 0.66],
        classes=[0, 2, 0, 0],
    )
    tracker = UltralyticsByteTrackTracker(_make_mock_provider(fake_model))

    people = tracker.track_frame(frame="f")
    assert len(people) == 1
    assert people[0].track_id == 1


def test_tracking_failure_and_none_frame_raise_clear_errors():
    fake_model = MagicMock()
    fake_model.track.side_effect = RuntimeError("inference boom")
    tracker = UltralyticsByteTrackTracker(_make_mock_provider(fake_model))

    with pytest.raises(ValueError, match="None"):
        tracker.track_frame(frame=None)

    with pytest.raises(TrackingError, match="inference boom"):
        tracker.track_frame(frame="f")

    # Failure on first frame must keep _is_first_frame=True for clean retry.
    assert tracker._is_first_frame is True


def test_invalid_tracker_thresholds_rejected():
    provider = YoloModelProvider("yolo11n.pt")
    with pytest.raises(ValueError):
        UltralyticsByteTrackTracker(provider, conf_threshold=0.0)
    with pytest.raises(ValueError):
        UltralyticsByteTrackTracker(provider, iou_threshold=1.5)
    with pytest.raises(ValueError):
        UltralyticsByteTrackTracker(provider, imgsz=0)
