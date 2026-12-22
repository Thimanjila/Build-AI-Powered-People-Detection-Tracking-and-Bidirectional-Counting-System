"""Ultralytics YOLO11 + ByteTrack adapter implementing domain PersonTracker port.

Verified against Ultralytics 8.4.251:
- `YOLO.track(source=..., stream=False, persist=bool, **kwargs) -> list[Results]`
- In `on_predict_start`, passing `persist=True` when `predictor.trackers` is
  already populated returns early and reuses the old tracker state & config.
- Therefore, this adapter passes `persist=False` on the FIRST frame of each
  video job (forcing a fresh BYTETracker instance with the job's FPS-scaled
  YAML) and `persist=True` on subsequent frames of that same job.
- `reset()` also calls `BYTETracker.reset()`, clears `predictor.trackers`, and
  deletes the temporary job-local tracker YAML so state never leaks across jobs.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import yaml

from app.domain.entities.geometry import BoundingBox
from app.domain.entities.models import TrackedPerson
from app.infrastructure.detection.yolo_model import PERSON_CLASS_ID, YoloModelProvider

DEFAULT_TRACKER_TEMPLATE = Path(__file__).resolve().parent / "bytetrack_config.yaml"


class TrackingError(RuntimeError):
    """Raised when YOLO11/ByteTrack fails during frame tracking."""


def compute_track_buffer_frames(
    fps: float,
    buffer_seconds: float = 1.5,
    min_frames: int = 20,
    max_frames: int = 90,
) -> int:
    """Scale ByteTrack's lost-track buffer proportionally to video frame rate."""
    safe_fps = fps if (math.isfinite(fps) and fps > 0.0) else 30.0
    raw = round(buffer_seconds * safe_fps)
    return max(min_frames, min(max_frames, raw))


class UltralyticsByteTrackTracker:
    """Detects and tracks persons (COCO class 0) using YOLO11 + ByteTrack."""

    def __init__(
        self,
        model_provider: YoloModelProvider,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.50,
        imgsz: int = 640,
        device: str = "cpu",
        track_buffer_seconds: float = 1.5,
        tracker_template_path: Path = DEFAULT_TRACKER_TEMPLATE,
    ) -> None:
        if not (0.0 < conf_threshold <= 1.0):
            raise ValueError("conf_threshold must be in (0, 1].")
        if not (0.0 < iou_threshold <= 1.0):
            raise ValueError("iou_threshold must be in (0, 1].")
        if imgsz <= 0:
            raise ValueError("imgsz must be positive.")

        self._model_provider = model_provider
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device
        self.track_buffer_seconds = track_buffer_seconds
        self.tracker_template_path = Path(tracker_template_path)

        self._job_yaml_path: Path | None = None
        self._active_track_buffer: int = 45
        self._is_first_frame: bool = True

    @property
    def active_track_buffer(self) -> int:
        return self._active_track_buffer

    def configure_for_video(self, fps: float) -> int:
        """Reset prior state and create a fresh job-local ByteTrack config for `fps`."""
        self.reset()
        self._active_track_buffer = compute_track_buffer_frames(
            fps=fps,
            buffer_seconds=self.track_buffer_seconds,
        )
        cfg = self._load_template()
        cfg["track_buffer"] = self._active_track_buffer
        self._job_yaml_path = self._write_temp_yaml(cfg)
        self._is_first_frame = True
        return self._active_track_buffer

    def reset(self) -> None:
        """Clear internal ByteTrack state and remove the temporary job config file."""
        model = self._model_provider._model
        if model is not None:
            predictor = getattr(model, "predictor", None)
            if predictor is not None:
                trackers = getattr(predictor, "trackers", None) or []
                for tracker in trackers:
                    if hasattr(tracker, "reset"):
                        tracker.reset()
                if hasattr(predictor, "trackers"):
                    predictor.trackers = []

        self._cleanup_temp_yaml()
        self._is_first_frame = True

    def track_frame(self, frame: Any) -> list[TrackedPerson]:
        """Run YOLO11 person detection + ByteTrack association on a single frame."""
        if frame is None:
            raise ValueError("frame must not be None.")

        tracker_arg = str(self._job_yaml_path or self.tracker_template_path)
        persist = not self._is_first_frame

        try:
            model = self._model_provider.get_model()
            results = model.track(
                source=frame,
                persist=persist,
                tracker=tracker_arg,
                classes=[PERSON_CLASS_ID],
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise TrackingError(f"YOLO11/ByteTrack tracking failed: {exc}") from exc

        # Flip only after a successful first call so a fresh tracker is initialized.
        self._is_first_frame = False
        return self._parse_results(results)

    def _load_template(self) -> dict[str, Any]:
        if not self.tracker_template_path.exists():
            raise FileNotFoundError(
                f"ByteTrack config template not found: {self.tracker_template_path}"
            )
        data = yaml.safe_load(self.tracker_template_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("tracker_type") != "bytetrack":
            raise ValueError("Tracker config template must define tracker_type: bytetrack.")
        return data

    @staticmethod
    def _write_temp_yaml(cfg: dict[str, Any]) -> Path:
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            prefix="bytetrack_job_",
            suffix=".yaml",
            delete=False,
            encoding="utf-8",
        )
        try:
            yaml.safe_dump(cfg, handle, sort_keys=False)
            return Path(handle.name)
        finally:
            handle.close()

    def _cleanup_temp_yaml(self) -> None:
        if self._job_yaml_path is not None:
            self._job_yaml_path.unlink(missing_ok=True)
            self._job_yaml_path = None

    @staticmethod
    def _to_list(value: Any) -> list[Any]:
        """Convert a torch Tensor, numpy array, or Python sequence to a plain list."""
        if value is None:
            return []
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            return list(value.tolist())
        return list(value)

    def _parse_results(self, results: Any) -> list[TrackedPerson]:
        """Convert Ultralytics tracking Results into validated domain TrackedPerson objects."""
        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or getattr(boxes, "id", None) is None:
            return []

        xyxy_rows = self._to_list(boxes.xyxy)
        track_ids = self._to_list(boxes.id)
        conf_list = self._to_list(getattr(boxes, "conf", None))
        cls_list = self._to_list(getattr(boxes, "cls", None))

        tracked: list[TrackedPerson] = []
        for idx, (coords, raw_id) in enumerate(zip(xyxy_rows, track_ids)):
            if raw_id is None or len(coords) != 4:
                continue

            # Extra defensive filter: ignore any non-person class if a mock/model leaks one.
            if idx < len(cls_list) and int(cls_list[idx]) != PERSON_CLASS_ID:
                continue

            x1, y1, x2, y2 = (float(c) for c in coords)
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                continue
            if x2 < x1 or y2 < y1:
                continue

            conf = float(conf_list[idx]) if idx < len(conf_list) else 0.0
            if not math.isfinite(conf):
                conf = 0.0

            tracked.append(
                TrackedPerson(
                    track_id=int(raw_id),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=conf,
                )
            )

        return tracked
