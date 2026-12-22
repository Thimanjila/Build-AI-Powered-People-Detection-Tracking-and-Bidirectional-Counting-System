"""Pretrained YOLO11 model loader and thread-safe cache.

Keeps Ultralytics imports isolated inside the infrastructure layer.
No custom training is performed; pretrained COCO weights (default: yolo11n.pt)
are loaded lazily on first use and reused across jobs (while tracker state is
explicitly isolated per job by UltralyticsByteTrackTracker).
"""

from __future__ import annotations

import threading
from typing import Any

DEFAULT_YOLO_MODEL = "yolo11n.pt"
PERSON_CLASS_ID = 0


class DetectorLoadError(RuntimeError):
    """Raised when the pretrained YOLO model fails to load."""


class YoloModelProvider:
    """Lazy-loading, thread-safe cache for pretrained Ultralytics YOLO models."""

    def __init__(self, model_name: str = DEFAULT_YOLO_MODEL) -> None:
        cleaned = model_name.strip()
        if not cleaned:
            raise ValueError("model_name must be a non-empty string.")
        self.model_name = cleaned
        self._model: Any | None = None
        self._lock = threading.Lock()

    def get_model(self) -> Any:
        """Return the loaded YOLO model instance, loading it lazily if needed."""
        with self._lock:
            if self._model is None:
                try:
                    from ultralytics import YOLO

                    self._model = YOLO(self.model_name)
                except Exception as exc:
                    raise DetectorLoadError(
                        f"Failed to load pretrained YOLO model '{self.model_name}': {exc}"
                    ) from exc
            return self._model

    def clear(self) -> None:
        """Release the cached model reference (useful for tests or cleanup)."""
        with self._lock:
            self._model = None
