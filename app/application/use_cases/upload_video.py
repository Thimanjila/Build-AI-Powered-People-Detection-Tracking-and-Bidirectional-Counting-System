"""Use case: validate an uploaded MP4 file, extract preview, and create a job."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from app.application.dto.schemas import LineConfigDTO, UploadVideoResult
from app.domain.entities.geometry import auto_dead_zone_px
from app.infrastructure.config import AppConfig
from app.infrastructure.storage.job_store import JobRecord, JobStore
from app.infrastructure.video.validator import OpenCVVideoValidator, VideoValidationError

_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB


class UploadVideoUseCase:
    """Streams an uploaded file safely to disk, validates it, and registers a JobRecord."""

    def __init__(
        self,
        job_store: JobStore,
        validator: OpenCVVideoValidator,
        cfg: AppConfig,
    ) -> None:
        self._job_store = job_store
        self._validator = validator
        self._cfg = cfg

    def execute(self, filename: str | None, stream: BinaryIO) -> UploadVideoResult:
        """Validate extension, size, video integrity, and return job metadata + defaults."""
        self._job_store.cleanup_expired()
        # Check extension upfront before writing anything to disk.
        self._validator.validate_filename_and_size(filename, file_size_bytes=1)

        job_id, job_dir, input_path, preview_path, output_path = (
            self._job_store.create_job_paths()
        )
        try:
            total_bytes = self._write_stream_with_limit(stream, input_path)
            self._validator.validate_filename_and_size(filename, file_size_bytes=total_bytes)
            metadata = self._validator.validate(input_path, preview_path=preview_path)
        except Exception:
            self._job_store.remove_directory(job_dir)
            raise

        safe_filename = Path(filename).name if filename else "upload.mp4"
        record = JobRecord(
            job_id=job_id,
            filename=safe_filename,
            job_dir=job_dir,
            input_path=input_path,
            preview_path=preview_path,
            output_path=output_path,
            metadata=metadata,
        )
        self._job_store.save_job(record)

        default_margin = auto_dead_zone_px(
            metadata.width,
            metadata.height,
            ratio=self._cfg.dead_zone_ratio,
            min_px=self._cfg.dead_zone_min_px,
            max_px=self._cfg.dead_zone_max_px,
        )
        mid_y = round(metadata.height * 0.5)
        pad_x = round(metadata.width * 0.1)
        default_line = LineConfigDTO(
            x1=float(pad_x),
            y1=float(mid_y),
            x2=float(metadata.width - pad_x),
            y2=float(mid_y),
            entry_direction="A_TO_B",
        )

        return UploadVideoResult(
            job_id=job_id,
            filename=record.filename,
            metadata=metadata,
            default_margin_px=default_margin,
            default_line=default_line,
        )

    def _write_stream_with_limit(self, stream: BinaryIO, destination) -> int:
        total_bytes = 0
        with destination.open("wb") as handle:
            while True:
                chunk = stream.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > self._cfg.max_file_size_bytes:
                    raise VideoValidationError(
                        f"File is too large. Maximum allowed size is "
                        f"{self._cfg.max_file_size_mb} MB."
                    )
                handle.write(chunk)
        return total_bytes
