"""Thread-safe in-memory job storage with safe temporary-file cleanup.

No database is required for this assessment: each uploaded video gets an
isolated UUID directory under `runtime_dir`, tracked in memory and purged
on reset or after TTL expiration.
"""

from __future__ import annotations

import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.domain.entities.models import ProcessingResult, VideoMetadata

JobState = Literal["uploaded", "processing", "completed", "failed"]
_UUID_HEX_PATTERN = re.compile(r"^[0-9a-f]{32}$")


@dataclass
class JobRecord:
    """Mutable session record for a single uploaded video."""

    job_id: str
    filename: str
    job_dir: Path
    input_path: Path
    preview_path: Path
    output_path: Path
    metadata: VideoMetadata
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    state: JobState = "uploaded"
    progress: float = 0.0
    stage: str = "Ready to process"
    error: str | None = None
    result: ProcessingResult | None = None


class JobNotFoundError(KeyError):
    """Raised when a job ID does not exist or has expired."""


class JobBusyError(RuntimeError):
    """Raised when trying to modify or delete a job that is actively processing."""


class JobStore:
    """Thread-safe registry for job metadata and isolated temporary directories."""

    def __init__(self, runtime_dir: Path, ttl_seconds: int = 1800) -> None:
        self.runtime_dir = runtime_dir.resolve()
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

    def create_job_paths(self) -> tuple[str, Path, Path, Path, Path]:
        """Allocate a fresh UUID job ID and isolated paths inside runtime_dir."""
        job_id = uuid.uuid4().hex
        job_dir = (self.runtime_dir / job_id).resolve()
        if job_dir.parent != self.runtime_dir:
            raise ValueError("Invalid job directory path.")
        job_dir.mkdir(parents=True, exist_ok=True)
        return (
            job_id,
            job_dir,
            job_dir / "input.mp4",
            job_dir / "preview.jpg",
            job_dir / "output.mp4",
        )

    def save_job(self, record: JobRecord) -> JobRecord:
        with self._lock:
            self._jobs[record.job_id] = record
        return record

    def get_job(self, job_id: str) -> JobRecord:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{job_id}' not found or expired.")
        return job

    def update_job(self, job_id: str, **fields: Any) -> JobRecord:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' not found or expired.")
            for key, value in fields.items():
                if not hasattr(job, key):
                    raise AttributeError(f"JobRecord has no field '{key}'.")
                setattr(job, key, value)
            job.updated_at = time.time()
            return job

    def delete_job(self, job_id: str, force: bool = False) -> bool:
        """Remove job state and delete its temp directory.

        Returns True if the job existed and was removed, False if already absent.
        Raises JobBusyError if the job is processing and force is False.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.state == "processing" and not force:
                raise JobBusyError("Cannot reset a job while processing is in progress.")
            self._jobs.pop(job_id, None)
            target_dir = job.job_dir

        self.remove_directory(target_dir)
        return True

    def cleanup_expired(self, now: float | None = None) -> int:
        """Delete non-processing jobs older than ttl_seconds; return count removed."""
        current = now if now is not None else time.time()
        expired_dirs: list[Path] = []
        with self._lock:
            for job_id, job in list(self._jobs.items()):
                if job.state != "processing" and (current - job.updated_at) > self.ttl_seconds:
                    expired_dirs.append(job.job_dir)
                    self._jobs.pop(job_id, None)

        for directory in expired_dirs:
            self.remove_directory(directory)
        return len(expired_dirs)

    def cleanup_stale_directories(
        self,
        now: float | None = None,
        max_age_seconds: int | None = None,
    ) -> int:
        """Safely remove orphaned UUID job folders left on disk (e.g. after restart).

        Only deletes subdirectories whose name is a 32-char lowercase hex UUID,
        that are NOT registered in memory, and whose mtime exceeds `max_age_seconds`.
        Pass `max_age_seconds=0` on server startup to remove all orphaned UUID folders.
        """
        current = now if now is not None else time.time()
        age_limit = self.ttl_seconds if max_age_seconds is None else max_age_seconds
        with self._lock:
            active_names = set(self._jobs.keys())

        orphan_dirs: list[Path] = []
        if not self.runtime_dir.exists():
            return 0

        for entry in self.runtime_dir.iterdir():
            if not entry.is_dir() or not _UUID_HEX_PATTERN.match(entry.name):
                continue
            if entry.name in active_names:
                continue
            try:
                age = current - entry.stat().st_mtime
            except OSError:
                continue
            if age >= age_limit:
                orphan_dirs.append(entry)

        for directory in orphan_dirs:
            self.remove_directory(directory)
        return len(orphan_dirs)

    def remove_directory(self, path: Path) -> None:
        """Safely delete a temporary job directory inside runtime_dir."""
        try:
            resolved = path.resolve()
        except OSError:
            return
        if resolved == self.runtime_dir or self.runtime_dir not in resolved.parents:
            return
        if resolved.exists():
            shutil.rmtree(resolved, ignore_errors=True)
