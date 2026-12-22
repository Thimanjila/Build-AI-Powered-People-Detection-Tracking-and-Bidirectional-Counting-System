"""Use case: reset a job session and remove its temporary files."""

from __future__ import annotations

from app.infrastructure.storage.job_store import JobStore


class ResetJobUseCase:
    """Deletes stored job metadata and associated temporary files on reset."""

    def __init__(self, job_store: JobStore) -> None:
        self._job_store = job_store

    def execute(self, job_id: str) -> bool:
        """Reset `job_id`, returning True if deleted or False if already absent."""
        return self._job_store.delete_job(job_id)
