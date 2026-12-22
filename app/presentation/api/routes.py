"""Thin FastAPI route handlers delegating business logic to application use cases."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from app.application.dto.schemas import ProcessVideoCommand
from app.application.use_cases.process_video import (
    InvalidLineConfigError,
    ProcessVideoUseCase,
)
from app.application.use_cases.reset_job import ResetJobUseCase
from app.application.use_cases.upload_video import UploadVideoUseCase
from app.infrastructure.config import AppConfig
from app.infrastructure.storage.job_store import JobBusyError, JobNotFoundError, JobStore
from app.infrastructure.video.validator import VideoValidationError
from app.presentation.api.models import (
    HealthResponse,
    JobStartedResponse,
    JobStatusResponse,
    ProcessLineRequest,
    ResetResponse,
)


def _run_background_process(use_case: ProcessVideoUseCase, cmd: ProcessVideoCommand) -> None:
    """Invoke ProcessVideoUseCase safely in a background task.

    Errors are already captured on the JobRecord by ProcessVideoUseCase.execute(),
    so we swallow them here to avoid noisy unhandled-task tracebacks.
    """
    try:
        use_case.execute(cmd)
    except Exception:
        return


def _serialize_result(result: Any) -> dict[str, Any]:
    """Convert ProcessingResult dataclass graph to JSON-serializable dict."""
    raw = asdict(result)
    return {
        "total_in": raw["total_in"],
        "total_out": raw["total_out"],
        "net": raw["net"],
        "timeline": [
            {
                "frame": pt["frame_idx"],
                "time": pt["timestamp_sec"],
                "in": pt["total_in"],
                "out": pt["total_out"],
            }
            for pt in raw["timeline"]
        ],
        "events": raw["events"],
        "video": raw["video"],
        "metrics": raw["metrics"],
        "environment": raw["environment"],
        "line": {
            "x1": raw["line_x1"],
            "y1": raw["line_y1"],
            "x2": raw["line_x2"],
            "y2": raw["line_y2"],
            "entry_direction": raw["entry_direction"],
        },
    }


def create_router(
    cfg: AppConfig,
    job_store: JobStore,
    upload_uc: UploadVideoUseCase,
    process_uc: ProcessVideoUseCase,
    reset_uc: ResetJobUseCase,
) -> APIRouter:
    """Build APIRouter bound to the application's wired use cases."""
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model=cfg.yolo_model_name,
            max_file_size_mb=cfg.max_file_size_mb,
            max_duration_sec=cfg.max_video_duration_sec,
            max_resolution=f"{cfg.max_landscape_width}x{cfg.max_landscape_height}",
        )

    @router.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = cfg.static_dir / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Frontend template is missing.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @router.post("/api/upload")
    def upload_video(
        file: UploadFile = File(...),
        previous_job_id: str | None = Form(default=None),
    ) -> dict[str, Any]:
        # Reset any idle prior job so a fresh upload always starts clean.
        if previous_job_id:
            try:
                reset_uc.execute(previous_job_id)
            except JobBusyError:
                raise HTTPException(
                    status_code=409,
                    detail="Previous video is still processing. Wait for it to finish before uploading another.",
                )

        try:
            uploaded = upload_uc.execute(file.filename, file.file)
        except VideoValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Unexpected error while validating uploaded video: {exc}",
            ) from exc
        finally:
            file.file.close()

        return {
            "job_id": uploaded.job_id,
            "filename": uploaded.filename,
            "metadata": asdict(uploaded.metadata),
            "preview_url": f"/api/preview/{uploaded.job_id}",
            "default_margin_px": uploaded.default_margin_px,
            "default_line": asdict(uploaded.default_line),
        }

    @router.get("/api/preview/{job_id}")
    def get_preview(job_id: str) -> FileResponse:
        try:
            job = job_store.get_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not job.preview_path.exists():
            raise HTTPException(status_code=404, detail="Preview image not available.")
        return FileResponse(job.preview_path, media_type="image/jpeg")

    @router.post("/api/process", response_model=JobStartedResponse)
    def start_processing(
        payload: ProcessLineRequest,
        background_tasks: BackgroundTasks,
    ) -> JobStartedResponse:
        cmd = ProcessVideoCommand(
            job_id=payload.job_id,
            x1=payload.x1,
            y1=payload.y1,
            x2=payload.x2,
            y2=payload.y2,
            entry_direction=payload.entry_direction,
            anchor_mode=payload.anchor_mode,
        )
        try:
            process_uc.mark_processing(cmd)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidLineConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        background_tasks.add_task(_run_background_process, process_uc, cmd)
        return JobStartedResponse(job_id=cmd.job_id, state="processing")

    @router.get("/api/status/{job_id}", response_model=JobStatusResponse)
    def get_status(job_id: str) -> JobStatusResponse:
        try:
            job = job_store.get_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        result_payload = None
        video_url = None
        if job.state == "completed" and job.result is not None:
            result_payload = _serialize_result(job.result)
            video_url = f"/api/video/{job.job_id}?t={int(job.updated_at)}"

        return JobStatusResponse(
            job_id=job.job_id,
            state=job.state,
            progress=job.progress,
            stage=job.stage,
            error=job.error,
            result=result_payload,
            video_url=video_url,
        )

    @router.get("/api/video/{job_id}")
    def get_video(job_id: str) -> FileResponse:
        try:
            job = job_store.get_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if job.state != "completed" or not job.output_path.exists():
            raise HTTPException(status_code=404, detail="Annotated video is not ready yet.")
        return FileResponse(
            job.output_path,
            media_type="video/mp4",
            filename="annotated_output.mp4",
        )

    @router.post("/api/reset/{job_id}", response_model=ResetResponse)
    def reset_job(job_id: str) -> ResetResponse:
        try:
            deleted = reset_uc.execute(job_id)
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return ResetResponse(status="reset", deleted=deleted)

    return router
