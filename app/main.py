"""Composition root wiring infrastructure, application use cases, and FastAPI."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.application.use_cases.process_video import ProcessVideoUseCase
from app.application.use_cases.reset_job import ResetJobUseCase
from app.application.use_cases.upload_video import UploadVideoUseCase
from app.domain.interfaces.ports import PersonTracker, VideoEncoder
from app.infrastructure.config import AppConfig
from app.infrastructure.detection.yolo_model import YoloModelProvider
from app.infrastructure.storage.job_store import JobStore
from app.infrastructure.tracking.ultralytics_tracker import UltralyticsByteTrackTracker
from app.infrastructure.video.ffmpeg_encoder import FFmpegVideoEncoder
from app.infrastructure.video.opencv_renderer import OpenCVFrameRenderer
from app.infrastructure.video.validator import OpenCVVideoValidator
from app.presentation.api.routes import create_router


def _parse_cors_origins() -> list[str]:
    """Read optional comma-separated CORS origins from env (empty = same-origin only)."""
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return []
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(
    cfg: AppConfig | None = None,
    tracker_override: PersonTracker | None = None,
    encoder_override: VideoEncoder | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application instance."""
    settings = cfg or AppConfig()

    # Infrastructure adapters
    job_store = JobStore(runtime_dir=settings.runtime_dir, ttl_seconds=settings.job_ttl_seconds)
    validator = OpenCVVideoValidator(settings)
    renderer = OpenCVFrameRenderer()
    encoder: VideoEncoder = encoder_override or FFmpegVideoEncoder(timeout_sec=120)

    if tracker_override is not None:
        tracker: PersonTracker = tracker_override
    else:
        model_provider = YoloModelProvider(model_name=settings.yolo_model_name)
        tracker = UltralyticsByteTrackTracker(
            model_provider=model_provider,
            conf_threshold=settings.detection_conf,
            iou_threshold=settings.detection_iou,
            imgsz=settings.detection_imgsz,
            device=settings.device,
            track_buffer_seconds=settings.track_buffer_seconds,
        )

    # Application use cases
    upload_uc = UploadVideoUseCase(job_store=job_store, validator=validator, cfg=settings)
    process_uc = ProcessVideoUseCase(
        job_store=job_store,
        tracker=tracker,
        renderer=renderer,
        encoder=encoder,
        cfg=settings,
    )
    reset_uc = ResetJobUseCase(job_store=job_store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Clean orphaned UUID job folders left on disk from prior runs.
        job_store.cleanup_stale_directories(max_age_seconds=0)
        yield

    application = FastAPI(
        title="Webtezza People Counter",
        description="People Detection, Tracking & Bidirectional Counting (YOLO11n + ByteTrack).",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Frontend is served same-origin; enable CORS only when explicitly configured.
    cors_origins = _parse_cors_origins()
    if cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    application.include_router(
        create_router(
            cfg=settings,
            job_store=job_store,
            upload_uc=upload_uc,
            process_uc=process_uc,
            reset_uc=reset_uc,
        )
    )
    return application


app = create_app()
