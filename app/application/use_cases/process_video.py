"""Use case: orchestrate tracking, counting, annotation, encoding, and timeline output."""

from __future__ import annotations

import os
import platform
import threading
import time
from typing import Callable

import psutil

from app.application.dto.schemas import ProcessVideoCommand
from app.domain.entities.geometry import (
    CrossingLine,
    Point,
    auto_dead_zone_px,
)
from app.domain.entities.models import (
    EnvironmentInfo,
    ProcessingMetrics,
    ProcessingResult,
    TimelinePoint,
    VideoMetadata,
)
from app.domain.interfaces.ports import PersonTracker, VideoEncoder
from app.domain.services.line_counter import LineCrossingCounter
from app.infrastructure.config import AppConfig
from app.infrastructure.storage.job_store import JobBusyError, JobStore
from app.infrastructure.video.opencv_renderer import COLOR_IN, COLOR_OUT, OpenCVFrameRenderer
from app.infrastructure.video.video_io import RawVideoWriter, iter_video_frames, read_video_info

ProgressCallback = Callable[[float, str], None]


class InvalidLineConfigError(ValueError):
    """Raised when counting line coordinates are invalid or outside frame bounds."""


class ProcessVideoUseCase:
    """Runs the complete detection, tracking, counting, and encoding workflow for a job.

    Serializes tracker access with a lock so concurrent requests never share
    ByteTrack state or overwhelm free CPU hosting memory.
    """

    def __init__(
        self,
        job_store: JobStore,
        tracker: PersonTracker,
        renderer: OpenCVFrameRenderer,
        encoder: VideoEncoder,
        cfg: AppConfig,
    ) -> None:
        self._job_store = job_store
        self._tracker = tracker
        self._renderer = renderer
        self._encoder = encoder
        self._cfg = cfg
        self._inference_lock = threading.Lock()

    def validate_command(self, cmd: ProcessVideoCommand, metadata: VideoMetadata) -> CrossingLine:
        """Validate line endpoints and direction before starting background work."""
        if cmd.entry_direction not in ("A_TO_B", "B_TO_A"):
            raise InvalidLineConfigError(f"Unsupported entry direction: {cmd.entry_direction}")
        if cmd.anchor_mode not in ("bottom_center", "center"):
            raise InvalidLineConfigError(f"Unsupported anchor mode: {cmd.anchor_mode}")

        for label, x, y in (("P1", cmd.x1, cmd.y1), ("P2", cmd.x2, cmd.y2)):
            if not (0.0 <= x <= metadata.width and 0.0 <= y <= metadata.height):
                raise InvalidLineConfigError(
                    f"{label} ({x:.0f}, {y:.0f}) is outside video bounds "
                    f"({metadata.width}x{metadata.height})."
                )

        try:
            line = CrossingLine(
                p1=Point(cmd.x1, cmd.y1),
                p2=Point(cmd.x2, cmd.y2),
                segment_pad_ratio=self._cfg.segment_pad_ratio,
            )
        except ValueError as exc:
            raise InvalidLineConfigError(str(exc)) from exc

        if line.length < 10.0:
            raise InvalidLineConfigError(
                "Counting line is too short. Place endpoints at least 10 pixels apart."
            )
        return line

    def mark_processing(self, cmd: ProcessVideoCommand) -> CrossingLine:
        """Validate command and transition job into 'processing' state."""
        job = self._job_store.get_job(cmd.job_id)
        if job.state == "processing":
            raise JobBusyError("This video is already being processed.")

        line = self.validate_command(cmd, job.metadata)
        if job.output_path.exists():
            job.output_path.unlink(missing_ok=True)

        self._job_store.update_job(
            cmd.job_id,
            state="processing",
            progress=1.0,
            stage="Queued for processing...",
            error=None,
            result=None,
        )
        return line

    def execute(
        self,
        cmd: ProcessVideoCommand,
        progress_callback: ProgressCallback | None = None,
    ) -> ProcessingResult:
        """Execute full pipeline for `cmd` and persist state/result on the JobRecord."""
        job = self._job_store.get_job(cmd.job_id)
        line = self.validate_command(cmd, job.metadata)
        raw_output_path = job.output_path.with_name(f"{job.output_path.stem}_raw.mp4")
        start_time = time.perf_counter()

        def report(pct: float, stage: str) -> None:
            clamped = round(max(0.0, min(100.0, pct)), 1)
            self._job_store.update_job(cmd.job_id, progress=clamped, stage=stage)
            if progress_callback is not None:
                progress_callback(clamped, stage)

        try:
            self._job_store.update_job(
                cmd.job_id, state="processing", progress=2.0, stage="Preparing detector...", error=None
            )
            width, height, fps, frame_count_hint = read_video_info(job.input_path)

            margin_px = float(
                auto_dead_zone_px(
                    width,
                    height,
                    ratio=self._cfg.dead_zone_ratio,
                    min_px=self._cfg.dead_zone_min_px,
                    max_px=self._cfg.dead_zone_max_px,
                )
            )
            confirm_frames = max(
                self._cfg.confirm_min_frames,
                round(self._cfg.confirm_seconds * fps),
            )
            cooldown_frames = max(1, round(self._cfg.cooldown_seconds * fps))

            counter = LineCrossingCounter(
                line=line,
                entry_direction=cmd.entry_direction,
                margin_px=margin_px,
                confirm_frames=confirm_frames,
                cooldown_frames=cooldown_frames,
                trail_max_points=self._cfg.trail_max_points,
            )

            timeline: list[TimelinePoint] = [
                TimelinePoint(frame_idx=0, timestamp_sec=0.0, total_in=0, total_out=0)
            ]
            highlight_until: dict[int, tuple[int, tuple[int, int, int]]] = {}
            flash_frames = max(6, round(0.45 * fps))
            frames_processed = 0

            with self._inference_lock:
                track_buffer = self._tracker.configure_for_video(fps=fps)
                try:
                    with RawVideoWriter(raw_output_path, fps=fps, width=width, height=height) as writer:
                        for frame_idx, frame in iter_video_frames(job.input_path):
                            # Strict decoder-side guard in case container metadata under-reports length.
                            if ((frame_idx + 1) / fps) > self._cfg.max_video_duration_sec:
                                raise RuntimeError(
                                    f"Decoded video exceeds the strict maximum duration of "
                                    f"{self._cfg.max_video_duration_sec:.1f} seconds."
                                )
                            timestamp_sec = frame_idx / fps
                            people = self._tracker.track_frame(frame)

                            self._renderer.draw_counting_boundary(
                                frame,
                                line=line,
                                entry_direction=cmd.entry_direction,
                                margin_px=margin_px,
                            )

                            for person in people:
                                anchor = person.bbox.anchor_point(cmd.anchor_mode)
                                event = counter.update(
                                    track_id=person.track_id,
                                    point=anchor,
                                    frame_idx=frame_idx,
                                    timestamp_sec=timestamp_sec,
                                )
                                if event is not None:
                                    flash_color = COLOR_IN if event.direction == "IN" else COLOR_OUT
                                    highlight_until[person.track_id] = (
                                        frame_idx + flash_frames,
                                        flash_color,
                                    )
                                    timeline.append(
                                        TimelinePoint(
                                            frame_idx=frame_idx,
                                            timestamp_sec=round(timestamp_sec, 3),
                                            total_in=counter.total_in,
                                            total_out=counter.total_out,
                                        )
                                    )

                                highlight_color = None
                                flash_info = highlight_until.get(person.track_id)
                                if flash_info is not None:
                                    if frame_idx <= flash_info[0]:
                                        highlight_color = flash_info[1]
                                    else:
                                        highlight_until.pop(person.track_id, None)

                                self._renderer.draw_tracked_person(
                                    frame,
                                    person=person,
                                    anchor=anchor,
                                    trail=counter.get_trail(person.track_id),
                                    highlight_color=highlight_color,
                                )

                            self._renderer.draw_hud(
                                frame,
                                total_in=counter.total_in,
                                total_out=counter.total_out,
                                timestamp_sec=timestamp_sec,
                            )
                            writer.write(frame)
                            frames_processed += 1

                            if frame_count_hint > 0:
                                pct = 5.0 + 83.0 * (frames_processed / frame_count_hint)
                                report(min(88.0, pct), f"Processing frame {frames_processed}/{frame_count_hint}...")
                            elif frames_processed % 10 == 0:
                                report(50.0, f"Processing frame {frames_processed}...")
                finally:
                    # Always clear tracker state even if processing raises midway.
                    self._tracker.reset()

            if frames_processed == 0:
                raise RuntimeError("No frames could be processed from the uploaded video.")

            duration_sec = round(frames_processed / fps, 3)
            if timeline[-1].timestamp_sec < duration_sec:
                timeline.append(
                    TimelinePoint(
                        frame_idx=frames_processed,
                        timestamp_sec=duration_sec,
                        total_in=counter.total_in,
                        total_out=counter.total_out,
                    )
                )

            report(92.0, "Encoding browser-ready H.264 video...")
            self._encoder.encode_h264(raw_output_path, job.output_path)

            elapsed_sec = time.perf_counter() - start_time
            updated_meta = VideoMetadata(
                width=width,
                height=height,
                fps=round(fps, 3),
                frame_count=frames_processed,
                duration_sec=duration_sec,
                file_size_bytes=job.metadata.file_size_bytes,
            )
            result = ProcessingResult(
                total_in=counter.total_in,
                total_out=counter.total_out,
                net=counter.total_in - counter.total_out,
                timeline=timeline,
                events=list(counter.events),
                video=updated_meta,
                metrics=ProcessingMetrics(
                    elapsed_sec=round(elapsed_sec, 2),
                    frames_processed=frames_processed,
                    processing_fps=round(frames_processed / max(elapsed_sec, 1e-6), 2),
                ),
                environment=self._collect_environment_info(
                    anchor_mode=cmd.anchor_mode,
                    margin_px=margin_px,
                    confirm_frames=confirm_frames,
                    cooldown_frames=cooldown_frames,
                    track_buffer_frames=track_buffer,
                ),
                line_x1=round(line.p1.x, 1),
                line_y1=round(line.p1.y, 1),
                line_x2=round(line.p2.x, 1),
                line_y2=round(line.p2.y, 1),
                entry_direction=cmd.entry_direction,
            )

            self._job_store.update_job(
                cmd.job_id,
                state="completed",
                progress=100.0,
                stage="Completed",
                error=None,
                result=result,
            )
            return result
        except Exception as exc:
            if job.output_path.exists():
                job.output_path.unlink(missing_ok=True)
            self._job_store.update_job(
                cmd.job_id,
                state="failed",
                stage="Processing failed",
                error=str(exc),
                result=None,
            )
            raise
        finally:
            if raw_output_path.exists():
                raw_output_path.unlink(missing_ok=True)

    def _collect_environment_info(
        self,
        anchor_mode: str,
        margin_px: float,
        confirm_frames: int,
        cooldown_frames: int,
        track_buffer_frames: int,
    ) -> EnvironmentInfo:
        try:
            mem_gb = round(psutil.virtual_memory().total / (1024**3), 2)
        except Exception:
            mem_gb = None

        return EnvironmentInfo(
            python_version=platform.python_version(),
            platform_name=platform.platform(),
            cpu_count=os.cpu_count(),
            memory_total_gb=mem_gb,
            device=self._cfg.device.upper(),
            model_name=self._cfg.yolo_model_name,
            tracker_name="ByteTrack",
            conf_threshold=self._cfg.detection_conf,
            iou_threshold=self._cfg.detection_iou,
            imgsz=self._cfg.detection_imgsz,
            anchor_mode=anchor_mode,
            dead_zone_px=margin_px,
            confirm_frames=confirm_frames,
            cooldown_frames=cooldown_frames,
            track_buffer_frames=track_buffer_frames,
        )
