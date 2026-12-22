# Webtezza People Counter — Detection, Tracking & Bidirectional Counting

Functional web application built for the **Webtezza AI Developer Intern** technical assessment.

It accepts short MP4 videos, detects people with pretrained **YOLO11n**, tracks movement with **ByteTrack**, counts completed **IN / OUT** crossings using a custom pure-Python state machine, and serves an annotated **H.264 MP4** with timeline-synchronized counts.

## Architecture (Pragmatic Clean Architecture — Modular Monolith)

All dependencies point inward toward `app/domain/`:

```text
presentation (FastAPI + Vanilla HTML/CSS/JS)
     |
     v
application (DTOs + Upload / Process / Reset use cases)
     |
     v
domain (Pure Python: geometry, models, ports, LineCrossingCounter)
     ^
     |
infrastructure (YOLO11n, ByteTrack, OpenCV, FFmpeg, JobStore)
```

```text
webtezza-people-counter/
├── app/
│   ├── domain/
│   │   ├── entities/          # Point, BoundingBox, CrossingLine, TrackedPerson, CrossingEvent, TimelinePoint
│   │   ├── interfaces/        # Minimal Protocol ports: PersonTracker, VideoValidator, VideoEncoder
│   │   └── services/          # LineCrossingCounter (zero ML/OpenCV/FastAPI imports)
│   ├── application/
│   │   ├── dto/               # LineConfigDTO, UploadVideoResult, ProcessVideoCommand, JobStatusDTO
│   │   └── use_cases/         # UploadVideoUseCase, ProcessVideoUseCase, ResetJobUseCase
│   ├── infrastructure/
│   │   ├── config.py         # Env-driven AppConfig (strict 15.0s, 25 MB, 720p limits)
│   │   ├── detection/        # YoloModelProvider (lazy cached pretrained yolo11n.pt)
│   │   ├── tracking/         # UltralyticsByteTrackTracker + bytetrack_config.yaml
│   │   ├── video/            # OpenCVVideoValidator, OpenCVFrameRenderer, video_io, FFmpegVideoEncoder
│   │   └── storage/          # Thread-safe in-memory JobStore + UUID temp folders + TTL/orphan cleanup
│   ├── presentation/
│   │   ├── api/              # Pydantic models + thin FastAPI routes
│   │   └── static/           # Single-page Vanilla HTML/CSS/JS UI (no React/CDN/build step)
│   └── main.py               # Composition root & lifespan startup cleanup
├── tests/                    # Automated unit, API & real YOLO11n integration tests
├── test_videos/              # Local reference footage (GITIGNORED & DOCKERIGNORED)
├── requirements.txt
├── Dockerfile                # Docker deployment (CPU, port 7860)
├── .dockerignore
├── .gitignore
├── PHASE_8_REPORT.md         # Detailed real-world reference video test report
└── README.md
```

## Video Validation Limits

Enforced strictly on upload and re-guarded during decoding against malformed headers:

- **Format:** `.mp4` only
- **File size:** `1 byte` to `25 MB`
- **Duration:** `0.5s` to strictly `15.0s` (no tolerance buffer)
- **Max resolution:** `1280×720` (landscape) or `720×1280` (portrait)
- **Integrity:** Must open cleanly in OpenCV with valid FPS and decodable frames.

## Model, Tracker & Counting Logic

- **Detector:** Pretrained **YOLO11n** (`ultralytics`, `classes=[0]` person only, `conf=0.35`, `iou=0.50`, `imgsz=640`). No custom model training. Weights are downloaded at runtime and never committed to Git.
- **Tracker:** **ByteTrack**, built into Ultralytics. Two-stage association helps recover occluded detections.
- **Per-job isolation:** Passes `persist=False` on frame 0 to force a fresh `BYTETracker` instance with an FPS-scaled `track_buffer = clamp(round(1.5 * fps), 20, 90)`. Calls `reset()` in `finally` after every job.
- **Custom Bidirectional Counter (`app/domain/services/line_counter.py`):**
  1. **Anchor point:** Default `bottom_center` (feet, suited for doorway/angled CCTV); `center` selectable for top-down views.
  2. **Signed distance** from directed line `P1 → P2`: works for horizontal, vertical, and diagonal lines (`d < 0` → Side A, `d > 0` → Side B).
  3. **Hysteresis dead zone (`±margin_px`):** Resolution-scaled (`clamp(round(0.025 * min(w, h)), 10, 35)` → `±18 px` at 720p) to suppress boundary jitter.
  4. **Five rules:** Confirmed starting side required; tracks spawning in the dead zone are ignored. `confirm_frames` (approximately `0.07s`, minimum 2) rejects flickers and turn-backs. Finite line-segment intersection check (5% endpoint pad) catches fast jumps and ignores off-line traffic. Cooldown (`0.60s`) prevents bounce duplicates. No permanent ID lock, allowing repeated IN/OUT crossings by the same ID.
- **Direction (IN / OUT):** Evaluator chooses `A_TO_B` or `B_TO_A`. Both preview canvas and output MP4 draw a green perpendicular **IN** arrow using the same `unit_normal_to_side_b()` calculation.
- **Browser-Compatible Output:** Re-encoded via FFmpeg (`libx264`, `yuv420p`, `-movflags +faststart`). System `ffmpeg` is used first; `imageio-ffmpeg` is used as a local fallback.

## Local Setup & Run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Run automated tests
pytest -v

# Start the web application
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open [http://localhost:8000](http://localhost:8000).

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status and active validation limits |
| `GET` | `/` | Single-page Vanilla HTML/CSS/JS frontend |
| `POST` | `/api/upload` | Validate MP4 (optional `previous_job_id` resets prior idle job); returns metadata, defaults and preview URL |
| `GET` | `/api/preview/{job_id}` | First-frame JPEG preview |
| `POST` | `/api/process` | Validate counting line and direction; start background inference |
| `GET` | `/api/status/{job_id}` | Progress, stage, errors, final counts, timeline JSON and `video_url` |
| `GET` | `/api/video/{job_id}` | Stream annotated H.264 MP4 (supports HTTP `Range` `206` for scrubbing) |
| `POST` | `/api/reset/{job_id}` | Delete session state and temporary files (`409` while actively processing) |

## Docker Deployment (Render)

The application is deployed as a Docker-based Web Service on Render.

- **Platform:** Render
- **Runtime:** Docker
- **Port:** `7860`
- **GitHub Repository:** [Webtezza People Counter](https://github.com/Thimanjila/Build-AI-Powered-People-Detection-Tracking-and-Bidirectional-Counting-System)
- **Hosted Application:** [https://build-ai-powered-people-detection.onrender.com](https://build-ai-powered-people-detection.onrender.com)

### Local Docker Run

Build and run the Docker image locally:

```bash
docker build -t webtezza-people-counter .
docker run --rm -p 7860:7860 webtezza-people-counter
```

Open [http://localhost:7860](http://localhost:7860).

### Render Free Instance Limitation

The application is deployed using Render's Free instance.

- Free instance resources: `512 MB RAM` and `0.1 CPU`.
- YOLO11n video inference requires more memory than the available Free instance limit.
- During video processing, the hosted service may exceed its memory limit and restart.
- Therefore, reliable video processing and the full demonstration should be performed using the local Docker setup.

The hosted URL provides access to the deployed application interface. Local Docker is the recommended environment for processing reference videos and demonstrating the complete functionality.

## Test Summary & Environment

Full details and event logs are documented in [PHASE_8_REPORT.md](PHASE_8_REPORT.md).

- **Automated tests:** `45 passed` (`pytest -v`, including real `yolo11n.pt`, ByteTrack, FFmpeg H.264 and HTTP Range `206` integration tests).
- **Local environment:** `macOS-15.6.1-arm64-arm-64bit`, 10 CPU cores, 16.0 GB RAM, Python `3.11.17`, CPU inference. Approximately `454 MB RSS` was measured during a local 720p test.
- **Real reference footage results:**

### 1. Pedestrian Flow — Bottlenecks

Video: `Pedestrian flow_ bottlenecks.mp4` (`1280×720`, `29.35 FPS`, `10.63s`, `3.09 MB`).

- Full line `(550,440)→(1270,520)`, direction `B_TO_A`: `IN=5, OUT=3, NET=2` (`10.86s`, `28.54 FPS`). Two occlusion-induced false counts occurred near a pillar (`ID 25`, `ID 44`).
- Open right walkway `(760,465)→(1270,520)`, direction `B_TO_A`: `IN=4, OUT=0, NET=4` (`11.23s`, `27.61 FPS`). Four clean crossings were recorded (`ID 2, 3, 21, 40`).

These results use different line placements. The open walkway configuration produced the cleaner result.

### 2. The CCTV People Demo 2

The original `77.4s` video exceeded the 15-second duration limit. A trimmed `12.0s` segment (`32s–44s`) was tested.

- Line `(100,520)→(1100,420)`, direction `B_TO_A`.
- Expected: `IN=4, OUT=0`.
- Actual: `IN=4, OUT=0, NET=4`.
- Processing time: `9.29s` (`32.30 FPS`).

### 3. People Walking Free Stock Footage

The original video (`27.36 MB`, `116.68s`) exceeded the file-size and duration limits. A trimmed `10.0s` segment (`50s–60s`) was tested.

- Line `(100,500)→(1180,500)`, direction `B_TO_A`.
- Actual: `IN=1, OUT=3, NET=-2`.
- Processing time: `9.87s` (`30.39 FPS`).
- The handheld moving camera and crossfade scene cut (`t=8.01s`) affected tracking reliability.

**Performance note:** The reported FPS and memory measurements are local test results, not Render hosting benchmarks.

## Known Limitations

- **Occlusion shifting bounding-box feet (`y2`):** Heavy foreground occlusion across the counting line can shorten a person's bounding box and trigger false crossings. Placing the boundary across an unobstructed walkway reduces this significantly.
- **ID switches on frame skips / overlaps:** Long full occlusions (`> track_buffer`) or CCTV frame freezes/jumps can swap or reset tracking IDs.
- **Static-camera assumption:** ByteTrack performance degrades on handheld moving cameras or scene cuts/crossfades.
- **Occasional background false positives:** Static objects (e.g., street signs) may occasionally be detected as persons, although stationary objects do not generate crossing counts.
- **Single-job serialization:** CPU inference processes one video at a time under a lock to guarantee tracker isolation and predictable memory usage.
- **Hosted Free-instance limitation:** Render Free instance memory (`512 MB`) is insufficient for reliable YOLO11n video inference. The local Docker environment is recommended for video processing.

## Disclosure of AI Tools & External Libraries

- **Libraries & Pretrained Models:** `ultralytics` (pretrained `yolo11n.pt` weights and built-in ByteTrack), `torch` / `torchvision`, `opencv-python-headless`, `numpy`, `lap`, `pyyaml`, `psutil`, `fastapi`, `uvicorn`, `python-multipart`, `imageio-ffmpeg` / `ffmpeg`, `pytest`, `httpx`.
- **AI Coding Assistant:** An AI assistant was used to help scaffold and review the Modular Monolith structure, FastAPI routes, Vanilla HTML/CSS/JS frontend, Docker configuration, automated tests and documentation drafts.
- **Custom Implementation:** The pure-Python bidirectional `LineCrossingCounter` state machine, 2D signed-distance and finite-segment geometry, resolution-scaled hysteresis dead zone, FPS-scaled ByteTrack isolation wrapper, strict 15.0s upload/decoder validation and timeline-synchronized counter UI logic were implemented specifically for this assessment and verified with automated tests and real reference footage.
