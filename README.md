# Webtezza People Counter — Detection, Tracking & Bidirectional Counting

Functional web application built for the **Webtezza AI Developer Intern** technical assessment.
It accepts short MP4 videos, detects people with pretrained **YOLO11n**, tracks movement with **ByteTrack**, counts completed **IN / OUT** crossings using a custom pure-Python state machine, and serves an annotated **H.264 MP4** with timeline-synchronized counts.

---

## Architecture (Pragmatic Clean Architecture — Modular Monolith)

All dependencies point inward toward `app/domain/`:

```text
presentation (FastAPI + Vanilla HTML/CSS/JS)
     │
     ▼
application (DTOs + Upload / Process / Reset use cases)
     │
     ▼
domain (Pure Python: geometry, models, ports, LineCrossingCounter)
     ▲
     │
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
│   │   ├── config.py          # Env-driven AppConfig (strict 15.0s, 25 MB, 720p limits)
│   │   ├── detection/         # YoloModelProvider (lazy cached pretrained yolo11n.pt)
│   │   ├── tracking/          # UltralyticsByteTrackTracker + bytetrack_config.yaml
│   │   ├── video/             # OpenCVVideoValidator, OpenCVFrameRenderer, video_io, FFmpegVideoEncoder
│   │   └── storage/           # Thread-safe in-memory JobStore + UUID temp folders + TTL/orphan cleanup
│   ├── presentation/
│   │   ├── api/               # Pydantic models + thin FastAPI routes
│   │   └── static/            # Single-page Vanilla HTML/CSS/JS UI (no React/CDN/build step)
│   └── main.py                # Composition root & lifespan startup cleanup
├── tests/                     # 45 automated unit, API & real YOLO11n integration tests
├── test_videos/               # Local reference footage (GITIGNORED & DOCKERIGNORED)
├── requirements.txt
├── Dockerfile                 # Hugging Face Spaces Docker SDK (CPU, port 7860)
├── .dockerignore
├── .gitignore
├── PHASE_8_REPORT.md          # Detailed real-world reference video test report
└── README.md
```

---

## Video Validation Limits

Enforced strictly on upload (and re-guarded during decoding against malformed headers):
- **Format:** `.mp4` only
- **File size:** `1 byte` to `25 MB`
- **Duration:** `0.5s` to **strictly `15.0s`** (no tolerance buffer)
- **Max resolution:** `1280×720` (landscape) or `720×1280` (portrait)
- **Integrity:** must open cleanly in OpenCV with valid FPS and decodable frames

---

## Model, Tracker & Counting Logic

- **Detector:** Pretrained **`YOLO11n`** (`ultralytics`, `classes=[0]` person only, `conf=0.35`, `iou=0.50`, `imgsz=640`). No custom model training. Weights are downloaded safely at runtime (never committed to Git).
- **Tracker:** **`ByteTrack`** (built into Ultralytics). Two-stage association recovers occluded detections efficiently on CPU.
  - Per-job isolation: passes `persist=False` on frame 0 (forcing a fresh `BYTETracker` instance with an FPS-scaled `track_buffer = clamp(round(1.5 * fps), 20, 90)`) and calls `reset()` in `finally` after every job.
- **Custom Bidirectional Counter (`app/domain/services/line_counter.py`):**
  1. **Anchor point:** default `bottom_center` (feet, suited for doorway/angled CCTV); `center` selectable for top-down views.
  2. **Signed distance** from directed line `P1 → P2`: works identically for horizontal, vertical, and diagonal lines (`d < 0` → Side A, `d > 0` → Side B).
  3. **Hysteresis dead zone (`±margin_px`):** resolution-scaled (`clamp(round(0.025 * min(w, h)), 10, 35)` → `±18 px` at 720p) to suppress boundary jitter.
  4. **Five rules:** confirmed starting side required (tracks spawning in dead zone ignored); `confirm_frames` (`~0.07s`, min 2) rejects flickers & turn-backs; finite line-segment intersection check (5% endpoint pad) catches fast jumps & ignores off-line traffic; cooldown (`0.60s`) prevents bounce duplicates; no permanent ID lock so repeated IN/OUT crossings work for the same ID.
- **Direction (`IN` / `OUT`):** Evaluator chooses `A_TO_B` or `B_TO_A`. Both the preview canvas and output MP4 draw a green perpendicular **`IN`** arrow using the exact same `unit_normal_to_side_b()` math.
- **Browser-Compatible Output:** Re-encoded via FFmpeg (`libx264`, `yuv420p`, `-movflags +faststart`). System `ffmpeg` is used first (Docker); `imageio-ffmpeg` is used as a local fallback.

---

## Local Setup & Run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Run automated test suite (45 tests: domain, tracker, video infra, use cases, API, real YOLO11n)
pytest -v

# Start the web application
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

---

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status and active validation limits |
| `GET` | `/` | Single-page Vanilla HTML/CSS/JS frontend |
| `POST` | `/api/upload` | Validate MP4 (optional `previous_job_id` resets prior idle job); returns metadata, defaults & preview URL |
| `GET` | `/api/preview/{job_id}` | First-frame JPEG preview |
| `POST` | `/api/process` | Validate counting line & direction; start background inference |
| `GET` | `/api/status/{job_id}` | Progress, stage, errors, or final counts, timeline JSON & `video_url` |
| `GET` | `/api/video/{job_id}` | Stream annotated H.264 MP4 (supports HTTP `Range` `206` for scrubbing) |
| `POST` | `/api/reset/{job_id}` | Delete session state and temporary files (`409` while actively processing) |

---

## Docker Deployment (Hugging Face Spaces — Docker SDK)

Build and test locally:

```bash
docker build -t webtezza-people-counter .
docker run --rm -p 7860:7860 webtezza-people-counter
```

Open `http://localhost:7860`.

To deploy to **Hugging Face Spaces (CPU Basic, Docker SDK)**:
1. Create a new Space with **SDK = Docker**, hardware **CPU Basic**.
2. Push this repository (ensuring `test_videos/`, `runtime/`, `*.pt`, and `.env` remain excluded by `.gitignore`).
3. Spaces automatically builds `Dockerfile` and exposes port `7860`.
4. `YOLO_MODEL=/app/models/yolo11n.pt` downloads weights into a writable directory on first inference if not already cached. *(Verify outbound network access and cold-start processing time on the hosted Space after deployment.)*

---

## Test Summary & Environment

Full details and event logs are in [PHASE_8_REPORT.md](PHASE_8_REPORT.md).

- **Automated tests:** `45 passed` (`pytest -v`, including real `yolo11n.pt` + `ByteTrack` + FFmpeg H.264 + HTTP Range `206` integration tests).
- **Local environment:** `macOS-15.6.1-arm64-arm-64bit`, 10 CPU cores, 16.0 GB RAM, Python `3.11.17`, CPU inference (`~454 MB` RSS on 720p test).
- **Real reference footage results:**
  - `Pedestrian flow_ bottlenecks.mp4` (`1280×720`, `29.35 FPS`, `10.63s`, `3.09 MB` — compatible as-is):
    - Full line `(550,440)→(1270,520)` `B_TO_A`: `IN=5, OUT=3, NET=2` (`10.86s`, `28.54 FPS`) — 2 occlusion-induced false counts near pillar (`ID 25`, `ID 44`).
    - Open right walkway `(760,465)→(1270,520)` `B_TO_A`: `IN=4, OUT=0, NET=4` (`11.23s`, `27.61 FPS`) — clean crossings (`ID 2, 3, 21, 40`).
  - `The CCTV People Demo 2.mp4` (full `77.4s` rejected by `15.0s` limit; tested trimmed `32s–44s`, `12.0s`):
    - Line `(100,520)→(1100,420)` `B_TO_A`: Expected **`IN=4, OUT=0`** vs Actual **`IN=4, OUT=0, NET=4`** (`9.29s`, `32.30 FPS`).
  - `People Walking Free Stock Footage...mp4` (full `27.36 MB`, `116.68s` rejected by size/duration limits; tested trimmed `50s–60s`, `10.0s`):
    - Line `(100,500)→(1180,500)` `B_TO_A`: `IN=1, OUT=3, NET=-2` (`9.87s`, `30.39 FPS`) — handheld moving camera + crossfade scene cut (`t=8.01s`).

---

## Known Limitations

- **Occlusion shifting bounding-box feet (`y2`):** Heavy foreground occlusion right across the line can shorten a person's box and trigger false crossings. Placing the boundary across an unobstructed walkway reduces this significantly.
- **ID switches on frame skips / overlaps:** Long full occlusions (`> track_buffer`) or CCTV frame freezes/jumps can swap or reset tracking IDs.
- **Static-camera assumption:** ByteTrack degrades on handheld moving cameras or scene cuts/crossfades.
- **Occasional background false positives:** Static objects (e.g., street signs) may occasionally be detected as persons, though stationary objects emit `0` crossing counts.
- **Single-job serialization:** CPU inference runs one video at a time under a lock to guarantee tracker isolation and predictable memory usage.
- **Hosted CPU speed:** Linux 2-vCPU hosting will be slower than the local 10-core Apple Silicon benchmark.

---

## Disclosure of AI Tools & External Libraries

- **Libraries & Pretrained Models:** `ultralytics` (pretrained `yolo11n.pt` weights & built-in `ByteTrack`), `torch`/`torchvision`, `opencv-python-headless`, `numpy`, `lap`, `pyyaml`, `psutil`, `fastapi`, `uvicorn`, `python-multipart`, `imageio-ffmpeg` / `ffmpeg`, `pytest`, `httpx`.
- **AI Coding Assistant:** An AI assistant was used to help scaffold and review the Modular Monolith structure, FastAPI routes, Vanilla HTML/CSS/JS frontend, Docker configuration, automated tests, and documentation drafts.
- **Custom Implementation:** The pure-Python bidirectional `LineCrossingCounter` state machine, 2D signed-distance & finite-segment geometry, resolution-scaled hysteresis dead zone, FPS-scaled ByteTrack isolation wrapper, strict `15.0s` upload/decoder validation, and timeline-synced counter UI logic were implemented specifically for this assessment and verified with automated tests and real reference footage.
