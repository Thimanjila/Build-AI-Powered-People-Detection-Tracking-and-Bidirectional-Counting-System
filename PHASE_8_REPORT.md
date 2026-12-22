# Phase 8 — Real-World Reference Video Test Report

All tests below were executed through the real FastAPI application using the actual pretrained YOLO11n (`yolo11n.pt`) + ByteTrack pipeline, custom `LineCrossingCounter`, OpenCV renderer, and FFmpeg H.264 (`libx264`, `yuv420p`, `+faststart`) encoder (no mocks).

**Host environment:** macOS-15.6.1-arm64-arm-64bit · 10 CPU cores · 16.0 GB RAM · Python 3.11.17 · CPU inference

**Detector / tracker:** `yolo11n.pt` (`classes=[0]`, `conf=0.35`, `iou=0.50`, `imgsz=640`) + ByteTrack (FPS-scaled `track_buffer`)

**Counter defaults:** `anchor_mode=bottom_center`, dead zone `±18.0 px` at 720p, `confirm_seconds=0.07s` (minimum 2 frames), `cooldown_seconds=0.60s`, `segment_pad_ratio=0.05`

**Repository safety:** `.gitignore` created and confirmed to exclude `test_videos/`, `runtime/`, `*.pt`, and `*.mp4` (no reference footage or model weights committed).

---

## 1. Reference Videos & Validator Compatibility

| # | Video File | Size | Resolution | FPS | Frames | Duration | App Upload Validator |
|---|---|---:|---|---:|---:|---:|---|
| 1 | `Pedestrian flow_ bottlenecks.mp4` | 3.09 MB | 1280×720 | 29.346 | 312 | 10.63s | COMPATIBLE (tested directly as-is) |
| 2 | `The CCTV People Demo 2.mp4` | 16.33 MB | 1280×720 | 25.000 | 1935 | 77.40s | REJECTED (> 15.0s strict limit). Tested via trimmed 32s–44s (12.0s) segment; original left untouched. |
| 3 | `People Walking Free Stock Footage, Royalty-Free No Copyright Content.mp4` | 27.36 MB | 1280×720 | 29.970 | 3497 | 116.68s | REJECTED (> 25 MB and > 15.0s). Tested via trimmed 50s–60s (10.0s) segment; original left untouched. |

---

## 2. Counting Results Summary

| Clip | Line Configuration (`entry_direction`) | Expected (IN / OUT) | Actual (IN / OUT / NET) | Processing Time / FPS | Status & Notes |
|---|---|---|---|---|---|
| Clip 1 — Run A (`Pedestrian flow_ bottlenecks.mp4`, full 10.56s, 310 decoded frames) | `(550, 440) → (1270, 520)`, `B_TO_A` (spans right walkway + pillar edge) | Not fully ground-truthed (pillar-edge occlusion) | `IN=5, OUT=3, NET=2` | 10.86s (28.54 FPS) | 2 occlusion-induced false counts observed near pillar (ID 25, ID 44) |
| Clip 1 — Run B (`Pedestrian flow_ bottlenecks.mp4`, full 10.56s, 310 decoded frames) | `(760, 465) → (1270, 520)`, `B_TO_A` (open right walkway only) | Not independently re-audited frame-by-frame beyond event check | `IN=4, OUT=0, NET=4` | 11.23s (27.61 FPS) | Clean events ID 2, 3, 21, 40 (IN); avoids pillar occlusion |
| Clip 2 (`The CCTV People Demo 2.mp4`, trimmed 32s–44s, 12.0s, 300 frames) | `(100, 520) → (1100, 420)`, `B_TO_A` (static outdoor CCTV sidewalk) | `IN=4, OUT=0` (manually verified via timeline & event audit sheets) | `IN=4, OUT=0, NET=4` | 9.29s (32.30 FPS) | Exact match (4/0 vs 4/0) despite CCTV timestamp jump & ID switch |
| Clip 3 (`People Walking Free Stock Footage...mp4`, trimmed 50s–60s, 10.01s, 300 frames) | `(100, 500) → (1180, 500)`, `B_TO_A` (handheld moving street camera) | N/A (not a fixed doorway/entrance camera; crossfade cut present) | `IN=1, OUT=3, NET=-2` | 9.87s (30.39 FPS) | Relative camera motion & crossfade transition break tracking assumptions |

(No invented expected counts or accuracy percentages are reported for Clips 1 and 3 where complete unambiguous ground truth is unavailable.)

---

## 3. Event Logs (Verified Outputs)

### Clip 1 — Run A: `(550, 440) → (1270, 520)`, `B_TO_A` (`IN=5, OUT=3, NET=2`)

| Time | Frame | Track ID | Direction | Audit Observation |
|---|---:|---|---|---|
| 0.48s | 14 | ID 10 | OUT | Crossed near left endpoint P1 walking toward camera |
| 1.60s | 47 | ID 25 | OUT | False OUT: legs occluded by foreground ID 21; bounding-box bottom (`y2`) shifted across P1 |
| 2.32s | 68 | ID 30 | OUT | Crossed near pillar edge (P1) with nearby occlusion from ID 21 |
| 3.51s | 103 | ID 2 | IN | Clean crossing toward right EXIT door |
| 3.99s | 117 | ID 44 | IN | False IN: lower body occluded behind foreground ID 40; box shortened upward above line |
| 4.70s | 138 | ID 3 | IN | Clean crossing toward right EXIT door |
| 6.92s | 203 | ID 21 | IN | Clean crossing toward right EXIT door |
| 10.02s | 294 | ID 40 | IN | Clean crossing toward right EXIT door |

### Clip 1 — Run B: `(760, 465) → (1270, 520)`, `B_TO_A` (`IN=4, OUT=0, NET=4`)

| Time | Frame | Track ID | Direction |
|---|---:|---|---|
| 3.48s | 102 | ID 2 | IN |
| 4.70s | 138 | ID 3 | IN |
| 6.92s | 203 | ID 21 | IN |
| 10.02s | 294 | ID 40 | IN |

### Clip 2 — Trimmed 32s–44s: `(100, 520) → (1100, 420)`, `B_TO_A` (`IN=4, OUT=0, NET=4`)

| Time | Frame | Track ID | Direction | Audit Observation |
|---|---:|---|---|---|
| 1.44s | 36 | ID 1 | IN | True IN (black hoodie, left) |
| 8.60s | 215 | ID 18 | IN | True IN (grey sweater man; switched from ID 16 → 18 after CCTV clock jump) |
| 10.32s | 258 | ID 16 | IN | True IN (man in black suit #1; inherited ID 16 after CCTV clock jump) |
| 11.76s | 294 | ID 24 | IN | True IN (man in black suit #2, bald) |

### Clip 3 — Trimmed 50s–60s: `(100, 500) → (1180, 500)`, `B_TO_A` (`IN=1, OUT=3, NET=-2`)

| Time | Frame | Track ID | Direction | Audit Observation |
|---|---:|---|---|---|
| 3.37s | 101 | ID 8 | OUT | Camera forward motion relative to pedestrian |
| 3.54s | 106 | ID 9 | OUT | Camera forward motion relative to pedestrian |
| 5.00s | 150 | ID 15 | IN | Moving camera view |
| 8.01s | 240 | ID 45 | OUT | False OUT: caused by crossfade scene cut blending two street scenes |

---

## 4. Observed Failure Modes & Root Causes

No code bugs were found in the Phase 3–7 implementation. All observed issues stem from real-world computer vision and footage conditions:

**Occlusion-induced bounding-box shift (Clip 1, Run A — ID 25, ID 44):** When a foreground pedestrian blocks someone's legs right across the line, YOLO's predicted bottom edge (`y2`) shifts upward, making a `bottom_center` foot anchor appear to cross the line. Placing the boundary in an unobstructed walkway (Run B) eliminated both false events.

**CCTV frame skip / time-lapse jump (Clip 2 — 18:35:30 → 18:35:32):** A ~2-second source-video jump caused a ByteTrack ID switch (ID 16 → 18 for grey-sweater man, ID 16 reassigned to black-suit man #1). Both still established confirmed starting sides and completed crossings cleanly, so final totals matched expected (`IN=4, OUT=0`).

**Stationary background false detection (Clip 2 — ID 4):** YOLO11n occasionally misclassified a street sign as a person. Because it stayed stationary, our crossing state machine produced 0 false counts.

**Hysteresis dead zone & segment gate verified on real footage:**
- Shopkeeper ID 5 (Clip 2) lingered right beside endpoint P2 for the full 12 seconds → 0 false counts.
- Pedestrian ID 46 (Clip 1) crossed outside the finite line segment past P1 → correctly ignored.

**Handheld moving camera & crossfade cut (Clip 3):** ByteTrack assumes a mostly static camera; camera pan/walk creates relative motion across a fixed line, and the crossfade transition at `t=8.01s` produced a false crossing (ID 45).

---

## 5. Saved Local Artifacts (Gitignored / Outside Repo)

Stored in:

`/Users/thimanjilaudangawe/.gemini/antigravity/brain/9aaf6127-9730-44a9-94cf-02da794a64ce/scratch/phase8/results/`

- **Annotated H.264 MP4s:** `clip1_bottlenecks_annotated.mp4`, `clip2_cctv_32s_44s_annotated.mp4`, `clip3_stock_50s_60s_annotated.mp4`
- **Raw JSON summaries:** `clip1_bottlenecks.json`, `clip2_cctv_32s_44s.json`, `clip3_stock_50s_60s.json`
- **Visual audit sheets:** `audit_clip1_events.jpg`, `audit_clip1_timeline.jpg`, `audit_clip1_zoom.jpg`, `audit_clip2_events.jpg`, `audit_clip2_timeline.jpg`, `audit_clip3_events.jpg`

---

## 6. Known Limitation Notes for Interview & Submission

**Video validation limits:** Full-length `The CCTV People Demo 2.mp4` (77.4s) and `People Walking Free Stock Footage...mp4` (27.36 MB, 116.68s) are intentionally rejected by the application's strict upload limits (`<= 25 MB`, `<= 15.0s`). Trimmed segments were used for testing without modifying the original videos.

**Local performance benchmark:** Measured processing speeds (`27.6–32.3 FPS`) were obtained on the local 10-core Apple Silicon CPU with 16 GB RAM. These figures represent local test performance and should not be interpreted as hosted deployment benchmarks.

**Render Free deployment limitation:** The application is deployed as a Docker-based Web Service on Render (Singapore). The Free instance provides `512 MB RAM` and `0.1 CPU`. During YOLO11n video inference, the service exceeded its available memory and restarted. Therefore, reliable video processing and performance evaluation should be performed using the locally validated Docker environment rather than the Render Free instance.

**Recommended demonstration environment:** Use the local Docker deployment for processing reference videos and demonstrating the complete application functionality. The hosted Render URL provides access to the deployed application interface, but video processing is not reliable under the current Free instance resource limits.
