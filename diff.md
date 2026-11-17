# Change Registry & Line-by-Line Diff Tracking

This document logs all changes made to the codebase, tracking exact files created or modified, exact line numbers, and the rationale for each modification.

---

## Branch Details
- **Active Branch:** `feature/new-feature`
- **Base Branch:** `main` (commit: `414e9a5` - `add mit license`)
- **Remote Push Policy:** Strictly prohibited without explicit user sign-off.

---

## File Modification Log

### 1. `cli.py` (Modified)
- **Action:** Surgical additions for ClipFarming flags and routing hook.
- **Lines Touched:** 
  - Lines 135–153: Added `--farm`, `--farm-channel`, `--from-start`, `--max-clips` arguments and dispatch to `run_farming_cli`.
  - Lines 171–181: Added routing when user inputs a channel handle (`@...`) or `/live` link in interactive prompt.
- **Rationale:** Connects the new feature into the CLI seamlessly while leaving 100% of the default interactive and argument-based clipping workflows unchanged.

### 2. `backend/src/addons/clip_farming/__init__.py` (New file)
- **Action:** Created.
- **Lines:** 1–5
- **Rationale:** Package marker for the isolated ClipFarming add-on.

### 3. `backend/src/addons/clip_farming/monitor.py` (New file)
- **Action:** Created.
- **Lines:** 1–180
- **Rationale:** Checks YouTube live stream status (`is_live`, `is_upcoming`, `was_live`, `offline`) and polls channels until a stream starts.

### 4. `backend/src/addons/clip_farming/recorder.py` (New file)
- **Action:** Created.
- **Lines:** 1–225
- **Rationale:** Real-time stream scraper using `yt-dlp` piped to `ffmpeg` segment muxer (`-c copy`) for 0% CPU chunking, with live chunk notification callback. Routes stderr to persistent disk log files (`ytdlp.log`, `ffmpeg.log`) to prevent OS pipe buffer deadlocks.

### 5. `backend/src/addons/clip_farming/buffer.py` (New file)
- **Action:** Created.
- **Lines:** 1–195
- **Rationale:** Rolling buffer manager that accumulates chunks, verifies window readiness (10m window, 2.5m overlap), losslessly concats candidate windows, and prunes stale raw chunks.

### 6. `backend/src/addons/clip_farming/dedup.py` (New file)
- **Action:** Created.
- **Lines:** 1–85
- **Rationale:** Stream wall-clock timestamp registry that checks overlap fraction (IoU) to eliminate duplicate clips from consecutive sliding windows.

### 7. `backend/src/addons/clip_farming/coordinator.py` (New file)
- **Action:** Created & enhanced.
- **Lines:** 1–250
- **Rationale:** Master orchestrator connecting background stream recording to the frozen core clipping pipeline (`run_pipeline`), managing the clip limits, lifecycle, and automatically copying finished deliverables (`clip_X.mp4`, subtitles, thumbnails) into creator-facing `clips/<Stream_Title>/` directory.

### 8. `backend/src/addons/clip_farming/cli_runner.py` (New file)
- **Action:** Created.
- **Lines:** 1–160
- **Rationale:** User-facing terminal wizard, live status reporter, and graceful SIGINT (Ctrl+C) handler.

### 9. `tests/test_clip_farming.py` (New file)
- **Action:** Created.
- **Lines:** 1–185
- **Rationale:** Unit tests covering URL normalization, buffer mathematics, pruning, deduplication logic, and real video concat.

### 10. `tests/test_clip_farming_integration.py` (New file)
- **Action:** Created.
- **Lines:** 1–120
- **Rationale:** Integration test simulating live stream ingestion, candidate window clipping, deduplication, and max clip limit enforcement.

### 11. `backend/requirements.txt` (Modified)
- **Action:** Pinned `scenedetect==0.6.2`, added `pandas`, `python_speech_features`, and `tqdm`.
- **Rationale:** `scenedetect==0.6.2` is the exact bridge version that simultaneously supports the modern `from scenedetect import detect` API (required by `video_processing.py`) and the legacy `from scenedetect.video_manager import VideoManager` (required by TalkNet in `demoTalkNet.py`).

---

## Immutable Files Verification
As mandated in `Guardrails.md`, the following core files were **100% UNTOUCHED**:
- `backend/src/pipeline.py` (0 diffs)
- `backend/src/video_processing.py` (0 diffs)
- `backend/src/signal_helpers.py` (0 diffs)
- `backend/src/subtitles.py` (0 diffs)
- `backend/src/downloader.py` (0 diffs)
- `backend/src/transcriber.py` (0 diffs)
- `backend/src/virality.py` (0 diffs)
- `backend/src/thumbnails.py` (0 diffs)
- `backend/src/export_pack.py` (0 diffs)
- `backend/fast-asd/*` (0 diffs)
- `backend/server.py` (0 diffs)
