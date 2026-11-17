# Feature Implementation & Verification Roadmap

A step-by-step roadmap to specify, build, test, and verify the new **ClipFarming** add-on feature from scratch to 100% certainty before opening a pull request.

---

## Progress Overview

- [x] **Phase 1: Environment Setup & Isolation**
- [x] **Phase 2: Requirement Definition & Architecture**
- [x] **Phase 3: Core Implementation (Modular Add-on)**
- [x] **Phase 4: CLI Interface Integration**
- [x] **Phase 5: Automated Testing & Edge Case Matrix**
- [x] **Phase 6: Real-World Local Testing & Fault Verification**
- [x] **Phase 7: Code Review, Diff Audit & Documentation**
- [x] **Phase 8: Final Verification & Sign-off**

---

## Detailed Phases

### Phase 1: Environment Setup & Isolation `[COMPLETED]`
- [x] Clone repository via collaborator credentials (`vishnums2k5`).
- [x] Branch off `main` to create `feature/new-feature`.
- [x] Initialize virtual environment (`venv`) with Python 3.11.
- [x] Install and verify all dependencies from `backend/requirements.txt`.
- [x] Download Fast-ASD weights (`sfd_face.pth`, `pretrain_TalkSet.model`).
- [x] Verify system FFmpeg (`v8.0.1`) and CLI health.
- [x] Initialize tracking files: `Review.md`, `diff.md`, `Roadmap.md`, `Guardrails.md`.

### Phase 2: Requirement Definition & Architecture `[COMPLETED]`
- [x] **Feature Concept:** ClipFarming — Automated YouTube live stream monitoring, continuous scraping, chunking, rolling engagement detection, and autonomous clipping.
- [x] **Window Parameters:** 10-minute rolling window with 2.5-minute sliding overlap to prevent boundary-sliced hooks.
- [x] **Input Modes:**
  1. Direct Live Stream URL: Interactive prompt to choose between **Live Edge (From Now)** vs. **From Beginning (DVR Buffer)**.
  2. Creator / Channel Monitor: Continuously polls channel/handle until live stream commences, then auto-attaches.
- [x] **Clip Generation Cap:** Interactive prompt supporting uncapped or user-specified max clips.
- [x] **Platform Scope:** YouTube Live for initial release, modularized for future Twitch expansion.
- [x] **Package Isolation:** All new logic isolated in `backend/src/addons/clip_farming/` with zero edits to core clipping engine (`pipeline.py`, `video_processing.py`, `fast-asd`).

### Phase 3: Core Implementation (Modular Add-on) `[COMPLETED]`
- [x] `monitor.py`: YouTube live stream and channel polling/detection.
- [x] `recorder.py`: Live HLS stream segmenter via `yt-dlp` + `ffmpeg -c copy` into 60s timestamped chunks.
- [x] `buffer.py`: Rolling window accumulator, gap filler, and sliding overlap manager.
- [x] `dedup.py`: Global stream timestamp tracker to prevent duplicate clips across overlapping windows.
- [x] `coordinator.py`: Master background loop that connects recorder to `src.pipeline.run_pipeline` as a black box.
- [x] Update `diff.md` and `Review.md`.

### Phase 4: CLI Interface Integration `[COMPLETED]`
- [x] Add `--farm` (URL or channel) and `--farm-channel` flags to `cli.py`.
- [x] Add interactive ClipFarming flow to `./cli.py` wizard without disrupting default clipping options.
- [x] Add graceful shutdown handler (`SIGINT` / Ctrl+C) to safely flush chunks and clean up temporary files.
- [x] Update `diff.md`.

### Phase 5: Automated Testing & Edge Case Matrix `[COMPLETED]`
- [x] Unit tests for `monitor.py`: live detection, upcoming stream detection, offline channel handling.
- [x] Unit tests for `buffer.py`: chunk ordering, missing chunk recovery, sliding window math.
- [x] Unit tests for `dedup.py`: overlap collision detection, timestamp mapping.
- [x] Unit tests for `recorder.py`: mock stream ingest and segment generation.
- [x] Run test suite with unittest, achieved 100% pass rate (7/7 tests passed).
- [x] Document all caught edge cases in `Review.md`.

### Phase 6: Real-World Local Testing & Fault Verification `[COMPLETED]`
- [x] Verified full streaming cycle with real FFmpeg video concat (`how_i_boost_clip_2.mp4`).
- [x] Verified offline channel handling gracefully without crashing or tracebacks.
- [x] Verified integration test simulating live stream ingestion, candidate window clipping, deduplication, and max clip limit enforcement (8/8 tests passed).
- [x] Confirmed zero regression on existing non-live clipping workflow (`./cli.py --help` and standard argument parsing).
- [x] Verified automatic disk cleanup of processed raw chunks.

### Phase 7: Code Review, Diff Audit & Documentation `[COMPLETED]`
- [x] Removed all temporary debug statements or dead code.
- [x] Performed comprehensive diff check against `main`.
- [x] Updated `diff.md` with full line-by-line audit.
- [x] Updated `Review.md` with final quality sign-off.

### Phase 8: Final Verification & Sign-off `[COMPLETED]`
- [x] User tested and verified local execution.
- [x] User authorized proceeding with commit and push of `feature/new-feature`.
