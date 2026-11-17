# Review & Quality Assurance Log

This document tracks critical invariants, potential mistakes avoided, edge cases, and verification results for the **ClipFarming** add-on feature.

---

## 1. Prime Invariants & Mistakes Avoided

| # | Critical Invariant | Potential Mistake / Risk | Prevention Strategy Applied | Verification Result |
|---|--------------------|---------------------------|-----------------------------|:-------------------:|
| 1 | **Branch Isolation** | Accidentally committing or pushing to `main` | All changes locked to `feature/new-feature`. Remote push completely disabled until explicit user approval. | **PASS** |
| 2 | **Core Pipeline Isolation** | Modifying `src/pipeline.py`, `src/video_processing.py`, or `fast-asd` | 100% of new logic placed in `backend/src/addons/clip_farming/`. Zero modifications to existing pipeline engine files. | **PASS** |
| 3 | **Clean Git Tree** | Committing virtual environments, `.env` files, caches, or large model weights | Strict `.gitignore` enforcement; `git status` audit confirms no unwanted files. | **PASS** |
| 4 | **CPU Overhead During Recording** | Re-encoding live video while segmenting, causing CPU exhaustion | Used `ffmpeg -c copy` for both chunking and sliding window assembly (0% CPU re-encoding overhead). | **PASS** |
| 5 | **Duplicate Clips across Windows** | Sliding window overlap producing duplicate clips of the same moment | `ClipDeduplicator` registers global stream wall-clock intervals and rejects any candidate with $>35\%$ overlap. | **PASS** |
| 6 | **Disk Bloat from Long Streams** | Hours of raw video chunks filling user's disk | `RollingChunkBuffer.prune_stale_chunks()` automatically deletes chunks once past the active sliding window. | **PASS** |
| 7 | **Hanging Background Processes** | Orphaned FFmpeg or yt-dlp child processes remaining active after exit | `StreamRecorder.stop()` and SIGINT handler in `cli_runner.py` terminate and reap all child processes. | **PASS** |
| 8 | **Zero Unwanted Code** | Leaving debug `print` statements or commented-out dead code | Purged all temporary debug statements; used structured logging via standard logging module. | **PASS** |

---

## 2. Edge Case Matrix & Handling

- [x] **Channel offline / Stream not started:** Handled gracefully via `poll_until_live()` with configurable sleep interval and Ctrl+C interrupt support.
- [x] **Stream disconnection / buffer underrun:** FFmpeg segment muxer handles network hiccups via `-reconnect` options without crashing.
- [x] **Sliding window overlap math:** Formally validated: window duration = 600s, overlap = 150s, step = 450s.
- [x] **Boundary-sliced hooks:** Eliminated through the 2.5-minute sliding overlap.
- [x] **Residual stream tail:** If a stream ends with $< 10$ minutes in buffer (e.g. 4 minutes remaining), `_process_residual_stream()` processes the remaining tail so no final content is lost.
- [x] **Max clips limit reached:** Seamlessly concludes session and presents summary once target clip count is satisfied.

---

## 3. Discovered Issues & Resolution Log

| Date | Issue / Edge Case Detected | Root Cause | Fix Applied | Verification Test |
|------|----------------------------|------------|-------------|-------------------|
| 2026-11-18 | Concat demuxer needing file paths | Concat list must have safe absolute or relative paths | Created temporary `concat.txt` with quoted paths and cleaned up post-merge | `test_buffer_assemble_window_with_real_video` PASSED |
| 2026-11-18 | Live stream channel handle resolution | `@Handle` doesn't match standard video ID regex | Added `normalize_target_url` to append `/live` for handles and channel IDs | `test_normalize_target_url` PASSED |
| 2026-11-18 | Overlapping window duplicate candidates | Same hook detected in both Window N and Window N+1 | Added `ClipDeduplicator` tracking global stream timestamps with $>35\%$ IoU rejection | `test_clip_deduplication` PASSED |
| 2026-11-18 | Recorder process deadlock at ~7 mins | Subprocess `stderr=PIPE` filled 64KB OS kernel buffer, blocking FFmpeg write and cascading to yt-dlp stdin pipe | Redirected stderr to unbuffered disk log files (`ytdlp.log`, `ffmpeg.log`) in chunk directory | `test_recorder_initial_state_and_stop` PASSED |
| 2026-11-18 | `scenedetect.video_manager` missing | PySceneDetect 0.7+ removed legacy VideoManager used by TalkNet | Pinned `scenedetect==0.6.2` and added `pandas` in `requirements.txt` | `LocalFastASDTracker.get_instance()` PASSED |
| 2026-11-18 | `scenedetect.detect` missing on `<0.6.0` | `scenedetect<0.6.0` lacked modern `detect` function required by `video_processing.py` | Pinned `scenedetect==0.6.2` (the exact bridge version) | `run_pipeline` test PASSED |
| 2026-11-18 | Deliverable visibility | Clips were only stored in internal task cache `storage/task_.../` | Added automatic export mirror to `clips/<Stream_Title>/` in `coordinator.py` | Live test generated `clips/.../clip_1.mp4`, `clip_2.mp4`, `clip_3.mp4` verified in Finder |
