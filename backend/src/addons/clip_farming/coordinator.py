"""
coordinator.py — Master Clip Farming Orchestration Engine.

Manages the dual-loop architecture:
1. Real-time background stream ingestion into discrete rolling chunks.
2. Concurrent sliding-window assembly, engagement analysis, deduplication, and
   autonomous clip rendering via ClippedAI's frozen core pipeline.
"""

import os
import sys
import time
import shutil
import logging
import threading
from pathlib import Path
from typing import Optional, Callable, Dict, Any, List

from config import STORAGE_DIR, PROJECT_DIR
from src.pipeline import run_pipeline

from .monitor import StreamStatus, check_stream_status
from .recorder import StreamRecorder
from .buffer import RollingChunkBuffer, CandidateWindow
from .dedup import ClipDeduplicator

logger = logging.getLogger("clip_farming.coordinator")


class ClipFarmer:
    """
    Autonomous Live Stream Clip Farming Coordinator.
    """

    def __init__(
        self,
        stream_url: str,
        stream_title: Optional[str] = None,
        from_start: bool = False,
        max_clips: int = 0,  # 0 = uncapped
        window_duration_sec: float = 600.0,  # 10 minutes
        overlap_sec: float = 150.0,  # 2.5 minutes
        aspect_ratio: str = "9:16",
        caption_style: str = "hormozi",
        user_focus: Optional[str] = None,
        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ):
        self.stream_url = stream_url
        self.stream_title = stream_title or "Live_Stream"
        self.from_start = from_start
        self.max_clips = max_clips
        self.window_duration_sec = window_duration_sec
        self.overlap_sec = overlap_sec
        self.aspect_ratio = aspect_ratio
        self.caption_style = caption_style
        self.user_focus = user_focus
        self.on_event = on_event

        self.farm_id = f"farm_{int(time.time())}"
        self.work_dir = STORAGE_DIR / self.farm_id
        self.chunks_dir = self.work_dir / "chunks"
        self.windows_dir = self.work_dir / "windows"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.windows_dir.mkdir(parents=True, exist_ok=True)

        self.recorder: Optional[StreamRecorder] = None
        self.buffer = RollingChunkBuffer(
            window_duration_sec=window_duration_sec,
            overlap_sec=overlap_sec,
        )
        self.dedup = ClipDeduplicator(max_overlap_fraction=0.35)

        # Creator output deliverables folder: clips/<Stream_Title>/
        from .cli_runner import sanitize_folder_name
        self.dest_dir = PROJECT_DIR / "clips" / sanitize_folder_name(self.stream_title)
        self.assets_dir = self.dest_dir / "assets"
        self.dest_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)

        self._stop_event = threading.Event()
        self.total_generated_clips = 0
        self.farmed_clips: List[Dict[str, Any]] = []

    def _emit(self, event_type: str, payload: Dict[str, Any]):
        if self.on_event:
            try:
                self.on_event(event_type, payload)
            except Exception as e:
                logger.debug("Error in on_event listener: %s", e)

    def start_farming(self):
        """
        Runs the primary farming loop.
        Blocks until stream ends, max clips reached, or stop() is requested.
        """
        logger.info(
            "Starting ClipFarmer [%s] on '%s' (max_clips=%s, from_start=%s)",
            self.farm_id,
            self.stream_title,
            self.max_clips or "Uncapped",
            self.from_start,
        )

        self._emit("started", {
            "stream_url": self.stream_url,
            "stream_title": self.stream_title,
            "max_clips": self.max_clips,
            "from_start": self.from_start,
        })

        # Callback invoked by recorder whenever a chunk finishes writing
        def on_chunk(chunk_path: Path, start_t: float, end_t: float):
            self.buffer.add_chunk(chunk_path, start_t, end_t)
            self._emit("chunk_added", {
                "chunk": chunk_path.name,
                "buffered_span_sec": self.buffer.get_buffered_span(),
            })

        # Initialize and launch background stream recorder
        self.recorder = StreamRecorder(
            stream_url=self.stream_url,
            output_dir=self.chunks_dir,
            chunk_duration_sec=60,
            from_start=self.from_start,
            on_chunk_ready=on_chunk,
        )
        self.recorder.start()

        # Primary processing loop
        try:
            while not self._stop_event.is_set():
                # Check clip cap condition
                if self.max_clips > 0 and self.total_generated_clips >= self.max_clips:
                    logger.info("Reached target limit of %d clips! Concluding farm.", self.max_clips)
                    self._emit("limit_reached", {"total_clips": self.total_generated_clips})
                    break

                # If enough chunks have accumulated, process the next window
                if self.buffer.has_ready_window():
                    self._process_next_window()
                else:
                    # Check if stream recorder died / finished
                    if not self.recorder.is_running():
                        logger.info("Stream recorder is no longer active. Processing residual chunks.")
                        self._process_residual_stream()
                        break

                    # Wait for more chunks to arrive
                    time.sleep(2.0)

        except KeyboardInterrupt:
            logger.info("Farming interrupted by user.")
        finally:
            self.stop()

        self._emit("finished", {
            "total_clips": self.total_generated_clips,
            "clips": self.farmed_clips,
        })
        return self.farmed_clips

    def _process_next_window(self):
        """Assembles the ready window, runs virality analysis and clipping, and advances."""
        candidate: Optional[CandidateWindow] = self.buffer.assemble_window(self.windows_dir)
        if not candidate:
            return

        self._emit("window_analyzing", {
            "window_index": candidate.window_index,
            "stream_offset_start": candidate.stream_offset_start,
            "duration": candidate.duration,
        })

        try:
            # Invoke the frozen core pipeline as a black box
            task_id = f"{self.farm_id}_w{candidate.window_index}"
            pipeline_result = run_pipeline(
                video_source=str(candidate.merged_path),
                task_id=task_id,
                aspect_ratio=self.aspect_ratio,
                clip_video=True,
                caption_style=self.caption_style,
                user_focus=self.user_focus,
                burn_subtitles=True,
            )

            # Evaluate each produced clip for deduplication and delivery
            raw_clips = pipeline_result.get("clips", [])
            accepted_in_window = 0

            for clip in raw_clips:
                global_start = candidate.stream_offset_start + clip.get("start_time", 0.0)
                global_end = candidate.stream_offset_start + clip.get("end_time", 0.0)

                if self.dedup.is_duplicate(global_start, global_end):
                    logger.info("Skipping duplicate clip candidate: %s", clip.get("title"))
                    continue

                self.dedup.register_clip(
                    candidate_start=global_start,
                    candidate_end=global_end,
                    title=clip.get("title", f"Clip_{self.total_generated_clips + 1}"),
                    video_path=Path(clip.get("video_path", "")),
                    window_index=candidate.window_index,
                )

                self.total_generated_clips += 1
                accepted_in_window += 1

                # Copy final deliverable to clips/<Stream_Title>/
                dest_video = self.dest_dir / f"clip_{self.total_generated_clips}.mp4"
                try:
                    if clip.get("video_path") and os.path.exists(clip["video_path"]):
                        shutil.copy2(clip["video_path"], dest_video)
                    if clip.get("thumbnail_path") and os.path.exists(clip["thumbnail_path"]):
                        shutil.copy2(clip["thumbnail_path"], self.assets_dir / f"clip_{self.total_generated_clips}_thumb.jpg")
                    if clip.get("srt_path") and os.path.exists(clip["srt_path"]):
                        shutil.copy2(clip["srt_path"], self.assets_dir / f"clip_{self.total_generated_clips}_subtitles.srt")
                except Exception as copy_err:
                    logger.warning("Could not copy clip deliverables: %s", copy_err)

                final_video_path = str(dest_video) if dest_video.exists() else clip.get("video_path")

                clip_payload = {
                    "clip_number": self.total_generated_clips,
                    "title": clip.get("title"),
                    "stream_start": global_start,
                    "stream_end": global_end,
                    "duration": clip.get("duration"),
                    "virality_score": clip.get("virality_score"),
                    "video_path": final_video_path,
                    "thumbnail_path": clip.get("thumbnail_path"),
                    "seo_pack": clip.get("seo_pack"),
                }
                self.farmed_clips.append(clip_payload)

                self._emit("clip_generated", clip_payload)

                if self.max_clips > 0 and self.total_generated_clips >= self.max_clips:
                    break

            logger.info(
                "Window #%d completed: %d fresh clips generated (Total: %d)",
                candidate.window_index,
                accepted_in_window,
                self.total_generated_clips,
            )

        except Exception as e:
            logger.exception("Error processing window #%d: %s", candidate.window_index, e)
            self._emit("window_error", {"window_index": candidate.window_index, "error": str(e)})

        finally:
            # Advance sliding window by step and prune stale raw chunks
            self.buffer.advance()
            self.buffer.prune_stale_chunks()

            # Clean up the merged candidate window file
            try:
                if candidate.merged_path.exists():
                    candidate.merged_path.unlink()
            except OSError:
                pass

    def _process_residual_stream(self):
        """If stream ended with a tail buffer < 10 mins, process remaining content."""
        if not self.buffer.chunks:
            return

        tail_span = self.buffer.get_buffered_span()
        # Only process if at least 25 seconds of stream remain
        if tail_span < 25.0:
            return

        logger.info("Processing residual stream tail (span=%.1fs)", tail_span)
        # Temporarily adapt window_duration_sec to match remaining buffer
        self.buffer.window_duration_sec = tail_span
        self._process_next_window()

    def stop(self):
        """Gracefully halts recording and processing."""
        self._stop_event.set()
        if self.recorder:
            self.recorder.stop()

        # Clean up temporary working directory
        try:
            shutil.rmtree(self.windows_dir, ignore_errors=True)
            shutil.rmtree(self.chunks_dir, ignore_errors=True)
        except Exception:
            pass
