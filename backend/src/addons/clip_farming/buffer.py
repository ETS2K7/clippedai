"""
buffer.py — Rolling Window Chunk Buffer & Overlap Manager.

Accumulates discrete video chunks from the stream recorder, manages a sliding
temporal window (e.g. 10 min window with 2.5 min overlap), merges candidate segments
losslessly using FFmpeg concat, and safely purges old chunks.
"""

import os
import shutil
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("clip_farming.buffer")


@dataclass
class ChunkMeta:
    path: Path
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


@dataclass
class CandidateWindow:
    window_index: int
    merged_path: Path
    stream_offset_start: float
    stream_offset_end: float
    duration: float
    source_chunks: List[Path] = field(default_factory=list)


class RollingChunkBuffer:
    """
    Maintains continuous stream chunks and constructs sliding analysis windows.
    - Window size: default 600s (10 minutes)
    - Overlap: default 150s (2.5 minutes)
    - Step: 450s (7.5 minutes)
    """

    def __init__(
        self,
        window_duration_sec: float = 600.0,
        overlap_sec: float = 150.0,
    ):
        if overlap_sec >= window_duration_sec:
            raise ValueError("overlap_sec must be strictly less than window_duration_sec")

        self.window_duration_sec = window_duration_sec
        self.overlap_sec = overlap_sec
        self.step_sec = window_duration_sec - overlap_sec

        self.chunks: List[ChunkMeta] = []
        self.current_window_start: float = 0.0
        self.window_counter: int = 0

    def add_chunk(self, chunk_path: Path, start_time: float, end_time: float):
        """Adds a newly recorded chunk to the buffer."""
        chunk_file = Path(chunk_path).resolve()
        if not chunk_file.exists():
            logger.warning("Attempted to add non-existent chunk: %s", chunk_path)
            return

        # Avoid duplicate additions
        for existing in self.chunks:
            if existing.path == chunk_file:
                return

        meta = ChunkMeta(path=chunk_file, start_time=start_time, end_time=end_time)
        self.chunks.append(meta)
        self.chunks.sort(key=lambda c: c.start_time)
        logger.debug(
            "Buffer added chunk %s (total chunks=%d, span=%.1fs)",
            chunk_file.name,
            len(self.chunks),
            self.get_buffered_span(),
        )

    def get_buffered_span(self) -> float:
        """Total seconds of contiguous content currently held in buffer."""
        if not self.chunks:
            return 0.0
        return self.chunks[-1].end_time - self.chunks[0].start_time

    def has_ready_window(self) -> bool:
        """Checks if enough chunks have accumulated to form the next window."""
        target_end = self.current_window_start + self.window_duration_sec
        if not self.chunks:
            return False
        latest_time = self.chunks[-1].end_time
        return latest_time >= target_end

    def assemble_window(self, work_dir: Path) -> Optional[CandidateWindow]:
        """
        Extracts chunks covering [current_window_start, current_window_start + window_duration],
        concatenates them into a single temporary MP4 using FFmpeg concat demuxer,
        and returns a CandidateWindow.
        """
        if not self.has_ready_window():
            return None

        target_start = self.current_window_start
        target_end = target_start + self.window_duration_sec

        # Select all chunks that overlap with this window span
        active_chunks = [
            c for c in self.chunks
            if c.end_time > target_start and c.start_time < target_end
        ]

        if not active_chunks:
            return None

        work_dir = Path(work_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        self.window_counter += 1
        merged_file = work_dir / f"window_{self.window_counter:04d}.mp4"
        concat_list = work_dir / f"window_{self.window_counter:04d}_concat.txt"

        # Write FFmpeg concat list
        try:
            with open(concat_list, "w", encoding="utf-8") as f:
                for c in active_chunks:
                    f.write(f"file '{c.path}'\n")

            cmd = [
                "ffmpeg",
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_list),
                "-c", "copy",
                str(merged_file),
            ]

            proc = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
            )

            # Cleanup temporary concat list
            try:
                concat_list.unlink(missing_ok=True)
            except OSError:
                pass

            actual_start = active_chunks[0].start_time
            actual_end = active_chunks[-1].end_time
            duration = actual_end - actual_start

            return CandidateWindow(
                window_index=self.window_counter,
                merged_path=merged_file,
                stream_offset_start=actual_start,
                stream_offset_end=actual_end,
                duration=duration,
                source_chunks=[c.path for c in active_chunks],
            )

        except subprocess.CalledProcessError as e:
            logger.error("FFmpeg concat failed for window %d: %s", self.window_counter, e.stderr[-300:])
            return None

    def advance(self):
        """Advances the sliding window forward by step_sec."""
        self.current_window_start += self.step_sec
        logger.info(
            "Advanced rolling window to stream offset %.1fs (step=%.1fs)",
            self.current_window_start,
            self.step_sec,
        )

    def prune_stale_chunks(self) -> int:
        """
        Deletes and removes raw chunk files that are strictly behind the current window
        and will never be needed for future sliding windows.
        """
        pruned_count = 0
        retained = []

        # Chunks whose end_time is less than current_window_start are completely in the past
        for c in self.chunks:
            if c.end_time < self.current_window_start:
                try:
                    if c.path.exists():
                        c.path.unlink()
                        pruned_count += 1
                except OSError as e:
                    logger.warning("Failed to delete stale chunk %s: %s", c.path, e)
            else:
                retained.append(c)

        self.chunks = retained
        if pruned_count > 0:
            logger.info("Pruned %d stale stream chunks from disk", pruned_count)
        return pruned_count
