"""
dedup.py — Global Stream Timestamp Registry & Clip Deduplication.

Tracks the exact stream-relative timestamp intervals of all generated clips
to prevent duplicate clips from being produced across overlapping rolling windows.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("clip_farming.dedup")


@dataclass
class FarmedClipRecord:
    stream_start_sec: float
    stream_end_sec: float
    title: str
    video_path: Path
    window_index: int


class ClipDeduplicator:
    """
    Prevents duplicate clips caused by the sliding window overlap.
    Maps local segment timestamps to global stream wall-clock intervals
    and rejects candidates that overlap significantly with existing clips.
    """

    def __init__(self, max_overlap_fraction: float = 0.35):
        self.max_overlap_fraction = max_overlap_fraction
        self.history: List[FarmedClipRecord] = []

    def is_duplicate(
        self,
        candidate_start: float,
        candidate_end: float,
    ) -> bool:
        """
        Calculates temporal intersection over candidate duration.
        Returns True if the candidate significantly overlaps with an existing clip.
        """
        cand_duration = max(0.001, candidate_end - candidate_start)

        for existing in self.history:
            # Calculate overlapping span
            overlap_start = max(candidate_start, existing.stream_start_sec)
            overlap_end = min(candidate_end, existing.stream_end_sec)
            overlap_duration = max(0.0, overlap_end - overlap_start)

            if overlap_duration > 0:
                overlap_ratio = overlap_duration / cand_duration
                if overlap_ratio >= self.max_overlap_fraction:
                    logger.info(
                        "Duplicate detected: candidate (%.1fs - %.1fs) overlaps %.1f%% with existing clip '%s' (%.1fs - %.1fs)",
                        candidate_start,
                        candidate_end,
                        overlap_ratio * 100,
                        existing.title,
                        existing.stream_start_sec,
                        existing.stream_end_sec,
                    )
                    return True

        return False

    def register_clip(
        self,
        candidate_start: float,
        candidate_end: float,
        title: str,
        video_path: Path,
        window_index: int = 0,
    ) -> FarmedClipRecord:
        """Registers a newly accepted clip into the history."""
        record = FarmedClipRecord(
            stream_start_sec=candidate_start,
            stream_end_sec=candidate_end,
            title=title,
            video_path=Path(video_path).resolve(),
            window_index=window_index,
        )
        self.history.append(record)
        logger.info(
            "Registered new clip #%d: '%s' (stream %.1fs - %.1fs)",
            len(self.history),
            title,
            candidate_start,
            candidate_end,
        )
        return record

    def total_clips(self) -> int:
        return len(self.history)
