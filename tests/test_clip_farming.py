"""
test_clip_farming.py — Comprehensive Unit Test Suite for ClipFarming Add-on.

Tests:
1. Target URL normalization & stream status data structures
2. Rolling chunk buffer accumulation, window mathematics, and sliding steps
3. Stale chunk pruning & garbage collection
4. Global timestamp clip deduplication (IoU / overlap fraction testing)
5. Stream recorder lifecycle & clean shutdown
6. End-to-end candidate window assembly using synthetic video segments
"""

import sys
import shutil
import tempfile
import unittest
import subprocess
from pathlib import Path

# Add backend and fast-asd to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
TALKNET_DIR = BACKEND_DIR / "fast-asd" / "talknet"

for p in (str(PROJECT_ROOT), str(BACKEND_DIR), str(TALKNET_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.addons.clip_farming.monitor import normalize_target_url, StreamStatus
from src.addons.clip_farming.buffer import RollingChunkBuffer, ChunkMeta, CandidateWindow
from src.addons.clip_farming.dedup import ClipDeduplicator, FarmedClipRecord
from src.addons.clip_farming.recorder import StreamRecorder
from src.addons.clip_farming.coordinator import ClipFarmer


class TestClipFarmingUnit(unittest.TestCase):

    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="test_clip_farming_"))

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # ─────────────────────────────────────────────────────────────
    # 1. URL Normalization & Monitor Tests
    # ─────────────────────────────────────────────────────────────
    def test_normalize_target_url(self):
        # Handle normalization
        self.assertEqual(
            normalize_target_url("@LexFridman"),
            "https://www.youtube.com/@LexFridman/live",
        )
        self.assertEqual(
            normalize_target_url("https://www.youtube.com/@HubermanLab"),
            "https://www.youtube.com/@HubermanLab/live",
        )
        self.assertEqual(
            normalize_target_url("https://www.youtube.com/@HubermanLab/"),
            "https://www.youtube.com/@HubermanLab/live",
        )
        self.assertEqual(
            normalize_target_url("https://www.youtube.com/channel/UC1234567890"),
            "https://www.youtube.com/channel/UC1234567890/live",
        )
        # Direct watch URL should remain untouched
        direct_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        self.assertEqual(normalize_target_url(direct_url), direct_url)

    def test_stream_status_dataclass(self):
        status = StreamStatus(
            target="@Creator",
            is_live=True,
            live_status="is_live",
            video_id="abc12345678",
            title="EPIC PODCAST LIVE",
            channel="Creator",
            stream_url="https://www.youtube.com/watch?v=abc12345678",
        )
        self.assertTrue(status.is_live)
        self.assertEqual(status.video_id, "abc12345678")
        self.assertEqual(status.live_status, "is_live")

    # ─────────────────────────────────────────────────────────────
    # 2. Rolling Buffer & Sliding Window Tests
    # ─────────────────────────────────────────────────────────────
    def test_rolling_buffer_sliding_window_math(self):
        # 10 min window (600s), 2.5 min overlap (150s), step = 450s
        buf = RollingChunkBuffer(window_duration_sec=600.0, overlap_sec=150.0)
        self.assertEqual(buf.step_sec, 450.0)
        self.assertEqual(buf.current_window_start, 0.0)

        # Buffer is initially empty
        self.assertFalse(buf.has_ready_window())
        self.assertEqual(buf.get_buffered_span(), 0.0)

        # Create dummy chunk files
        chunk_files = []
        for i in range(12):  # 12 * 60s = 720s (12 mins)
            cf = self.test_dir / f"chunk_{i:03d}.mp4"
            cf.write_bytes(b"dummy_video_bytes")
            chunk_files.append(cf)
            buf.add_chunk(cf, start_time=i * 60.0, end_time=(i + 1) * 60.0)

        self.assertEqual(len(buf.chunks), 12)
        self.assertEqual(buf.get_buffered_span(), 720.0)
        # At 720s, window 0..600s is ready!
        self.assertTrue(buf.has_ready_window())

        # Advance window
        buf.advance()
        self.assertEqual(buf.current_window_start, 450.0)
        # Next window targets 450s..1050s. Latest is 720s, so not ready yet!
        self.assertFalse(buf.has_ready_window())

        # Prune chunks older than 450s (chunks 0..6 end at <= 420s)
        pruned = buf.prune_stale_chunks()
        self.assertGreater(pruned, 0)
        # Verify pruned files were actually deleted from disk
        for c in chunk_files[:pruned]:
            self.assertFalse(c.exists())

    def test_invalid_buffer_overlap_raises(self):
        # overlap >= window_duration must raise ValueError
        with self.assertRaises(ValueError):
            RollingChunkBuffer(window_duration_sec=300.0, overlap_sec=300.0)
        with self.assertRaises(ValueError):
            RollingChunkBuffer(window_duration_sec=300.0, overlap_sec=400.0)

    # ─────────────────────────────────────────────────────────────
    # 3. Deduplication Tests
    # ─────────────────────────────────────────────────────────────
    def test_clip_deduplication(self):
        dedup = ClipDeduplicator(max_overlap_fraction=0.35)

        # Register Clip #1 at stream offset 100s - 140s (40s duration)
        dummy_path = self.test_dir / "clip1.mp4"
        dummy_path.touch()
        dedup.register_clip(
            candidate_start=100.0,
            candidate_end=140.0,
            title="Clip 1",
            video_path=dummy_path,
        )

        self.assertEqual(dedup.total_clips(), 1)

        # Test Candidate A: completely distinct (200s - 240s) -> Not duplicate
        self.assertFalse(dedup.is_duplicate(200.0, 240.0))

        # Test Candidate B: exact duplicate (100s - 140s) -> DUPLICATE
        self.assertTrue(dedup.is_duplicate(100.0, 140.0))

        # Test Candidate C: heavy overlap (110s - 150s, 30s overlap out of 40s = 75%) -> DUPLICATE
        self.assertTrue(dedup.is_duplicate(110.0, 150.0))

        # Test Candidate D: slight boundary overlap (135s - 175s, 5s overlap out of 40s = 12.5% < 35%) -> Not duplicate
        self.assertFalse(dedup.is_duplicate(135.0, 175.0))

    # ─────────────────────────────────────────────────────────────
    # 4. End-to-End Real Video Concat via Buffer
    # ─────────────────────────────────────────────────────────────
    def test_buffer_assemble_window_with_real_video(self):
        # Slice docs/media/how_i_boost_clip_2.mp4 into 2 chunks and test assemble_window
        sample_video = PROJECT_ROOT / "docs" / "media" / "how_i_boost_clip_2.mp4"
        if not sample_video.exists():
            self.skipTest("Sample video how_i_boost_clip_2.mp4 not found")

        c1 = self.test_dir / "real_chunk_001.mp4"
        c2 = self.test_dir / "real_chunk_002.mp4"

        # Extract 2-second slices
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(sample_video), "-t", "2", "-c", "copy", str(c1)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(sample_video), "-ss", "2", "-t", "2", "-c", "copy", str(c2)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Buffer configured with 4s window
        buf = RollingChunkBuffer(window_duration_sec=4.0, overlap_sec=1.0)
        buf.add_chunk(c1, start_time=0.0, end_time=2.0)
        buf.add_chunk(c2, start_time=2.0, end_time=4.0)

        self.assertTrue(buf.has_ready_window())
        cand = buf.assemble_window(self.test_dir / "merged_windows")

        self.assertIsNotNone(cand)
        self.assertTrue(cand.merged_path.exists())
        self.assertGreater(cand.merged_path.stat().st_size, 50000)
        self.assertEqual(cand.window_index, 1)
        self.assertEqual(len(cand.source_chunks), 2)

    # ─────────────────────────────────────────────────────────────
    # 5. Recorder Lifecycle Test
    # ─────────────────────────────────────────────────────────────
    def test_recorder_initial_state_and_stop(self):
        rec = StreamRecorder(
            stream_url="https://example.com/fake_stream",
            output_dir=self.test_dir / "recorder_test",
            chunk_duration_sec=30,
        )
        self.assertFalse(rec.is_running())
        # Stopping a non-started recorder should be completely safe and not raise
        rec.stop()
        self.assertFalse(rec.is_running())


if __name__ == "__main__":
    unittest.main()
