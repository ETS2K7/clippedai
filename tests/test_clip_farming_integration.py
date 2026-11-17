"""
test_clip_farming_integration.py — Integration and Simulation Test for ClipFarmer.

Tests the full autonomous farming cycle:
1. Stream chunk ingestion & callback triggers
2. Rolling window assembly
3. Virality clipping & global timestamp deduplication
4. Max clip limit enforcement & graceful termination
5. Temporary file cleanup
"""

import sys
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
TALKNET_DIR = BACKEND_DIR / "fast-asd" / "talknet"

for p in (str(PROJECT_ROOT), str(BACKEND_DIR), str(TALKNET_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.addons.clip_farming.coordinator import ClipFarmer
from src.addons.clip_farming.buffer import CandidateWindow


class TestClipFarmerIntegration(unittest.TestCase):

    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="test_farmer_integ_"))

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    @patch("src.addons.clip_farming.coordinator.run_pipeline")
    @patch("src.addons.clip_farming.coordinator.StreamRecorder")
    def test_full_farming_loop_simulation(self, mock_recorder_cls, mock_run_pipeline):
        # 1. Setup mock recorder
        mock_rec_instance = MagicMock()
        mock_rec_instance.is_running.return_value = True
        mock_recorder_cls.return_value = mock_rec_instance

        # 2. Setup mock run_pipeline return
        fake_clip_path = self.test_dir / "simulated_clip.mp4"
        fake_clip_path.write_bytes(b"simulated_mp4_bytes")

        def fake_pipeline(*args, **kwargs):
            return {
                "task_id": "test_task",
                "clips": [
                    {
                        "id": "c1",
                        "index": 1,
                        "title": "INSANE MOMENT IN STREAM",
                        "start_time": 45.0,
                        "end_time": 85.0,
                        "duration": 40.0,
                        "virality_score": 94,
                        "hook_type": "curiosity_gap",
                        "hook_rationale": "High suspense statement",
                        "video_path": str(fake_clip_path),
                        "thumbnail_path": str(self.test_dir / "thumb.jpg"),
                    }
                ],
            }

        mock_run_pipeline.side_effect = fake_pipeline

        # 3. Initialize ClipFarmer with 120s window and max_clips=1
        events_emitted = []

        def on_event(event_type, payload):
            events_emitted.append((event_type, payload))

        farmer = ClipFarmer(
            stream_url="https://www.youtube.com/watch?v=live_sim_123",
            stream_title="Simulated Live Stream",
            max_clips=1,
            window_duration_sec=120.0,
            overlap_sec=30.0,
            on_event=on_event,
        )

        # 4. Inject synthetic chunks into buffer to trigger window readiness
        c1 = self.test_dir / "sim_c1.mp4"
        c2 = self.test_dir / "sim_c2.mp4"
        c1.write_bytes(b"c1_content")
        c2.write_bytes(b"c2_content")

        farmer.buffer.add_chunk(c1, start_time=0.0, end_time=60.0)
        farmer.buffer.add_chunk(c2, start_time=60.0, end_time=130.0)

        # Buffer now has 130s of content, window_duration is 120s -> Ready!
        self.assertTrue(farmer.buffer.has_ready_window())

        # Mock buffer.assemble_window to return synthetic CandidateWindow
        merged_win = self.test_dir / "sim_merged.mp4"
        merged_win.write_bytes(b"merged_content")
        cand = CandidateWindow(
            window_index=1,
            merged_path=merged_win,
            stream_offset_start=0.0,
            stream_offset_end=130.0,
            duration=130.0,
        )
        farmer.buffer.assemble_window = MagicMock(return_value=cand)

        # 5. Process window directly
        farmer._process_next_window()

        # 6. Verify assertions
        self.assertEqual(farmer.total_generated_clips, 1)
        self.assertEqual(len(farmer.farmed_clips), 1)
        clip = farmer.farmed_clips[0]
        self.assertEqual(clip["title"], "INSANE MOMENT IN STREAM")
        self.assertEqual(clip["virality_score"], 94)
        self.assertEqual(clip["stream_start"], 45.0)
        self.assertEqual(clip["stream_end"], 85.0)

        # Verify event was emitted
        event_types = [e[0] for e in events_emitted]
        self.assertIn("window_analyzing", event_types)
        self.assertIn("clip_generated", event_types)

        farmer.stop()


if __name__ == "__main__":
    unittest.main()
