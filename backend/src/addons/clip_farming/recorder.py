"""
recorder.py — Real-time Live Stream Scraper and Chunking Engine.

Ingests a live YouTube stream (either live edge or retroactive from start)
and uses FFmpeg to segment it into timestamped, playable video chunks.
"""

import os
import sys
import time
import signal
import logging
import subprocess
import threading
from pathlib import Path
from typing import Optional, Callable, List, Dict, Any

logger = logging.getLogger("clip_farming.recorder")


def _find_ytdlp() -> str:
    from src.downloader import _find_ytdlp as base_find
    return base_find()


class StreamRecorder:
    """
    Manages continuous background ingestion of a live YouTube stream,
    segmenting the stream into discrete MP4 chunks (e.g. 60s each)
    and notifying listeners via callback as chunks become ready.
    """

    def __init__(
        self,
        stream_url: str,
        output_dir: Path,
        chunk_duration_sec: int = 60,
        from_start: bool = False,
        on_chunk_ready: Optional[Callable[[Path, float, float], None]] = None,
    ):
        self.stream_url = stream_url
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_duration_sec = chunk_duration_sec
        self.from_start = from_start
        self.on_chunk_ready = on_chunk_ready

        self.ytdlp_proc: Optional[subprocess.Popen] = None
        self.ffmpeg_proc: Optional[subprocess.Popen] = None
        self._stop_event = threading.Event()
        self._watcher_thread: Optional[threading.Thread] = None
        self._seen_chunks = set()

        self.csv_path = self.output_dir / "chunks.csv"
        self.ytdlp_log_path = self.output_dir / "ytdlp.log"
        self.ffmpeg_log_path = self.output_dir / "ffmpeg.log"
        self._ytdlp_log_file = None
        self._ffmpeg_log_file = None
        self.error_message: Optional[str] = None

    def start(self):
        """Spawns the yt-dlp -> ffmpeg pipeline in the background."""
        logger.info(
            "Starting live stream recorder: %s (from_start=%s, chunk=%ds)",
            self.stream_url,
            self.from_start,
            self.chunk_duration_sec,
        )

        ytdlp_bin = _find_ytdlp()
        ytdlp_cmd = [
            ytdlp_bin,
            "--no-playlist",
            "--format", "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
            "--extractor-args", "youtube:player_client=default,web",
            "-o", "-",  # stream directly to stdout
        ]
        if self.from_start:
            ytdlp_cmd.append("--live-from-start")
        ytdlp_cmd.append(self.stream_url)

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-i", "pipe:0",
            "-c", "copy",
            "-f", "segment",
            "-segment_time", str(self.chunk_duration_sec),
            "-reset_timestamps", "1",
            "-segment_list", str(self.csv_path),
            "-segment_list_type", "csv",
            str(self.output_dir / "chunk_%05d.mp4"),
        ]

        try:
            # Route stderr to log files on disk rather than OS pipe to prevent 64KB kernel buffer deadlocks
            self._ytdlp_log_file = open(self.ytdlp_log_path, "w", encoding="utf-8")
            self._ffmpeg_log_file = open(self.ffmpeg_log_path, "w", encoding="utf-8")

            self.ytdlp_proc = subprocess.Popen(
                ytdlp_cmd,
                stdout=subprocess.PIPE,
                stderr=self._ytdlp_log_file,
                bufsize=10**7,
            )

            self.ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=self.ytdlp_proc.stdout,
                stdout=subprocess.DEVNULL,
                stderr=self._ffmpeg_log_file,
            )

            # Allow ytdlp to receive SIGPIPE if ffmpeg exits
            if self.ytdlp_proc.stdout:
                self.ytdlp_proc.stdout.close()

            # Start thread to monitor chunks.csv and notify on new chunks
            self._watcher_thread = threading.Thread(
                target=self._watch_chunks,
                daemon=True,
                name="StreamChunkWatcher",
            )
            self._watcher_thread.start()

        except Exception as e:
            self.error_message = str(e)
            logger.exception("Failed to launch recorder processes")
            self.stop()
            raise

    def _watch_chunks(self):
        """Monitors chunks.csv for finalized chunks and triggers callbacks."""
        while not self._stop_event.is_set():
            if self.csv_path.exists():
                try:
                    with open(self.csv_path, "r", encoding="utf-8") as f:
                        lines = [line.strip() for line in f if line.strip()]

                    # In FFmpeg segment CSV, the last written line might still be active,
                    # but preceding lines are guaranteed to be fully closed and finalized.
                    # When FFmpeg finishes writing chunk N, it appends chunk N-1 to the CSV.
                    for line in lines:
                        parts = line.split(",")
                        if len(parts) >= 3:
                            chunk_name = parts[0].strip()
                            try:
                                start_t = float(parts[1].strip())
                                end_t = float(parts[2].strip())
                            except ValueError:
                                continue

                            chunk_file = self.output_dir / chunk_name
                            if chunk_name not in self._seen_chunks:
                                # Ensure file is on disk and non-empty
                                if chunk_file.exists() and chunk_file.stat().st_size > 5000:
                                    self._seen_chunks.add(chunk_name)
                                    logger.info(
                                        "New chunk ready: %s (%.1fs - %.1fs)",
                                        chunk_name,
                                        start_t,
                                        end_t,
                                    )
                                    if self.on_chunk_ready:
                                        try:
                                            self.on_chunk_ready(chunk_file, start_t, end_t)
                                        except Exception as cb_err:
                                            logger.warning("Error in on_chunk_ready callback: %s", cb_err)

                except Exception as e:
                    logger.debug("Error reading chunks.csv: %s", e)

            # Check if processes exited unexpectedly
            if self.ffmpeg_proc and self.ffmpeg_proc.poll() is not None:
                if not self._stop_event.is_set():
                    err_snippet = ""
                    if self.ffmpeg_log_path.exists():
                        try:
                            err_snippet = self.ffmpeg_log_path.read_text(encoding="utf-8")[-400:]
                        except Exception:
                            pass
                    logger.warning("FFmpeg recorder process exited with code %s: %s", self.ffmpeg_proc.returncode, err_snippet)
                break

            if self.ytdlp_proc and self.ytdlp_proc.poll() is not None:
                if not self._stop_event.is_set():
                    err_snippet = ""
                    if self.ytdlp_log_path.exists():
                        try:
                            err_snippet = self.ytdlp_log_path.read_text(encoding="utf-8")[-400:]
                        except Exception:
                            pass
                    logger.warning("yt-dlp recorder process exited with code %s: %s", self.ytdlp_proc.returncode, err_snippet)
                break

            time.sleep(1.0)

    def is_running(self) -> bool:
        if self._stop_event.is_set():
            return False
        if self.ffmpeg_proc and self.ffmpeg_proc.poll() is None:
            return True
        return False

    def stop(self):
        """Gracefully terminates yt-dlp and ffmpeg processes."""
        self._stop_event.set()
        logger.info("Stopping StreamRecorder...")

        for proc_name, proc in [("ffmpeg", self.ffmpeg_proc), ("yt-dlp", self.ytdlp_proc)]:
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except (subprocess.TimeoutExpired, OSError):
                    try:
                        proc.kill()
                    except OSError:
                        pass

        if self._watcher_thread and self._watcher_thread.is_alive():
            self._watcher_thread.join(timeout=2)

        # Close log file handles
        for f in (self._ffmpeg_log_file, self._ytdlp_log_file):
            if f:
                try:
                    f.close()
                except Exception:
                    pass

        logger.info("StreamRecorder stopped.")
