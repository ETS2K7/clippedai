"""
monitor.py — YouTube Live Stream & Channel Status Monitor.

Detects whether a given YouTube URL, channel link, or handle is currently live,
scheduled (upcoming), or offline. Supports polling until a stream starts.
"""

import json
import logging
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable
import threading

logger = logging.getLogger("clip_farming.monitor")


@dataclass
class StreamStatus:
    target: str
    is_live: bool
    live_status: str  # 'is_live', 'is_upcoming', 'was_live', 'not_live', 'offline'
    video_id: Optional[str] = None
    title: Optional[str] = None
    channel: Optional[str] = None
    stream_url: Optional[str] = None
    scheduled_start_time: Optional[float] = None
    raw_error: Optional[str] = None


def normalize_target_url(target: str) -> str:
    """
    Normalizes a YouTube URL, channel handle, or username into a live-inspectable URL.
    - '@Handle' -> 'https://www.youtube.com/@Handle/live'
    - 'https://www.youtube.com/@Handle' -> 'https://www.youtube.com/@Handle/live'
    - 'https://www.youtube.com/watch?v=...' -> unchanged
    """
    target = target.strip()
    if target.startswith("@"):
        return f"https://www.youtube.com/{target}/live"
    if re.match(r"^https?://(www\.)?youtube\.com/@[^/]+/?$", target):
        return f"{target.rstrip('/')}/live"
    if re.match(r"^https?://(www\.)?youtube\.com/(channel|c)/[^/]+/?$", target):
        return f"{target.rstrip('/')}/live"
    return target


def _find_ytdlp() -> str:
    from src.downloader import _find_ytdlp as base_find
    return base_find()


def check_stream_status(target: str) -> StreamStatus:
    """
    Queries YouTube metadata using yt-dlp to determine if the target is live or upcoming.
    """
    resolved_url = normalize_target_url(target)
    ytdlp_bin = _find_ytdlp()

    cmd = [
        ytdlp_bin,
        "--dump-json",
        "--no-playlist",
        "--skip-download",
        resolved_url,
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=25,
        )
    except subprocess.TimeoutExpired:
        return StreamStatus(
            target=target,
            is_live=False,
            live_status="offline",
            raw_error="Query timed out after 25s",
        )
    except Exception as e:
        return StreamStatus(
            target=target,
            is_live=False,
            live_status="offline",
            raw_error=str(e),
        )

    if proc.returncode != 0:
        err_lower = proc.stderr.lower()
        if "is not currently live" in err_lower or "offline" in err_lower:
            return StreamStatus(
                target=target,
                is_live=False,
                live_status="offline",
                raw_error=proc.stderr.strip()[-200:],
            )
        return StreamStatus(
            target=target,
            is_live=False,
            live_status="offline",
            raw_error=proc.stderr.strip()[-200:],
        )

    # Parse JSON output
    try:
        # If multiple lines are printed (e.g. warnings before JSON), find the valid JSON line
        data = None
        for line in reversed(proc.stdout.strip().split("\n")):
            line_s = line.strip()
            if line_s.startswith("{") and line_s.endswith("}"):
                try:
                    data = json.loads(line_s)
                    break
                except json.JSONDecodeError:
                    continue

        if not data:
            return StreamStatus(
                target=target,
                is_live=False,
                live_status="offline",
                raw_error="Failed to parse yt-dlp metadata JSON",
            )

        live_status = data.get("live_status", "")
        is_live = bool(data.get("is_live") or live_status == "is_live")
        video_id = data.get("id")
        title = data.get("title")
        channel = data.get("channel") or data.get("uploader")
        scheduled_start = data.get("release_timestamp") or data.get("timestamp")
        stream_url = f"https://www.youtube.com/watch?v={video_id}" if video_id else resolved_url

        return StreamStatus(
            target=target,
            is_live=is_live,
            live_status=live_status or ("is_live" if is_live else "not_live"),
            video_id=video_id,
            title=title,
            channel=channel,
            stream_url=stream_url,
            scheduled_start_time=float(scheduled_start) if scheduled_start else None,
        )
    except Exception as e:
        logger.exception("Error parsing live stream status")
        return StreamStatus(
            target=target,
            is_live=False,
            live_status="offline",
            raw_error=str(e),
        )


def poll_until_live(
    target: str,
    poll_interval_sec: float = 30.0,
    stop_event: Optional[threading.Event] = None,
    on_poll: Optional[Callable[[int, StreamStatus], None]] = None,
) -> StreamStatus:
    """
    Continuously polls target until it is actively live or stop_event is set.
    """
    attempt = 1
    while True:
        if stop_event and stop_event.is_set():
            return StreamStatus(
                target=target,
                is_live=False,
                live_status="offline",
                raw_error="Polling cancelled by user",
            )

        status = check_stream_status(target)
        if on_poll:
            try:
                on_poll(attempt, status)
            except Exception:
                pass

        if status.is_live:
            logger.info("Stream is LIVE: %s (%s)", status.title, status.stream_url)
            return status

        # Wait for next poll interval with early exit support
        wait_until = time.time() + poll_interval_sec
        while time.time() < wait_until:
            if stop_event and stop_event.is_set():
                break
            time.sleep(0.5)

        attempt += 1
