"""
cli_runner.py — Terminal UI & Interactive Wizard for ClipFarming.

Provides clean ANSI terminal progress, interactive user prompts,
and graceful shutdown for the live stream clip farming engine.
"""

import os
import sys
import time
import signal
from pathlib import Path
from typing import Optional, Dict, Any

from .monitor import check_stream_status, poll_until_live, StreamStatus
from .coordinator import ClipFarmer


def sanitize_folder_name(name: str) -> str:
    import re
    first_part = re.split(r"\s*[|\-–—]\s*", name)[0].strip()
    target = first_part if len(first_part) >= 4 else name
    clean = re.sub(r"[\\/*?:\"<>|#%&{}\\<>*?/$!\'\":@+`|=()\[\].]", "", target).strip()
    clean = re.sub(r"\s+", "_", clean)
    return clean[:60] or "live_stream"


def run_farming_cli(
    target: str,
    from_start: Optional[bool] = None,
    max_clips: Optional[int] = None,
    aspect_ratio: str = "9:16",
    user_focus: Optional[str] = None,
):
    """
    Executes the terminal interactive ClipFarming flow.
    """
    print("\n" + "=" * 65)
    print("      ClippedAI — Autonomous Live Stream ClipFarming")
    print("=" * 65 + "\n")

    # 1. Resolve Target Stream & Status
    print(f"🔍 Inspecting target: {target}")
    status: StreamStatus = check_stream_status(target)

    if not status.is_live:
        if status.live_status == "is_upcoming":
            print(f"\n⏳ Stream is SCHEDULED: '{status.title}'")
            print("   Watching for broadcast to go live... (Press Ctrl+C to stop)")
            status = poll_until_live(
                target,
                poll_interval_sec=20.0,
                on_poll=lambda attempt, s: print(f"   [Poll #{attempt}] Status: {s.live_status}... waiting for stream start", end="\r"),
            )
            print()
        elif target.startswith("@") or "channel" in target or "/@" in target:
            print(f"\n📡 Channel monitor active for {target}")
            print("   Waiting for creator to start live stream... (Press Ctrl+C to stop)")
            status = poll_until_live(
                target,
                poll_interval_sec=25.0,
                on_poll=lambda attempt, s: print(f"   [Poll #{attempt}] Channel currently offline... checking every 25s", end="\r"),
            )
            print()
        else:
            print(f"\n⚠️  Target stream is not currently live (Status: {status.live_status}).")
            if status.raw_error:
                print(f"   Detail: {status.raw_error[:150]}")
            print("   Watching stream URL until it goes live... (Press Ctrl+C to abort)")
            status = poll_until_live(
                target,
                poll_interval_sec=20.0,
                on_poll=lambda attempt, s: print(f"   [Poll #{attempt}] Waiting for stream to start...", end="\r"),
            )
            print()

    if not status.is_live or not status.stream_url:
        print("\n❌ Could not connect to active live stream. Exiting.")
        return

    print(f"\n🔴 LIVE STREAM CONNECTED!")
    print(f"   Title:   {status.title or 'Live Stream'}")
    print(f"   Channel: {status.channel or 'Creator'}")
    print(f"   URL:     {status.stream_url}\n")

    # 2. Interactive Prompts if parameters not explicitly passed
    if from_start is None:
        print("The stream is currently live. Where would you like to start?")
        print("  [1] From now (Live Edge — record new content as it happens) [Default]")
        print("  [2] From the beginning (Rewind to start of stream DVR buffer)")
        choice = input("Choice [1/2] (default: 1): ").strip().lower()
        from_start = (choice == "2")

    mode_label = "Rewind to Beginning (DVR)" if from_start else "Live Edge (From Now)"
    print(f"   👉 Ingestion Mode: {mode_label}")

    if max_clips is None:
        raw_cap = input("Max clips to generate (Press Enter for Uncapped): ").strip()
        if raw_cap.isdigit() and int(raw_cap) > 0:
            max_clips = int(raw_cap)
            print(f"   👉 Clip Target: {max_clips} clips max")
        else:
            max_clips = 0
            print("   👉 Clip Target: Uncapped (Continuous Farming)")

    # 3. Setup Project Destinations
    clean_title = sanitize_folder_name(status.title or "live_stream")
    dest_dir = Path.cwd() / "clips" / clean_title
    assets_dir = dest_dir / "assets"
    dest_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "-" * 65)
    print("🌾 Starting Autonomous Farming Loop (Press Ctrl+C anytime to finish)")
    print(f"   Output Folder: {dest_dir}")
    print("-" * 65 + "\n")

    # 4. Event Handler for Live Feedback
    def on_farmer_event(event_type: str, data: Dict[str, Any]):
        timestamp = time.strftime("%H:%M:%S")
        if event_type == "chunk_added":
            span_m = data["buffered_span_sec"] / 60.0
            print(f"[{timestamp}] 📦 Buffered {span_m:.1f}m of stream (Chunk: {data['chunk']})", end="\r")
        elif event_type == "window_analyzing":
            start_m = data["stream_offset_start"] / 60.0
            dur_m = data["duration"] / 60.0
            print(f"\n[{timestamp}] 🧠 Analyzing 10m window #{data['window_index']} ({start_m:.1f}m - {start_m + dur_m:.1f}m of stream)...")
        elif event_type == "clip_generated":
            clip_num = data["clip_number"]
            title = data["title"]
            score = data.get("virality_score", "N/A")
            start_m = data["stream_start"] / 60.0
            end_m = data["stream_end"] / 60.0
            print(f"\n[{timestamp}] ✨ [CLIP #{clip_num} GENERATED!]")
            print(f"   Title:    {title}")
            print(f"   Virality: {score}/100")
            print(f"   Stream:   {start_m:.1f}m - {end_m:.1f}m ({data['duration']:.1f}s)")
            if data.get("video_path"):
                print(f"   File:     {data['video_path']}")
        elif event_type == "limit_reached":
            print(f"\n[{timestamp}] 🎯 Reached target limit of {data['total_clips']} clips! Concluding farm.")
        elif event_type == "finished":
            print(f"\n[{timestamp}] 🏁 Farming session concluded.")

    farmer = ClipFarmer(
        stream_url=status.stream_url,
        stream_title=status.title or "Live_Stream",
        from_start=from_start,
        max_clips=max_clips,
        window_duration_sec=600.0,
        overlap_sec=150.0,
        aspect_ratio=aspect_ratio,
        caption_style="hormozi",
        user_focus=user_focus,
        on_event=on_farmer_event,
    )

    # 5. Signal Handler for Clean Interruption
    def handle_sigint(sig, frame):
        print("\n\n🛑 Received stop signal (Ctrl+C). Gracefully flushing and wrapping up...")
        farmer.stop()

    orig_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, handle_sigint)

    try:
        farmed_clips = farmer.start_farming()
    finally:
        signal.signal(signal.SIGINT, orig_sigint)

    # 6. Final Summary Display
    print("\n" + "=" * 65)
    print("      ClipFarming Summary")
    print("=" * 65)
    print(f"Total Clips Farmed: {len(farmed_clips)}")
    print(f"Saved Directory:    {dest_dir}\n")

    for c in farmed_clips:
        print(f"  • Clip #{c['clip_number']}: {c['title']} (Virality: {c.get('virality_score')}/100)")
    print("=" * 65 + "\n")
