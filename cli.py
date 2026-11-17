#!/usr/bin/env python3
import os
import sys
import re
import time
import shutil
import uuid
import json
import subprocess
from pathlib import Path
from typing import Dict, Any

# Ensure project root and backend modules are in sys.path
ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
TALKNET_DIR = BACKEND_DIR / "fast-asd" / "talknet"

# Auto-reexec with local virtualenv if available
venv_python = ROOT_DIR / "venv" / "bin" / "python3"
if venv_python.exists() and sys.executable != str(venv_python):
    os.execv(str(venv_python), [str(venv_python)] + sys.argv)

for path in (str(BACKEND_DIR), str(TALKNET_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.downloader import extract_youtube_id
from src.pipeline import run_pipeline


def sanitize_filename(name: str) -> str:
    """Sanitizes a string for use as a folder or file name."""
    if "/" in name or "\\" in name or "." in name:
        name = Path(name).stem
    # Strip common channel suffixes like '|', ' - ', or '–'
    first_part = re.split(r"\s*[|\-–—]\s*", name)[0].strip()
    target = first_part if len(first_part) >= 4 else name
    clean = re.sub(r"[\\/*?:\"<>|#%&{}\\<>*?/$!\'\":@+`|=()\[\].]", "", target).strip()
    clean = re.sub(r"\s+", "_", clean)
    clean = re.sub(r"_+", "_", clean).strip("_")
    return clean[:60] or "video"


def get_video_title(video_source: str, is_youtube: bool) -> str:
    """Gets human-readable title for the video source."""
    if not is_youtube:
        return Path(video_source).stem
    yt_id = extract_youtube_id(video_source)
    if yt_id:
        cache_info = ROOT_DIR / "storage" / "sources" / f"yt_{yt_id}" / "original.info.json"
        if cache_info.exists():
            try:
                with open(cache_info, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if data.get("title"):
                        return data["title"]
            except Exception:
                pass
        try:
            from src.downloader import _find_ytdlp
            cmd = [_find_ytdlp(), "--no-playlist", "--print", "title", video_source]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass
        return f"yt_{yt_id}"
    return "video"



def write_seo_summary(assets_dir: Path, clips: list):
    """Writes a human-readable text file with social media copy and hashtags."""
    summary_path = assets_dir / "seo_summary.txt"
    lines = [
        "=" * 60,
        "  CLIPPEDAI — CREATOR DISTRIBUTION PACK",
        "=" * 60,
        "",
    ]

    for clip in clips:
        lines.append(f"--- CLIP {clip['index']}: {clip['title']} ---")
        lines.append(f"Virality Score: {clip['virality_score']}/100")
        lines.append(f"Hook Type:      {clip['hook_type'].replace('_', ' ').title()}")
        lines.append(f"Duration:       {clip['duration']}s")
        lines.append(f"Hook Rationale: {clip['hook_rationale']}")
        lines.append("")

        seo = clip.get("seo_pack", {})

        # YouTube Shorts
        yt = seo.get("youtube_shorts", {})
        lines.append("[ YouTube Shorts ]")
        lines.append("Title Options:")
        for t in yt.get("title_options", []):
            lines.append(f"  • {t}")
        lines.append("Description:")
        lines.append(yt.get("description", ""))
        lines.append(f"Tags: {', '.join(yt.get('tags', []))}")
        lines.append("")

        # TikTok
        tt = seo.get("tiktok", {})
        lines.append("[ TikTok ]")
        lines.append(f"Caption: {tt.get('caption', '')}")
        lines.append(f"Sound:   {tt.get('recommended_sound', '')}")
        lines.append(f"Tags:    {' '.join('#' + t.lstrip('#') for t in tt.get('hashtags', []))}")
        lines.append("")

        # Instagram Reels
        reels = seo.get("instagram_reels", {})
        lines.append("[ Instagram Reels ]")
        lines.append(f"Caption: {reels.get('caption', '')}")
        lines.append(f"CTA:     {reels.get('call_to_action', '')}")
        lines.append(f"Tags:    {' '.join('#' + t.lstrip('#') for t in reels.get('hashtags', []))}")
        lines.append("\n" + "=" * 60 + "\n")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    print("\n" + "=" * 60)
    print("      ClippedAI — Video Clipping & Channel Automation CLI")
    print("=" * 60 + "\n")

    import argparse
    parser = argparse.ArgumentParser(description="ClippedAI — Video Clipping & Channel Automation CLI")
    parser.add_argument("source", nargs="?", default=None, help="YouTube URL or local video file path")
    parser.add_argument("--url", dest="url", default=None, help="YouTube URL or local video file path")
    parser.add_argument("--aspect-ratio", choices=["9:16", "original"], default=None, help="Aspect ratio (9:16 or original)")
    parser.add_argument("--no-clip", "--full-video", dest="full_video", action="store_true", default=False, help="Process full video without clipping")
    parser.add_argument("--focus", default=None, help="Specific moment or keyword to prioritize")
    parser.add_argument("--farm", dest="farm_target", default=None, help="YouTube live stream URL or channel handle for automated ClipFarming")
    parser.add_argument("--farm-channel", dest="farm_channel", default=None, help="Monitor a creator/channel until they go live")
    parser.add_argument("--from-start", dest="from_start", action="store_true", default=None, help="Rewind to beginning of live stream (DVR buffer)")
    parser.add_argument("--max-clips", dest="max_clips", type=int, default=None, help="Max clips to farm before stopping (default: uncapped)")
    cli_args, _ = parser.parse_known_args()

    # Check if ClipFarming mode is explicitly invoked via CLI flag
    farm_target = cli_args.farm_channel or cli_args.farm_target
    if farm_target:
        from src.addons.clip_farming.cli_runner import run_farming_cli
        run_farming_cli(
            target=farm_target,
            from_start=cli_args.from_start,
            max_clips=cli_args.max_clips,
            aspect_ratio=cli_args.aspect_ratio or "9:16",
            user_focus=cli_args.focus,
        )
        return

    # 1. Resolve Video Source (via flag/arg or interactive prompt)
    initial_source = cli_args.url or cli_args.source
    video_source = None
    is_youtube = False

    while True:
        if initial_source:
            raw_input = initial_source
            initial_source = None
        else:
            raw_input = input("Enter YouTube URL or local video file path: ").strip()

        cleaned_source = raw_input.strip("\"' ")
        if not cleaned_source:
            print("❌ Input cannot be empty. Please try again.\n")
            continue

        if cleaned_source.startswith("@") or "/live" in cleaned_source:
            from src.addons.clip_farming.cli_runner import run_farming_cli
            run_farming_cli(
                target=cleaned_source,
                from_start=cli_args.from_start,
                max_clips=cli_args.max_clips,
                aspect_ratio=cli_args.aspect_ratio or "9:16",
                user_focus=cli_args.focus,
            )
            return

        if extract_youtube_id(cleaned_source):
            video_source = cleaned_source
            is_youtube = True
            break

        # Check direct path, tilde expansion, and auto-append common video extensions
        candidate = None
        paths_to_check = [cleaned_source, os.path.expanduser(cleaned_source)]
        if not os.path.isabs(cleaned_source):
            paths_to_check.extend([str(ROOT_DIR / cleaned_source), str(Path.cwd() / cleaned_source)])

        for p in paths_to_check:
            if os.path.isfile(p):
                candidate = p
                break
            for ext in [".mov", ".mp4", ".mkv", ".webm", ".avi", ".m4v"]:
                if os.path.isfile(p + ext):
                    candidate = p + ext
                    break
            if candidate:
                break

        if candidate:
            video_source = os.path.abspath(candidate)
            is_youtube = False
            print(f"🎬 Resolved local video: {video_source}")
            break
        else:
            print(f"❌ File not found or invalid YouTube URL: {cleaned_source}")
            print("   Please provide a valid file path (e.g. test_video.mov) or YouTube link.\n")

    # 2. Aspect Ratio: CLI argument or interactive prompt
    if cli_args.aspect_ratio:
        aspect_ratio = cli_args.aspect_ratio
        print(f"\n📐 Aspect Ratio: {aspect_ratio}")
    else:
        print("\nDo you want to keep the video's original aspect ratio?")
        print("  [1] No  — Convert to 9:16 Vertical (Shorts, Reels, TikTok) [Default]")
        print("  [2] Yes — Keep Original Aspect Ratio (e.g. 16:9 Widescreen)")
        ar_choice = input("Choice [1/2] (default: 1): ").strip().lower()
        if ar_choice in ("2", "y", "yes", "orig", "original", "wide", "widescreen"):
            aspect_ratio = "original"
            print("  👉 Selected: Keep Original Aspect Ratio")
        else:
            aspect_ratio = "9:16"
            print("  👉 Selected: Convert to 9:16 Vertical")

    # 3. Clipping Mode: CLI argument or interactive prompt
    if cli_args.full_video:
        clip_video = False
        print("✂️  Clipping Mode: Full Video (No clipping)")
    else:
        print("\nDo you want the video to be clipped?")
        print("  [1] Yes — AI Viral Clipping (Extract top engaging moments) [Default]")
        print("  [2] No  — Full Video (Process full video with subtitles, no clipping)")
        clip_choice = input("Choice [1/2] (default: 1): ").strip().lower()
        if clip_choice in ("2", "n", "no", "full", "full video", "noclipping", "no clipping"):
            clip_video = False
            print("  👉 Selected: Full Video (No clipping)")
        else:
            clip_video = True
            print("  👉 Selected: AI Viral Clipping")

    # 4. Subtitle Style
    caption_style = "hormozi"
    print("\nSubtitle Style: Hormozi (Bold alternating yellow/green neon highlight)")

    # 5. Prompt for Keyword / Focus (Optional, for AI clipping)
    user_focus = cli_args.focus
    if clip_video and user_focus is None:
        focus_input = input("Specific moment or keyword to prioritize (press Enter to skip): ").strip()
        user_focus = focus_input if focus_input else None

    # 6. Prepare Destination Folder inside clips/
    clips_base_dir = ROOT_DIR / "clips"
    clips_base_dir.mkdir(parents=True, exist_ok=True)

    task_id = f"yt_{extract_youtube_id(video_source)}" if is_youtube else sanitize_filename(Path(video_source).stem)
    video_title = get_video_title(video_source, is_youtube)
    folder_name = sanitize_filename(video_title)

    output_subfolder = clips_base_dir / folder_name
    is_overwrite = output_subfolder.exists() and any(output_subfolder.iterdir())
    output_subfolder.mkdir(parents=True, exist_ok=True)

    print("\n" + "-" * 60)
    print(f"🚀 Starting Video Pipeline [Task: {task_id}]")
    print(f"📁 Output Folder: {output_subfolder.relative_to(ROOT_DIR)}" + (" (overwriting existing clips)" if is_overwrite else ""))
    ar_desc = "Original Aspect Ratio" if aspect_ratio == "original" else "9:16 Vertical (Shorts/Reels/TikTok)"
    clip_desc = "AI Viral Clipping" if clip_video else "Full Video (No clipping)"
    print(f"📐 Aspect Ratio:  {ar_desc}")
    print(f"✂️  Clipping Mode: {clip_desc}")
    print("🎨 Caption Style: Hormozi (Bold alternating yellow/green neon highlight)")
    if user_focus:
        print(f"🎯 Target Focus:  '{user_focus}'")
    print("-" * 60 + "\n")

    # Progress reporting in terminal
    def cli_progress(stage: str, message: str, percent: int):
        bar_len = 24
        filled = int(bar_len * (percent / 100.0))
        bar = "█" * filled + "░" * (bar_len - filled)
        sys.stdout.write(f"\r[{bar}] {percent:3d}% | {message[:60]:<60}")
        sys.stdout.flush()
        if percent >= 100 or stage == "completed":
            sys.stdout.write("\n")

    # 7. Run Pipeline
    try:
        pipeline_result = run_pipeline(
            video_source=video_source,
            task_id=task_id,
            aspect_ratio=aspect_ratio,
            clip_video=clip_video,
            caption_style=caption_style,
            user_focus=user_focus,
            burn_subtitles=True,
            on_progress=cli_progress,
        )
    except Exception as e:
        print(f"\n\n❌ Pipeline Error: {e}")
        sys.exit(1)

    # 8. Copy Deliverables to Destination Subfolder
    source_title = pipeline_result.get("source_title")
    if source_title:
        refined_folder_name = sanitize_filename(source_title)
        if refined_folder_name != folder_name and not any(output_subfolder.iterdir()):
            try:
                output_subfolder.rmdir()
            except Exception:
                pass
            output_subfolder = clips_base_dir / refined_folder_name
            output_subfolder.mkdir(parents=True, exist_ok=True)

    assets_subfolder = output_subfolder / "assets"
    assets_subfolder.mkdir(parents=True, exist_ok=True)

    generated_clips = pipeline_result.get("clips", [])
    final_clips_info = []

    for clip in generated_clips:
        idx = clip["index"]

        # Copy final video clip
        dest_video = output_subfolder / f"clip_{idx}.mp4"
        shutil.copy2(clip["video_path"], dest_video)

        # Copy thumbnail to assets/
        if clip.get("thumbnail_path") and os.path.exists(clip["thumbnail_path"]):
            dest_thumb = assets_subfolder / f"clip_{idx}_thumb.jpg"
            shutil.copy2(clip["thumbnail_path"], dest_thumb)

        final_clips_info.append({
            **clip,
            "dest_video": str(dest_video),
        })

    # Save social media copy and hashtags into assets/
    write_seo_summary(assets_subfolder, generated_clips)

    # 9. Print Completion Summary Table
    print("\n" + "=" * 60)
    print("                 PIPELINE COMPLETE! 🎉")
    print("=" * 60)
    print(f"Source:   {pipeline_result.get('source_title')}")
    print(f"Duration: {pipeline_result.get('total_duration')}s | Processed in: {pipeline_result.get('elapsed_seconds')}s")
    print(f"Output:   {output_subfolder.resolve()}\n")

    print(f"{'#':<3} {'Virality':<12} {'Hook Type':<20} {'Duration':<10} {'Title'}")
    print("-" * 75)
    for c in final_clips_info:
        score_badge = f"{c['virality_score']}/100 🔥"
        hook_name = c['hook_type'].replace('_', ' ').title()
        dur_str = f"{c['duration']}s"
        title_trunc = c['title'][:32] + ("..." if len(c['title']) > 32 else "")
        print(f"{c['index']:<3} {score_badge:<12} {hook_name:<20} {dur_str:<10} {title_trunc}")

    print("-" * 75)
    clips_label = "clips" if len(final_clips_info) > 1 else "video"
    print(f"\nAll {clips_label} saved to:")
    print(f"👉 {output_subfolder.resolve()}\n")
    print(f"Thumbnails and SEO pack saved to:")
    print(f"📁 {assets_subfolder.resolve()}\n")
    print(f"To view files in Finder, run: open '{output_subfolder.resolve()}'")
    print(f"To view visual documentation, run: open 'docs/index.html'\n")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n\nOperation cancelled. Exiting.")
        sys.exit(0)
