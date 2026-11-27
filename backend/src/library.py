"""
Library management, project export, SEO summary parsing, and system diagnostics
for the ClippedAI desktop application and API server.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from config import (
    ASD_CACHE_DIR,
    AUDIO_CACHE_DIR,
    BACKEND_DIR,
    SOURCES_CACHE_DIR,
    STORAGE_DIR,
    TRANSCRIPTS_CACHE_DIR,
    VIRALITY_CACHE_DIR,
    get_logger,
)

logger = get_logger(__name__)

ALLOWED_API_KEYS = (
    "ASSEMBLYAI_KEY",
    "GEMINI_API_KEY",
    "GROQ_KEY",
    "OPENROUTER_KEY",
)

CACHE_BUCKETS: Dict[str, Path] = {
    "sources": SOURCES_CACHE_DIR,
    "audio": AUDIO_CACHE_DIR,
    "transcripts": TRANSCRIPTS_CACHE_DIR,
    "virality": VIRALITY_CACHE_DIR,
    "asd": ASD_CACHE_DIR,
}


def sanitize_project_name(name: str) -> str:
    """Sanitizes a title or filename into a safe, clean directory name."""
    if "/" in name or "\\" in name or "." in name:
        name = Path(name).stem
    first_part = re.split(r"\s*[|\-–—]\s*", name)[0].strip()
    target = first_part if len(first_part) >= 4 else name
    clean = re.sub(r"[\\/*?:\"<>|#%&{}$!'@+`|=()\[\].]", "", target).strip()
    clean = re.sub(r"\s+", "_", clean)
    clean = re.sub(r"_+", "_", clean).strip("_")
    return clean[:60] or "video"


def _url_join_clips(*parts: str) -> str:
    encoded = "/".join(quote(part, safe="") for part in parts)
    return f"/clips/{encoded}"


def _format_display_title(slug: str) -> str:
    return re.sub(r"_+", " ", slug).strip() or slug


def _parse_single_clip_block(block: str) -> Optional[Dict[str, Any]]:
    header_match = re.search(r"^---\s*CLIP\s+(\d+):\s*(.+?)\s*---$", block, re.MULTILINE)
    if not header_match:
        return None

    index = int(header_match.group(1))
    title = header_match.group(2).strip()

    score_match = re.search(r"^Virality Score:\s*(\d+)\s*/\s*100", block, re.MULTILINE)
    hook_type_match = re.search(r"^Hook Type:\s*(.+)$", block, re.MULTILINE)
    duration_match = re.search(r"^Duration:\s*([\d.]+)s?", block, re.MULTILINE)
    rationale_match = re.search(
        r"^Hook Rationale:\s*(.+?)(?=\n\s*\n|\[ YouTube Shorts \])",
        block,
        re.MULTILINE | re.DOTALL,
    )

    yt_block = _extract_section(block, "[ YouTube Shorts ]", "[ TikTok ]")
    tt_block = _extract_section(block, "[ TikTok ]", "[ Instagram Reels ]")
    ig_block = _extract_section(block, "[ Instagram Reels ]", None)

    yt_titles = [
        line.lstrip("•*- ").strip()
        for line in _extract_subsection(yt_block, "Title Options:", "Description:").splitlines()
        if line.strip()
    ]
    yt_desc = _extract_subsection(yt_block, "Description:", "Tags:").strip()
    yt_tags_raw = _extract_after(yt_block, "Tags:").strip()
    yt_tags = [t.strip() for t in yt_tags_raw.split(",") if t.strip()]

    tt_caption = _extract_subsection(tt_block, "Caption:", "Sound:").strip()
    tt_sound = _extract_subsection(tt_block, "Sound:", "Tags:").strip()
    tt_tags_raw = _extract_after(tt_block, "Tags:").strip()
    tt_hashtags = [t.strip().lstrip("#") for t in tt_tags_raw.split() if t.strip()]

    ig_caption = _extract_subsection(ig_block, "Caption:", "CTA:").strip()
    ig_cta = _extract_subsection(ig_block, "CTA:", "Tags:").strip()
    ig_tags_raw = _extract_after(ig_block, "Tags:").strip()
    ig_hashtags = [t.strip().lstrip("#") for t in ig_tags_raw.split() if t.strip()]

    return {
        "index": index,
        "title": title,
        "virality_score": int(score_match.group(1)) if score_match else 0,
        "hook_type": hook_type_match.group(1).strip() if hook_type_match else "highlight",
        "duration": float(duration_match.group(1)) if duration_match else 0.0,
        "hook_rationale": rationale_match.group(1).strip() if rationale_match else "",
        "seo_pack": {
            "youtube_shorts": {
                "title_options": yt_titles,
                "description": yt_desc,
                "tags": yt_tags,
            },
            "tiktok": {
                "caption": tt_caption,
                "recommended_sound": tt_sound,
                "hashtags": tt_hashtags,
            },
            "instagram_reels": {
                "caption": ig_caption,
                "call_to_action": ig_cta,
                "hashtags": ig_hashtags,
            },
        },
    }


def _extract_section(text: str, start_marker: str, end_marker: Optional[str]) -> str:
    start_idx = text.find(start_marker)
    if start_idx == -1:
        return ""
    start_idx += len(start_marker)
    if end_marker:
        end_idx = text.find(end_marker, start_idx)
        return text[start_idx:end_idx] if end_idx != -1 else text[start_idx:]
    return text[start_idx:]


def _extract_subsection(text: str, start_label: str, end_label: str) -> str:
    start_idx = text.find(start_label)
    if start_idx == -1:
        return ""
    start_idx += len(start_label)
    end_idx = text.find(end_label, start_idx)
    return text[start_idx:end_idx] if end_idx != -1 else text[start_idx:]


def _extract_after(text: str, label: str) -> str:
    start_idx = text.find(label)
    if start_idx == -1:
        return ""
    rest = text[start_idx + len(label) :]
    return rest.splitlines()[0] if rest else ""


def parse_seo_summary(summary_path: Path) -> Dict[int, Dict[str, Any]]:
    """Parses a CLI-generated seo_summary.txt into structured metadata keyed by clip index."""
    if not summary_path.exists():
        return {}
    try:
        content = summary_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        logger.warning("Failed reading %s: %s", summary_path, exc)
        return {}

    parsed: Dict[int, Dict[str, Any]] = {}
    blocks = re.split(r"(?=^---\s*CLIP\s+\d+:)", content, flags=re.MULTILINE)
    for block in blocks:
        item = _parse_single_clip_block(block.strip())
        if item:
            parsed[item["index"]] = item
    return parsed


def write_seo_summary(assets_dir: Path, clips: List[Dict[str, Any]]) -> Path:
    """Writes human-readable seo_summary.txt matching cli.py's creator distribution format."""
    summary_path = assets_dir / "seo_summary.txt"
    lines = [
        "=" * 60,
        "  CLIPPEDAI — CREATOR DISTRIBUTION PACK",
        "=" * 60,
        "",
    ]

    for clip in clips:
        lines.append(f"--- CLIP {clip['index']}: {clip['title']} ---")
        lines.append(f"Virality Score: {clip.get('virality_score', 0)}/100")
        lines.append(f"Hook Type:      {str(clip.get('hook_type', 'highlight')).replace('_', ' ').title()}")
        lines.append(f"Duration:       {clip.get('duration', 0)}s")
        lines.append(f"Hook Rationale: {clip.get('hook_rationale', '')}")
        lines.append("")

        seo = clip.get("seo_pack", {})
        yt = seo.get("youtube_shorts", {})
        lines.append("[ YouTube Shorts ]")
        lines.append("Title Options:")
        for t in yt.get("title_options", []):
            lines.append(f"  • {t}")
        lines.append("Description:")
        lines.append(yt.get("description", ""))
        lines.append(f"Tags: {', '.join(yt.get('tags', []))}")
        lines.append("")

        tt = seo.get("tiktok", {})
        lines.append("[ TikTok ]")
        lines.append(f"Caption: {tt.get('caption', '')}")
        lines.append(f"Sound:   {tt.get('recommended_sound', '')}")
        lines.append(f"Tags:    {' '.join('#' + str(t).lstrip('#') for t in tt.get('hashtags', []))}")
        lines.append("")

        reels = seo.get("instagram_reels", {})
        lines.append("[ Instagram Reels ]")
        lines.append(f"Caption: {reels.get('caption', '')}")
        lines.append(f"CTA:     {reels.get('call_to_action', '')}")
        lines.append(f"Tags:    {' '.join('#' + str(t).lstrip('#') for t in reels.get('hashtags', []))}")
        lines.append("\n" + "=" * 60 + "\n")

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def export_result_to_clips_dir(result: Dict[str, Any], clips_root: Path) -> Dict[str, Any]:
    """
    Copies finished pipeline artifacts into clips/<ProjectSlug>/ (matching cli.py),
    writes assets/seo_summary.txt and assets/metadata.json, and returns the exported metadata.
    """
    clips_root.mkdir(parents=True, exist_ok=True)
    source_title = result.get("source_title") or "Untitled Video"
    slug = sanitize_project_name(source_title)
    dest_dir = clips_root / slug
    assets_dir = dest_dir / "assets"
    dest_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    exported_clips: List[Dict[str, Any]] = []
    for clip in result.get("clips", []):
        idx = clip["index"]
        clip_entry = dict(clip)

        vid_src = clip.get("video_path")
        if vid_src and Path(vid_src).exists():
            vid_dst = dest_dir / f"clip_{idx}.mp4"
            shutil.copy2(vid_src, vid_dst)
            clip_entry["video_path"] = str(vid_dst)
            clip_entry["video_url"] = _url_join_clips(slug, f"clip_{idx}.mp4")
            clip_entry["file_size_bytes"] = vid_dst.stat().st_size

        thumb_src = clip.get("thumbnail_path")
        if thumb_src and Path(thumb_src).exists():
            thumb_dst = assets_dir / f"clip_{idx}_thumb.jpg"
            shutil.copy2(thumb_src, thumb_dst)
            clip_entry["thumbnail_path"] = str(thumb_dst)
            clip_entry["thumbnail_url"] = _url_join_clips(slug, "assets", f"clip_{idx}_thumb.jpg")

        for sub_key, ext in (("ass_path", "ass"), ("srt_path", "srt")):
            sub_src = clip.get(sub_key)
            if sub_src and Path(sub_src).exists():
                sub_dst = assets_dir / f"clip_{idx}_subtitles.{ext}"
                shutil.copy2(sub_src, sub_dst)
                clip_entry[sub_key] = str(sub_dst)
                clip_entry[sub_key.replace("_path", "_url")] = _url_join_clips(
                    slug, "assets", f"clip_{idx}_subtitles.{ext}"
                )

        exported_clips.append(clip_entry)

    write_seo_summary(assets_dir, exported_clips)

    metadata = {
        "slug": slug,
        "title": source_title,
        "task_id": result.get("task_id"),
        "aspect_ratio": result.get("aspect_ratio", "9:16"),
        "clip_video": result.get("clip_video", True),
        "total_duration": result.get("total_duration", 0.0),
        "elapsed_seconds": result.get("elapsed_seconds", 0.0),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "clips": exported_clips,
    }
    (assets_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "slug": slug,
        "project_dir": str(dest_dir),
        "assets_dir": str(assets_dir),
        "clips": exported_clips,
    }


def append_clip_to_library_project(
    source_title: str,
    clip: Dict[str, Any],
    aspect_ratio: str,
    clips_root: Path,
    slug_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Appends a single newly rendered clip (e.g. from Live Watch) into
    clips/<ProjectSlug>/, assigning the next sequential clip index and
    updating assets/metadata.json + assets/seo_summary.txt atomically.
    """
    clips_root.mkdir(parents=True, exist_ok=True)
    slug = slug_override or sanitize_project_name(source_title or "Live Stream")
    dest_dir = clips_root / slug
    assets_dir = dest_dir / "assets"
    dest_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    meta_path = assets_dir / "metadata.json"
    existing_meta: Dict[str, Any] = {}
    existing_clips: List[Dict[str, Any]] = []
    if meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_clips = list(existing_meta.get("clips", []))
        except Exception:
            existing_meta = {}
            existing_clips = []

    used_indices = {int(c.get("index", 0)) for c in existing_clips}
    for p in dest_dir.glob("clip_*.mp4"):
        m = re.match(r"clip_(\d+)\.mp4$", p.name)
        if m:
            used_indices.add(int(m.group(1)))
    next_idx = (max(used_indices) + 1) if used_indices else 1

    clip_entry = dict(clip)
    clip_entry["index"] = next_idx
    clip_entry["id"] = clip.get("id") or f"{slug}_{next_idx}"

    vid_src = clip.get("video_path")
    if vid_src and Path(vid_src).exists():
        vid_dst = dest_dir / f"clip_{next_idx}.mp4"
        shutil.copy2(vid_src, vid_dst)
        clip_entry["video_path"] = str(vid_dst)
        clip_entry["video_url"] = _url_join_clips(slug, f"clip_{next_idx}.mp4")
        clip_entry["file_size_bytes"] = vid_dst.stat().st_size

    thumb_src = clip.get("thumbnail_path")
    if thumb_src and Path(thumb_src).exists():
        thumb_dst = assets_dir / f"clip_{next_idx}_thumb.jpg"
        shutil.copy2(thumb_src, thumb_dst)
        clip_entry["thumbnail_path"] = str(thumb_dst)
        clip_entry["thumbnail_url"] = _url_join_clips(slug, "assets", f"clip_{next_idx}_thumb.jpg")

    for sub_key, ext in (("ass_path", "ass"), ("srt_path", "srt")):
        sub_src = clip.get(sub_key)
        if sub_src and Path(sub_src).exists():
            sub_dst = assets_dir / f"clip_{next_idx}_subtitles.{ext}"
            shutil.copy2(sub_src, sub_dst)
            clip_entry[sub_key] = str(sub_dst)
            clip_entry[sub_key.replace("_path", "_url")] = _url_join_clips(
                slug, "assets", f"clip_{next_idx}_subtitles.{ext}"
            )

    all_clips = existing_clips + [clip_entry]
    write_seo_summary(assets_dir, all_clips)

    metadata = {
        "slug": slug,
        "title": existing_meta.get("title") or source_title,
        "task_id": existing_meta.get("task_id") or f"live_{slug}",
        "aspect_ratio": aspect_ratio,
        "clip_video": True,
        "total_duration": float(existing_meta.get("total_duration", 0.0)) + float(clip_entry.get("duration", 0.0)),
        "elapsed_seconds": float(clip_entry.get("elapsed_seconds", 0.0)),
        "created_at": existing_meta.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "clips": all_clips,
    }
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "slug": slug,
        "clip": clip_entry,
        "clip_count": len(all_clips),
    }


def scan_library(clips_root: Path) -> List[Dict[str, Any]]:
    """Scans clips/ directory and returns structured project collections sorted newest first."""
    if not clips_root.exists():
        return []

    projects: List[Dict[str, Any]] = []
    for entry in clips_root.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue

        slug = entry.name
        assets_dir = entry / "assets"
        meta_file = assets_dir / "metadata.json"
        seo_file = assets_dir / "seo_summary.txt"

        stored_meta: Dict[str, Any] = {}
        if meta_file.exists():
            try:
                stored_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed parsing metadata.json in %s: %s", slug, exc)

        parsed_seo = parse_seo_summary(seo_file)
        stored_clips_by_idx = {
            c.get("index"): c for c in stored_meta.get("clips", []) if isinstance(c, dict)
        }

        video_files_by_idx = {
            _extract_clip_number(p.stem): p
            for p in entry.glob("clip_*.mp4")
            if p.is_file()
        }
        all_indices = sorted(
            set(video_files_by_idx.keys())
            | {
                int(idx)
                for idx, c in stored_clips_by_idx.items()
                if isinstance(idx, int) and c.get("drive_file_id")
            }
        )
        if not all_indices:
            continue

        clips: List[Dict[str, Any]] = []
        latest_mtime = entry.stat().st_mtime
        total_size = 0

        for idx in all_indices:
            vpath = video_files_by_idx.get(idx)
            meta_clip = stored_clips_by_idx.get(idx, {})
            seo_clip = parsed_seo.get(idx, {})

            if vpath is not None:
                stat = vpath.stat()
                clip_size = stat.st_size
                total_size += clip_size
                latest_mtime = max(latest_mtime, stat.st_mtime)
                video_url = _url_join_clips(slug, vpath.name)
                video_path_str = str(vpath.resolve())
            else:
                clip_size = int(meta_clip.get("file_size_bytes") or 0)
                total_size += clip_size
                drive_fid = meta_clip.get("drive_file_id")
                video_url = f"/api/gdrive/file/{drive_fid}" if drive_fid else ""
                video_path_str = meta_clip.get("video_path") or ""

            thumb_file = assets_dir / f"clip_{idx}_thumb.jpg"
            ass_file = assets_dir / f"clip_{idx}_subtitles.ass"
            srt_file = assets_dir / f"clip_{idx}_subtitles.srt"

            clips.append({
                "id": meta_clip.get("id") or f"{slug}_{idx}",
                "index": idx,
                "title": meta_clip.get("title") or seo_clip.get("title") or f"Clip {idx}",
                "start_time": meta_clip.get("start_time"),
                "end_time": meta_clip.get("end_time"),
                "duration": meta_clip.get("duration") or seo_clip.get("duration") or 0.0,
                "virality_score": meta_clip.get("virality_score") or seo_clip.get("virality_score") or 0,
                "hook_type": meta_clip.get("hook_type") or seo_clip.get("hook_type") or "Highlight",
                "hook_rationale": meta_clip.get("hook_rationale") or seo_clip.get("hook_rationale") or "",
                "video_url": video_url,
                "video_path": video_path_str,
                "drive_file_id": meta_clip.get("drive_file_id"),
                "drive_url": meta_clip.get("drive_url"),
                "stored_in_drive": bool(meta_clip.get("stored_in_drive") or meta_clip.get("drive_file_id")),
                "thumbnail_url": (
                    _url_join_clips(slug, "assets", thumb_file.name) if thumb_file.exists() else None
                ),
                "thumbnail_path": str(thumb_file.resolve()) if thumb_file.exists() else None,
                "ass_url": _url_join_clips(slug, "assets", ass_file.name) if ass_file.exists() else None,
                "srt_url": _url_join_clips(slug, "assets", srt_file.name) if srt_file.exists() else None,
                "file_size_bytes": clip_size,
                "seo_pack": meta_clip.get("seo_pack") or seo_clip.get("seo_pack") or {},
            })

        scores = [c["virality_score"] for c in clips if c.get("virality_score")]
        created_at = stored_meta.get("created_at") or datetime.fromtimestamp(
            latest_mtime, tz=timezone.utc
        ).isoformat()

        projects.append({
            "slug": slug,
            "title": stored_meta.get("title") or _format_display_title(slug),
            "project_dir": str(entry.resolve()),
            "assets_dir": str(assets_dir.resolve()) if assets_dir.exists() else str(entry.resolve()),
            "aspect_ratio": stored_meta.get("aspect_ratio", "9:16"),
            "clip_count": len(clips),
            "top_virality_score": max(scores) if scores else 0,
            "total_size_bytes": total_size,
            "created_at": created_at,
            "updated_ts": latest_mtime,
            "cover_thumbnail_url": next((c["thumbnail_url"] for c in clips if c["thumbnail_url"]), None),
            "seo_summary_url": (
                _url_join_clips(slug, "assets", "seo_summary.txt") if seo_file.exists() else None
            ),
            "clips": clips,
        })

    projects.sort(key=lambda p: p["updated_ts"], reverse=True)
    return projects


def _extract_clip_number(stem: str) -> int:
    match = re.search(r"(\d+)$", stem)
    return int(match.group(1)) if match else 0


def delete_library_project(clips_root: Path, slug: str) -> bool:
    """Safely deletes a direct child folder inside clips_root and its Google Drive folder/files."""
    if not slug or "/" in slug or "\\" in slug or slug in (".", ".."):
        raise ValueError("Invalid project slug")
    root_resolved = clips_root.resolve()
    target = (root_resolved / slug).resolve()
    if target.parent != root_resolved:
        raise ValueError("Path escapes clips directory")
    if not target.exists() or not target.is_dir():
        return False
    try:
        from src.gdrive_storage import delete_project_from_drive
        delete_project_from_drive(target)
    except Exception as exc:
        logger.warning("Could not delete project '%s' from Google Drive: %s", slug, exc)
    shutil.rmtree(target)
    return True


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def _mask_secret(value: str) -> Optional[str]:
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) <= 6:
        return "•" * len(cleaned)
    return f"{cleaned[:3]}••••{cleaned[-4:]}"


def _detect_ffmpeg() -> Dict[str, Any]:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return {"available": False, "path": None, "version": None}
    version = None
    try:
        res = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout:
            first_line = res.stdout.splitlines()[0].strip()
            version = first_line
    except Exception:
        pass
    return {"available": True, "path": ffmpeg_path, "version": version}


def _detect_accelerator() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"CUDA ({torch.cuda.get_device_name(0)})"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "Apple Silicon (MPS)"
        return "CPU"
    except Exception:
        return "CPU"


def get_system_status(clips_root: Path) -> Dict[str, Any]:
    """Returns engine diagnostics, masked API key status, and cache sizes."""
    api_keys = {}
    for key_name in ALLOWED_API_KEYS:
        val = os.getenv(key_name, "")
        api_keys[key_name] = {
            "configured": bool(val.strip()),
            "preview": _mask_secret(val),
            "required": key_name == "ASSEMBLYAI_KEY",
        }

    caches = {}
    total_cache_bytes = 0
    for bucket_name, bucket_dir in CACHE_BUCKETS.items():
        size = _dir_size_bytes(bucket_dir)
        total_cache_bytes += size
        caches[bucket_name] = {
            "path": str(bucket_dir),
            "size_bytes": size,
        }

    return {
        "status": "ok",
        "service": "clippedai-engine",
        "platform": platform.system(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "accelerator": _detect_accelerator(),
        "ffmpeg": _detect_ffmpeg(),
        "clips_dir": str(clips_root.resolve()),
        "storage_dir": str(STORAGE_DIR),
        "api_keys": api_keys,
        "caches": caches,
        "total_cache_bytes": total_cache_bytes,
    }


def update_env_keys(updates: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Safely updates allowed API keys in backend/.env and updates os.environ."""
    env_path = BACKEND_DIR / ".env"
    existing_lines: List[str] = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    filtered_updates: Dict[str, str] = {}
    for key, val in updates.items():
        if key not in ALLOWED_API_KEYS or val is None:
            continue
        cleaned = val.strip()
        # Reject newlines to prevent .env injection
        if "\n" in cleaned or "\r" in cleaned:
            raise ValueError(f"Invalid value for {key}")
        filtered_updates[key] = cleaned

    if not filtered_updates:
        return {"updated": []}

    updated_keys = set()
    new_lines: List[str] = []
    for line in existing_lines:
        stripped = line.strip()
        matched_key = None
        if stripped and not stripped.startswith("#") and "=" in stripped:
            candidate = stripped.split("=", 1)[0].strip()
            if candidate in filtered_updates:
                matched_key = candidate
        if matched_key:
            val = filtered_updates[matched_key]
            if val:
                new_lines.append(f"{matched_key}={val}")
                os.environ[matched_key] = val
            else:
                os.environ.pop(matched_key, None)
            updated_keys.add(matched_key)
        else:
            new_lines.append(line)

    for key, val in filtered_updates.items():
        if key not in updated_keys:
            if val:
                new_lines.append(f"{key}={val}")
                os.environ[key] = val
            else:
                os.environ.pop(key, None)

    env_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
    return {"updated": sorted(filtered_updates.keys())}


def clear_caches(buckets: Optional[List[str]] = None) -> Dict[str, Any]:
    """Clears selected cache directories (or all caches if omitted)."""
    targets = buckets if buckets else list(CACHE_BUCKETS.keys())
    freed_bytes = 0
    cleared: List[str] = []

    for bucket in targets:
        bucket_dir = CACHE_BUCKETS.get(bucket)
        if not bucket_dir or not bucket_dir.exists():
            continue
        freed_bytes += _dir_size_bytes(bucket_dir)
        for child in bucket_dir.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            except OSError as exc:
                logger.warning("Could not remove cache item %s: %s", child, exc)
        cleared.append(bucket)

    return {"cleared": cleared, "freed_bytes": freed_bytes}
