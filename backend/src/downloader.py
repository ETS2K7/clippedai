import os
import sys
import re
import json
import shutil
import hashlib
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import httpx
from config import (
    get_logger,
    STORAGE_DIR,
    PROJECT_DIR,
    SOURCES_CACHE_DIR,
    AUDIO_CACHE_DIR,
)

logger = get_logger(__name__)

def _find_ytdlp() -> str:
    """Finds the most up-to-date yt-dlp binary (prioritizing virtual environment)."""
    env_bin = Path(sys.executable).parent / "yt-dlp"
    if env_bin.exists():
        return str(env_bin)
    venv_bin = PROJECT_DIR / "venv" / "bin" / "yt-dlp"
    if venv_bin.exists():
        return str(venv_bin)
    return "yt-dlp"


YOUTUBE_URL_REGEX = re.compile(
    r"^(https?://)?(www\.|m\.)?(youtube\.com/(?:watch\?v=|live/|shorts/|embed/|v/)|youtu\.be/)([\w-]{11})"
)


def extract_youtube_id(url: str) -> Optional[str]:
    match = YOUTUBE_URL_REGEX.search(url.strip())
    return match.group(4) if match else None


def get_source_fingerprint(video_source: str) -> str:
    """
    Computes a deterministic, collision-resistant identifier for any video source
    (YouTube URL or local video file) so downstream stages are cached and reused across runs.
    """
    video_source_clean = video_source.strip().strip("\"' ")
    yt_id = extract_youtube_id(video_source_clean)
    if yt_id:
        return f"yt_{yt_id}"

    video_path = Path(video_source_clean).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_source_clean}")

    stat = video_path.stat()
    hasher = hashlib.sha256()
    hasher.update(str(video_path).encode("utf-8"))
    hasher.update(str(stat.st_size).encode("utf-8"))
    hasher.update(str(stat.st_mtime_ns).encode("utf-8"))

    clean_stem = re.sub(r"[^\w-]", "_", video_path.stem)[:30]
    return f"local_{clean_stem}_{hasher.hexdigest()[:10]}"


def get_video_info(video_path: str) -> Dict[str, Any]:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0.0
    cap.release()

    return {
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration": round(duration, 2),
    }


def extract_audio(
    video_path: str,
    output_dir: Optional[Path] = None,
    cache_key: Optional[str] = None,
) -> str:
    """
    Extracts a lightweight mono audio payload using FFmpeg.
    Reuses cached audio if already extracted to avoid duplicate processing.
    """
    video_path_obj = Path(video_path)
    if cache_key:
        target_dir = output_dir or AUDIO_CACHE_DIR
        audio_name = f"{cache_key}_audio.ogg"
        fallback_name = f"{cache_key}_audio.m4a"
    else:
        target_dir = output_dir or video_path_obj.parent
        audio_name = f"{video_path_obj.stem}_audio.ogg"
        fallback_name = f"{video_path_obj.stem}_audio.m4a"

    target_dir.mkdir(parents=True, exist_ok=True)
    audio_path = str(target_dir / audio_name)
    fallback_path = str(target_dir / fallback_name)

    # Return cached audio if present and non-empty
    if os.path.exists(audio_path) and os.path.getsize(audio_path) > 1000:
        logger.info("Reusing cached audio track: %s", audio_path)
        return audio_path
    if os.path.exists(fallback_path) and os.path.getsize(fallback_path) > 1000:
        logger.info("Reusing cached audio track: %s", fallback_path)
        return fallback_path

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "libopus",
        "-b:a", "48k",
        "-ac", "1",
        audio_path,
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        logger.info("Extracted audio track: %s", audio_path)
        return audio_path
    except subprocess.CalledProcessError as e:
        logger.warning(
            "Opus audio extraction failed (%s), falling back to AAC extraction",
            e.stderr.decode("utf-8", errors="replace")[-300:] if e.stderr else str(e),
        )

        fallback_cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-c:a", "aac",
            "-b:a", "64k",
            "-ac", "1",
            fallback_path,
        ]
        subprocess.run(fallback_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return fallback_path


def probe_youtube_metadata(url: str) -> Dict[str, Any]:
    """Fetches YouTube video metadata (duration, title, channel, captions) without downloading video."""
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError(f"Invalid YouTube URL: {url}")

    cmd = [
        _find_ytdlp(),
        "-J",
        "--no-playlist",
        "--skip-download",
        "--extractor-args", "youtube:player_client=default,web",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"Could not fetch YouTube metadata: {res.stderr[-300:]}")
    data = json.loads(res.stdout)
    return data


def fetch_youtube_auto_words(metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Downloads YouTube's json3 captions/auto-captions in ~2s for $0 and converts them
    to word-level `[{text, start, end}]` dicts (start/end in milliseconds).
    """
    en_tracks = (
        (metadata.get("subtitles") or {}).get("en")
        or (metadata.get("automatic_captions") or {}).get("en")
        or []
    )
    if not en_tracks:
        # Fallback to any English variant (e.g. en-US, en-orig)
        for src in (metadata.get("subtitles") or {}, metadata.get("automatic_captions") or {}):
            for k, v in src.items():
                if str(k).lower().startswith("en") and v:
                    en_tracks = v
                    break
            if en_tracks:
                break

    j3 = next((c for c in en_tracks if c.get("ext") == "json3" and c.get("url")), None)
    if not j3:
        return []

    resp = httpx.get(j3["url"], timeout=25.0, follow_redirects=True)
    if not resp.is_success:
        return []
    payload = resp.json()
    words: List[Dict[str, Any]] = []
    for ev in payload.get("events") or []:
        base_ms = int(ev.get("tStartMs", 0))
        dur_ms = max(120, int(ev.get("dDurationMs", 0)))
        segs = ev.get("segs") or []
        raw_tokens: List[tuple[int, str]] = []
        for seg in segs:
            txt = str(seg.get("utf8") or "").strip()
            if not txt or txt == "\n":
                continue
            off = int(seg.get("tOffsetMs", 0))
            for tok in txt.split():
                raw_tokens.append((base_ms + off, tok))
        for i, (w_start, tok) in enumerate(raw_tokens):
            if i + 1 < len(raw_tokens):
                w_end = max(w_start + 60, raw_tokens[i + 1][0])
            else:
                w_end = max(w_start + 80, base_ms + dur_ms)
            words.append({"text": tok, "start": w_start, "end": w_end})
    return words


_CHAT_HYPE_RE = re.compile(
    r"\b(?:lmao+|lmfao+|clip|clip it|no way|wtf|w+|cooked|insane|crazy|nah+|bro+|omfg|omg|holyy+|deadass|goat|ratio)\b|[💀😭😂🤣🔥🤯😱]",
    re.IGNORECASE,
)


def extract_youtube_hype_peaks(
    url: str,
    metadata: Dict[str, Any],
    work_dir: Optional[Path] = None,
    max_peaks: int = 35,
) -> List[Dict[str, Any]]:
    """
    Extracts audience-verified hype timestamps from YouTube Most-Replayed heatmap
    and/or YouTube Live Chat Replay spikes (velocity + hype token bursts).
    Returns sorted peak dicts: `{time_s, score, source, note}`.
    """
    peaks: List[Dict[str, Any]] = []

    # 1. Instant signal: YouTube Most-Replayed heatmap (when present on VODs)
    heatmap = metadata.get("heatmap") or []
    if isinstance(heatmap, list) and len(heatmap) >= 5:
        vals = [float(b.get("value") or 0.0) for b in heatmap]
        for i, bucket in enumerate(heatmap):
            val = vals[i]
            if val < 0.55:
                continue
            left = vals[i - 1] if i > 0 else 0.0
            right = vals[i + 1] if i + 1 < len(vals) else 0.0
            if val >= left and val >= right:
                mid_s = (float(bucket.get("start_time", 0.0)) + float(bucket.get("end_time", 0.0))) / 2.0
                peaks.append({
                    "time_s": round(mid_s, 1),
                    "score": round(val * 100.0, 1),
                    "source": "heatmap",
                    "note": f"YouTube most-replayed peak ({val:.2f})",
                })

    # 2. Audience signal: YouTube Live Chat Replay (when available on archived live streams)
    subs = metadata.get("subtitles") or {}
    if "live_chat" in subs and work_dir is not None:
        chat_dir = work_dir / "chat_probe"
        chat_dir.mkdir(parents=True, exist_ok=True)
        out_tpl = str(chat_dir / "chat.%(ext)s")
        cmd = [
            _find_ytdlp(),
            "--no-playlist",
            "--skip-download",
            "--write-subs",
            "--sub-langs", "live_chat",
            "--output", out_tpl,
            url,
        ]
        try:
            # Cap chat download to 75s so massive 24h streams never stall the pipeline;
            # yt-dlp writes JSONL incrementally so even partial chat covers early hours cleanly.
            subprocess.run(cmd, capture_output=True, text=True, timeout=75)
        except subprocess.TimeoutExpired:
            logger.info("Live chat replay download hit 75s budget; parsing downloaded messages so far")
        except Exception as exc:
            logger.warning("Live chat replay probe skipped: %s", exc)

        chat_files = list(chat_dir.glob("*.live_chat.json*"))
        if chat_files:
            bin_sec = 15.0
            bins: Dict[int, Dict[str, Any]] = {}
            try:
                with open(chat_files[0], "r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        if "videoOffsetTimeMsec" not in line:
                            continue
                        try:
                            ev = json.loads(line)
                        except Exception:
                            continue
                        act = ev.get("replayChatItemAction") or {}
                        off_raw = act.get("videoOffsetTimeMsec")
                        if off_raw is None:
                            continue
                        off_s = float(off_raw) / 1000.0
                        if off_s < 0:
                            continue
                        b_idx = int(off_s // bin_sec)
                        b = bins.setdefault(b_idx, {"count": 0, "hype": 0, "samples": []})
                        b["count"] += 1
                        # Extract text snippet from message runs
                        for item in act.get("actions") or []:
                            renderer = (
                                (item.get("addChatItemAction") or {})
                                .get("item", {})
                                .get("liveChatTextMessageRenderer")
                            )
                            if not renderer:
                                continue
                            runs = (renderer.get("message") or {}).get("runs") or []
                            msg_txt = "".join(str(r.get("text") or "") for r in runs).strip()
                            if msg_txt:
                                if _CHAT_HYPE_RE.search(msg_txt):
                                    b["hype"] += 1
                                    if len(b["samples"]) < 4:
                                        b["samples"].append(msg_txt[:48])
            except Exception as exc:
                logger.warning("Live chat replay parsing failed: %s", exc)
            finally:
                try:
                    for cf in chat_files:
                        cf.unlink(missing_ok=True)
                except OSError:
                    pass

            if len(bins) >= 6:
                scores_raw = [b["count"] + b["hype"] * 1.8 for b in bins.values()]
                med = float(sorted(scores_raw)[len(scores_raw) // 2])
                mad = max(3.0, float(sorted(abs(x - med) for x in scores_raw)[len(scores_raw) // 2]))
                for b_idx, b in bins.items():
                    raw_val = b["count"] + b["hype"] * 1.8
                    z = (raw_val - med) / mad
                    if z >= 2.2 and b["count"] >= 8:
                        sample_str = ", ".join(f'"{s}"' for s in b["samples"][:3])
                        peaks.append({
                            "time_s": round(b_idx * bin_sec + bin_sec * 0.5, 1),
                            "score": round(min(100.0, 60.0 + z * 8.0), 1),
                            "source": "live_chat",
                            "note": f"Chat spike ({b['count']} msgs/15s, {b['hype']} hype: {sample_str})",
                        })

    # Deduplicate peaks within 55 seconds, keeping highest score
    peaks.sort(key=lambda p: p["score"], reverse=True)
    deduped: List[Dict[str, Any]] = []
    for p in peaks:
        if all(abs(p["time_s"] - k["time_s"]) >= 55.0 for k in deduped):
            deduped.append(p)
            if len(deduped) >= max_peaks:
                break
    deduped.sort(key=lambda p: p["time_s"])
    if deduped:
        logger.info(
            "Extracted %d audience hype peak(s) (%s)",
            len(deduped),
            ", ".join(sorted({p["source"] for p in deduped})),
        )
    return deduped


def download_youtube_section(
    url: str,
    start_s: float,
    end_s: float,
    output_path: Path,
) -> str:
    """Downloads only a specific `[start_s, end_s]` range of a YouTube VOD via yt-dlp."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 20_000:
        return str(output_path)

    s_t = max(0.0, float(start_s))
    e_t = max(s_t + 5.0, float(end_s))
    cmd = [
        _find_ytdlp(),
        "--no-playlist",
        "--format", "bestvideo[height<=2160][format_note!*=?Premium]+bestaudio/best[height<=2160]/best",
        "--merge-output-format", "mp4",
        "--download-sections", f"*{s_t:.2f}-{e_t:.2f}",
        "--retries", "6",
        "--fragment-retries", "6",
        "--output", str(output_path),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"YouTube section download failed ({s_t:.0f}s-{e_t:.0f}s): {res.stderr[-300:]}")
    return str(output_path)


def download_youtube(url: str, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Downloads YouTube video via yt-dlp, constrained to 1080p max.
    Caches downloads in SOURCES_CACHE_DIR to avoid re-downloading the same video.
    """
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError(f"Invalid YouTube URL: {url}")

    canonical_dir = SOURCES_CACHE_DIR / f"yt_{video_id}"
    canonical_dir.mkdir(parents=True, exist_ok=True)
    canonical_file = canonical_dir / "original.mp4"

    # 1. Check if already present in canonical cache
    if canonical_file.exists() and canonical_file.stat().st_size > 50000:
        logger.info("Reusing cached YouTube download: %s", canonical_file)
    else:
        # Clean up any partial files from previously aborted downloads
        for partial in canonical_dir.glob("original.*"):
            if not partial.name.endswith(".info.json"):
                try:
                    partial.unlink()
                except OSError:
                    pass

        output_template = str(canonical_dir / "original.%(ext)s")
        cmd = [
            _find_ytdlp(),
            "--no-playlist",
            "--format", "bestvideo[height<=2160][format_note!*=?Premium]+bestaudio/best[height<=2160]/best",
            "--merge-output-format", "mp4",
            "--retries", "10",
            "--fragment-retries", "10",
            "--extractor-args", "youtube:player_client=default,web",
            "--write-info-json",
            "--output", output_template,
            url,
        ]

        logger.info("Downloading YouTube video: %s -> %s", url, canonical_dir)
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error("yt-dlp error: %s", result.stderr[-1000:])
            raise RuntimeError(f"Failed to download YouTube video: {result.stderr[-300:]}")

        if not canonical_file.exists():
            candidates = list(canonical_dir.glob("original.*"))
            candidates = [c for c in candidates if not c.name.endswith(".json")]
            if candidates:
                canonical_file = candidates[0]
            else:
                raise FileNotFoundError(f"yt-dlp completed but output file not found in {canonical_dir}")

    # Read metadata if info.json was generated
    info_files = list(canonical_dir.glob("*.info.json"))
    metadata: Dict[str, Any] = {}
    if info_files:
        try:
            with open(info_files[0], "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as e:
            logger.warning("Failed to parse yt-dlp metadata JSON: %s", e)

    target_file = canonical_file
    if output_dir and Path(output_dir).resolve() != canonical_dir.resolve():
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_video = target_dir / canonical_file.name
        if not dest_video.exists() or dest_video.stat().st_size != canonical_file.stat().st_size:
            shutil.copy2(canonical_file, dest_video)
            if info_files:
                shutil.copy2(info_files[0], target_dir / info_files[0].name)
        target_file = dest_video

    video_info = get_video_info(str(target_file))

    return {
        "video_id": video_id,
        "video_path": str(target_file),
        "title": metadata.get("title", f"YouTube Video {video_id}"),
        "thumbnail_url": metadata.get("thumbnail"),
        "channel": metadata.get("uploader") or metadata.get("channel"),
        "duration": video_info["duration"],
        "width": video_info["width"],
        "height": video_info["height"],
        "fps": video_info["fps"],
    }


def download_video(url: str) -> str:
    """Compatibility wrapper matching Documents/clippedai download_video signature."""
    meta = download_youtube(url)
    return meta["video_path"]
