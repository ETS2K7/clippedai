import asyncio
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure backend and TalkNet modules resolve regardless of working directory or OS
_BACKEND_DIR = Path(__file__).resolve().parent
_TALKNET_DIR = _BACKEND_DIR / "fast-asd" / "talknet"
for _p in (str(_BACKEND_DIR), str(_TALKNET_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# GUI-launched desktop apps on macOS/Linux receive a minimal PATH without Homebrew or venv bins.
# Prepend standard tool directories so ffmpeg, ffprobe, and yt-dlp are always discoverable.
def _ensure_tool_path() -> None:
    candidates = [str(Path(sys.executable).resolve().parent)]
    if sys.platform == "darwin":
        candidates.extend([
            "/opt/homebrew/bin",
            "/opt/homebrew/sbin",
            "/usr/local/bin",
            str(Path.home() / ".local" / "bin"),
        ])
    elif sys.platform.startswith("linux"):
        candidates.extend([
            "/usr/local/bin",
            str(Path.home() / ".local" / "bin"),
            "/snap/bin",
        ])
    existing = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    merged = []
    for entry in [*candidates, *existing]:
        if entry and entry not in merged and (entry in existing or os.path.isdir(entry)):
            merged.append(entry)
    os.environ["PATH"] = os.pathsep.join(merged)


_ensure_tool_path()

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import BACKEND_DIR, STORAGE_DIR, get_logger
from src.library import (
    clear_caches,
    delete_library_project,
    export_result_to_clips_dir,
    get_system_status,
    scan_library,
    update_env_keys,
)
from src.campaigns import (
    DEFAULT_CAMPAIGNS_URL,
    delete_campaign,
    enrich_and_parse_campaign,
    get_campaign,
    get_campaign_browser_status,
    list_campaigns,
    open_campaign_browser,
    parse_campaign_brief,
    read_campaign_from_browser,
    save_campaign,
)
from src.pipeline import run_pipeline
from src.live_watch import LiveWatchManager
from src.live_discovery import discover_live_streams
from src.gdrive_storage import (
    download_drive_file_to_path,
    get_gdrive_status,
    is_gdrive_enabled,
    offload_all_projects_to_drive,
    set_gdrive_settings,
    stream_drive_file,
    sync_project_clips_to_drive,
)
from src.social import (
    SUPPORTED_PLATFORMS,
    complete_oauth_callback,
    connect_instagram_direct_token,
    disconnect_platform,
    get_social_status,
    load_project_publications,
    publish_instagram_reel,
    publish_tiktok_video,
    publish_x_video,
    publish_youtube_short,
    save_clip_publications,
    start_oauth,
    update_social_credentials,
)

logger = get_logger(__name__)

app = FastAPI(
    title="ClippedAI Engine API",
    description="Autonomous AI Content Engine for Video Channels",
    version="1.1.0",
)

# CORS configuration for desktop webview and local browser dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure directories exist before mounting static files
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(STORAGE_DIR)), name="media")

DOCS_DIR = (BACKEND_DIR.parent / "docs").resolve()
if DOCS_DIR.exists():
    app.mount("/docs-visual", StaticFiles(directory=str(DOCS_DIR), html=True), name="docs-visual")

CLIPS_DIR = (BACKEND_DIR.parent / "clips").resolve()
CLIPS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/clips", StaticFiles(directory=str(CLIPS_DIR)), name="clips")

# In-memory job state, subscriber queues, live watch manager, and sequential processing lock
tasks_state: Dict[str, Dict[str, Any]] = {}
task_subscribers: Dict[str, List[asyncio.Queue]] = {}
_pipeline_lock = threading.Lock()
_main_loop: Optional[asyncio.AbstractEventLoop] = None
live_watch_manager = LiveWatchManager(CLIPS_DIR)


class LiveSessionCreateRequest(BaseModel):
    url: str
    aspect_ratio: str = "gaming_split"
    sensitivity: str = "high"
    burn_subtitles: bool = True
    cooldown_seconds: int = 75
    min_ai_score: int = 72
    user_focus: Optional[str] = None
    auto_publish: bool = False
    auto_publish_platforms: List[str] = []
    auto_publish_min_score: int = 85
    auto_publish_privacy: str = "public"
    auto_publish_max_per_hour: int = 4
    campaign_id: Optional[str] = None
    visual_rule_check: bool = True
    auto_publish: bool = False
    auto_publish_platforms: List[str] = []
    auto_publish_min_score: int = 80
    auto_publish_privacy: str = "public"


class CampaignBrowserOpenRequest(BaseModel):
    url: str = DEFAULT_CAMPAIGNS_URL


class CampaignImportBrowserRequest(BaseModel):
    tab_id: Optional[str] = None


class CampaignParseTextRequest(BaseModel):
    raw_text: str
    campaign_url: str = ""
    title: str = ""


class JobCreateRequest(BaseModel):
    youtube_url: Optional[str] = None
    local_file_path: Optional[str] = None
    aspect_ratio: str = "gaming_split"
    clip_video: bool = True
    num_clips: int = 3
    caption_style: str = "hormozi"
    user_focus: Optional[str] = None
    burn_subtitles: bool = True
    facecam_box: Optional[List[float]] = None
    campaign_id: Optional[str] = None
    visual_rule_check: bool = True
    auto_publish: bool = False
    auto_publish_platforms: List[str] = []
    auto_publish_min_score: int = 80
    auto_publish_privacy: str = "public"


class KeysUpdateRequest(BaseModel):
    ASSEMBLYAI_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    GROQ_KEY: Optional[str] = None
    OPENROUTER_KEY: Optional[str] = None


class CacheClearRequest(BaseModel):
    buckets: Optional[List[str]] = None


class SocialCredentialsRequest(BaseModel):
    YOUTUBE_CLIENT_ID: Optional[str] = None
    YOUTUBE_CLIENT_SECRET: Optional[str] = None
    INSTAGRAM_APP_ID: Optional[str] = None
    INSTAGRAM_APP_SECRET: Optional[str] = None
    X_CLIENT_ID: Optional[str] = None
    X_CLIENT_SECRET: Optional[str] = None
    TIKTOK_CLIENT_KEY: Optional[str] = None
    TIKTOK_CLIENT_SECRET: Optional[str] = None
    SOCIAL_REDIRECT_BASE: Optional[str] = None


class InstagramTokenRequest(BaseModel):
    access_token: str


class PublishPlatformOptions(BaseModel):
    title: Optional[str] = None
    caption: Optional[str] = None
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    privacy_status: Optional[str] = "public"
    tiktok_mode: Optional[str] = "inbox"
    tiktok_privacy: Optional[str] = "SELF_ONLY"


class PublishClipRequest(BaseModel):
    project_slug: str
    clip_index: int
    platforms: List[str]
    options: Dict[str, PublishPlatformOptions] = {}


def _publish_event(task_id: str, event_payload: Dict[str, Any]) -> None:
    """Thread-safely broadcasts a progress event to all SSE subscribers for a task."""
    subscribers = list(task_subscribers.get(task_id, []))
    if not subscribers:
        return

    loop = _main_loop
    if loop and loop.is_running():
        for q in subscribers:
            loop.call_soon_threadsafe(q.put_nowait, event_payload)
    else:
        for q in subscribers:
            try:
                q.put_nowait(event_payload)
            except Exception:
                pass


def _append_log(task_id: str, stage: str, message: str, percent: int) -> None:
    task = tasks_state.get(task_id)
    if not task:
        return
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "message": message,
        "percent": percent,
    }
    task["stage"] = stage
    task["message"] = message
    task["percent"] = percent
    logs = task.setdefault("logs", [])
    logs.append(entry)
    if len(logs) > 200:
        del logs[: len(logs) - 200]


def _auto_publish_vod_clips(
    clips: List[Dict[str, Any]],
    project_slug: str,
    project_dir: Path,
    platforms: List[str],
    min_score: int,
    privacy: str,
    on_progress: Callable[[str, str, int], None],
) -> None:
    """Publishes qualifying VOD clips to connected social accounts before Drive offload."""
    for clip in clips:
        idx = int(clip.get("index") or 1)
        score = int(clip.get("virality_score") or 0)
        if score < min_score:
            on_progress("publishing", f"Auto-publish skipped clip {idx}: score {score} < min {min_score}.", 96)
            continue

        video_path = Path(clip.get("video_path") or (project_dir / f"clip_{idx}.mp4"))
        if not video_path.is_file():
            continue
        thumb_cand = Path(clip.get("thumbnail_path") or (project_dir / "assets" / f"clip_{idx}_thumb.jpg"))
        thumb_path = thumb_cand if thumb_cand.is_file() else None
        dur_s = float(clip.get("duration") or 0.0)
        cover_offset_ms = int(min(2.0, max(0.5, dur_s / 2.0)) * 1000) if dur_s > 0 else 2000

        seo = clip.get("seo_pack") or {}
        yt_seo = seo.get("youtube_shorts") or {}
        ig_seo = seo.get("instagram_reels") or {}
        tt_seo = seo.get("tiktok") or {}
        yt_titles = yt_seo.get("title_options") or []
        best_title = str(yt_titles[0]).strip() if yt_titles else str(clip.get("title") or f"Clip {idx}")
        yt_desc = str(yt_seo.get("description") or "").strip()
        yt_tags = yt_seo.get("tags") if isinstance(yt_seo.get("tags"), list) else None
        ig_caption = str(ig_seo.get("caption") or yt_desc or best_title).strip()
        tt_caption = str(tt_seo.get("caption") or best_title).strip()

        on_progress("publishing", f"Auto-publishing clip {idx} to {', '.join(platforms)}...", 96)
        saved_records: List[Dict[str, Any]] = []
        for plat in platforms:
            try:
                if plat == "youtube":
                    res = publish_youtube_short(
                        video_path=video_path,
                        title=best_title,
                        description=yt_desc,
                        tags=yt_tags,
                        privacy_status=privacy,
                        thumbnail_path=thumb_path,
                    )
                elif plat == "instagram":
                    res = publish_instagram_reel(
                        video_path=video_path,
                        caption=ig_caption,
                        thumb_offset_ms=cover_offset_ms,
                    )
                elif plat == "tiktok":
                    res = publish_tiktok_video(
                        video_path=video_path,
                        caption=tt_caption,
                        mode="inbox",
                        privacy_level="SELF_ONLY",
                        cover_timestamp_ms=cover_offset_ms,
                    )
                elif plat == "x":
                    res = publish_x_video(
                        video_path=video_path,
                        caption=tt_caption[:280],
                    )
                else:
                    continue
                saved_records.append(res)
            except Exception as exc:
                logger.warning("VOD auto-publish clip %d to %s failed: %s", idx, plat, exc)
                on_progress("publishing", f"Auto-publish clip {idx} to {plat} failed: {exc}", 96)

        if saved_records:
            try:
                save_clip_publications(CLIPS_DIR, project_slug, idx, saved_records)
            except Exception as exc:
                logger.warning("Could not save auto-publish records for clip %d: %s", idx, exc)


def _background_pipeline_worker(
    video_source: str,
    task_id: str,
    aspect_ratio: str,
    clip_video: bool,
    caption_style: str,
    user_focus: Optional[str],
    burn_subtitles: bool,
    num_clips: int = 3,
    facecam_box: Optional[List[float]] = None,
    campaign_id: Optional[str] = None,
    visual_rule_check: bool = True,
    auto_publish: bool = False,
    auto_publish_platforms: Optional[List[str]] = None,
    auto_publish_min_score: int = 80,
    auto_publish_privacy: str = "public",
) -> None:
    """Executes the pipeline sequentially in a worker thread and streams SSE updates."""
    def on_progress(stage: str, message: str, percent: int) -> None:
        event_payload = {
            "stage": stage,
            "message": message,
            "percent": percent,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        _append_log(task_id, stage, message, percent)
        _publish_event(task_id, event_payload)

    with _pipeline_lock:
        try:
            tasks_state[task_id]["status"] = "processing"
            tasks_state[task_id]["started_at"] = datetime.now(timezone.utc).isoformat()
            on_progress("ingesting", "Starting ClippedAI pipeline...", 2)
            campaign_obj = get_campaign(campaign_id) if campaign_id else None

            result = run_pipeline(
                video_source=video_source,
                task_id=task_id,
                aspect_ratio=aspect_ratio,
                clip_video=clip_video,
                num_clips=num_clips,
                caption_style=caption_style,
                user_focus=user_focus,
                burn_subtitles=burn_subtitles,
                facecam_box=facecam_box,
                campaign=campaign_obj,
                visual_rule_check=bool(visual_rule_check and campaign_obj is not None),
                on_progress=on_progress,
            )

            # Export cleanly into clips/<ProjectSlug>/ so finished jobs persist in the Library
            exported = export_result_to_clips_dir(result, CLIPS_DIR)

            # Auto-publish qualifying clips while local MP4 files are on disk
            clean_pub_plats = [p for p in (auto_publish_platforms or []) if p in SUPPORTED_PLATFORMS]
            if auto_publish and clean_pub_plats:
                _auto_publish_vod_clips(
                    clips=exported["clips"],
                    project_slug=exported["slug"],
                    project_dir=Path(exported["project_dir"]),
                    platforms=clean_pub_plats,
                    min_score=int(auto_publish_min_score or 80),
                    privacy=auto_publish_privacy if auto_publish_privacy in ("public", "unlisted", "private") else "public",
                    on_progress=on_progress,
                )

            # Auto-upload to Google Drive & free local Mac disk if connected
            if is_gdrive_enabled():
                try:
                    on_progress("uploading", "Uploading clips to Google Drive...", 97)
                    sync_res = sync_project_clips_to_drive(
                        Path(exported["project_dir"]),
                        task_dir=STORAGE_DIR / f"task_{task_id}",
                        source_video_path=Path(result["video_path"]) if result.get("video_path") else None,
                    )
                    if sync_res.get("clips"):
                        exported["clips"] = sync_res["clips"]
                except Exception as gdrive_exc:
                    logger.warning("Google Drive sync skipped for %s: %s", exported["slug"], gdrive_exc)

            # Ensure static URLs exist for both /clips and /media fallback
            server_clips = []
            for clip in exported["clips"]:
                clip_copy = dict(clip)
                for key in ("video_path", "thumbnail_path", "ass_path", "srt_path"):
                    url_key = key.replace("_path", "_url")
                    if clip_copy.get(url_key):
                        continue
                    local_path = clip_copy.get(key)
                    if local_path:
                        try:
                            rel_path = os.path.relpath(local_path, str(STORAGE_DIR))
                            if not rel_path.startswith(".."):
                                clip_copy[url_key] = f"/media/{rel_path}"
                        except ValueError:
                            pass
                server_clips.append(clip_copy)

            result["clips"] = server_clips
            result["project_slug"] = exported["slug"]
            result["project_dir"] = exported["project_dir"]

            tasks_state[task_id]["status"] = "completed"
            tasks_state[task_id]["project_slug"] = exported["slug"]
            tasks_state[task_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
            tasks_state[task_id]["result"] = result

            done_event = {
                "stage": "completed",
                "message": f"Rendered {len(server_clips)} clip(s) into '{exported['slug']}'",
                "percent": 100,
                "project_slug": exported["slug"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            _append_log(task_id, "completed", done_event["message"], 100)
            _publish_event(task_id, done_event)
        except Exception as exc:
            logger.exception("Pipeline failed for task %s", task_id)
            tasks_state[task_id]["status"] = "failed"
            tasks_state[task_id]["error"] = str(exc)
            tasks_state[task_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
            err_event = {
                "stage": "error",
                "message": f"Pipeline error: {str(exc)}",
                "percent": 100,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            _append_log(task_id, "error", err_event["message"], 100)
            _publish_event(task_id, err_event)


def _enqueue_job(
    background_tasks: BackgroundTasks,
    video_source: str,
    source_label: str,
    source_kind: str,
    aspect_ratio: str,
    clip_video: bool,
    caption_style: str,
    user_focus: Optional[str],
    burn_subtitles: bool,
    num_clips: int = 3,
    facecam_box: Optional[List[float]] = None,
    campaign_id: Optional[str] = None,
    visual_rule_check: bool = True,
    auto_publish: bool = False,
    auto_publish_platforms: Optional[List[str]] = None,
    auto_publish_min_score: int = 80,
    auto_publish_privacy: str = "public",
) -> Dict[str, Any]:
    task_id = str(uuid.uuid4())[:8]
    now_iso = datetime.now(timezone.utc).isoformat()
    safe_num_clips = 0 if int(num_clips or 0) <= 0 else max(1, min(10, int(num_clips)))
    tasks_state[task_id] = {
        "task_id": task_id,
        "status": "queued",
        "stage": "queued",
        "message": "Queued in processing pipeline...",
        "percent": 0,
        "source_label": source_label,
        "source_kind": source_kind,
        "aspect_ratio": aspect_ratio,
        "clip_video": clip_video,
        "num_clips": safe_num_clips,
        "burn_subtitles": burn_subtitles,
        "user_focus": user_focus,
        "created_at": now_iso,
        "created_ts": time.time(),
        "started_at": None,
        "completed_at": None,
        "project_slug": None,
        "logs": [
            {
                "timestamp": now_iso,
                "stage": "queued",
                "message": f"Queued '{source_label}'",
                "percent": 0,
            }
        ],
        "result": None,
        "error": None,
    }
    task_subscribers.setdefault(task_id, [])

    background_tasks.add_task(
        _background_pipeline_worker,
        video_source=video_source,
        task_id=task_id,
        aspect_ratio=aspect_ratio,
        clip_video=clip_video,
        num_clips=safe_num_clips,
        caption_style=caption_style,
        user_focus=user_focus,
        burn_subtitles=burn_subtitles,
        facecam_box=facecam_box,
        campaign_id=campaign_id,
        visual_rule_check=visual_rule_check,
        auto_publish=auto_publish,
        auto_publish_platforms=auto_publish_platforms,
        auto_publish_min_score=auto_publish_min_score,
        auto_publish_privacy=auto_publish_privacy,
    )

    return {
        "task_id": task_id,
        "status": "queued",
        "progress_url": f"/api/progress/{task_id}",
        "task_url": f"/api/tasks/{task_id}",
    }


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "clippedai-engine", "version": "1.1.0"}


@app.get("/api/system/status")
def system_status():
    """Returns engine health, accelerator info, FFmpeg status, masked API keys, and cache sizes."""
    return get_system_status(CLIPS_DIR)


@app.post("/api/system/keys")
def save_api_keys(payload: KeysUpdateRequest):
    """Updates API keys in backend/.env and refreshes the live process environment."""
    try:
        res = update_env_keys(payload.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **res, "status": get_system_status(CLIPS_DIR)}


@app.post("/api/system/cache/clear")
def clear_system_cache(payload: Optional[CacheClearRequest] = None):
    """Clears selected pipeline caches (or all caches if omitted)."""
    buckets = payload.buckets if payload else None
    res = clear_caches(buckets)
    return {"ok": True, **res, "status": get_system_status(CLIPS_DIR)}


@app.get("/api/library")
def list_library():
    """Returns all clip projects stored in clips/ with metadata and playable URLs."""
    projects = scan_library(CLIPS_DIR)
    return {
        "clips_dir": str(CLIPS_DIR),
        "count": len(projects),
        "projects": projects,
    }


@app.get("/api/library/{slug}")
def get_library_project(slug: str):
    """Returns metadata and clip list for a single library project."""
    projects = scan_library(CLIPS_DIR)
    for proj in projects:
        if proj["slug"] == slug:
            return proj
    raise HTTPException(status_code=404, detail=f"Project '{slug}' not found")


@app.delete("/api/library/{slug}")
def remove_library_project(slug: str):
    """Deletes a project folder from clips/."""
    try:
        deleted = delete_library_project(CLIPS_DIR, slug)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found")
    return {"ok": True, "deleted": slug}


@app.post("/api/jobs")
async def create_job(payload: JobCreateRequest, background_tasks: BackgroundTasks):
    """Creates a video processing job from a YouTube URL or a local file path on disk."""
    global _main_loop
    _main_loop = asyncio.get_running_loop()

    if payload.aspect_ratio not in ("9:16", "gaming_split", "original"):
        raise HTTPException(
            status_code=400,
            detail="aspect_ratio must be '9:16', 'gaming_split', or 'original'.",
        )

    youtube_url = (payload.youtube_url or "").strip()
    local_file_path = (payload.local_file_path or "").strip()

    if youtube_url:
        video_source = youtube_url
        source_label = youtube_url
        source_kind = "youtube"
    elif local_file_path:
        resolved = Path(local_file_path).expanduser().resolve()
        if not resolved.exists() or not resolved.is_file():
            raise HTTPException(
                status_code=400,
                detail=f"Local video file does not exist: {local_file_path}",
            )
        video_source = str(resolved)
        source_label = resolved.name
        source_kind = "local"
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'youtube_url' or 'local_file_path'.",
        )

    if not (0 <= payload.num_clips <= 10):
        raise HTTPException(
            status_code=400,
            detail="num_clips must be 0 (Auto) or between 1 and 10.",
        )

    return _enqueue_job(
        background_tasks=background_tasks,
        video_source=video_source,
        source_label=source_label,
        source_kind=source_kind,
        aspect_ratio=payload.aspect_ratio,
        clip_video=payload.clip_video,
        num_clips=payload.num_clips,
        caption_style=payload.caption_style,
        user_focus=(payload.user_focus or "").strip() or None,
        burn_subtitles=payload.burn_subtitles,
        facecam_box=payload.facecam_box,
        campaign_id=payload.campaign_id,
        visual_rule_check=payload.visual_rule_check,
        auto_publish=payload.auto_publish,
        auto_publish_platforms=payload.auto_publish_platforms,
        auto_publish_min_score=payload.auto_publish_min_score,
        auto_publish_privacy=payload.auto_publish_privacy,
    )


@app.get("/api/jobs")
def list_jobs():
    """Returns all jobs created in the current engine session, newest first."""
    ordered = sorted(
        tasks_state.values(),
        key=lambda t: t.get("created_ts", 0),
        reverse=True,
    )
    return {"jobs": ordered}


@app.post("/api/process")
async def start_processing_job(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    youtube_url: Optional[str] = Form(None),
    aspect_ratio: str = Form("9:16"),
    clip_video: bool = Form(True),
    num_clips: int = Form(3),
    caption_style: str = Form("hormozi"),
    user_focus: Optional[str] = Form(None),
    burn_subtitles: bool = Form(True),
    campaign_id: Optional[str] = Form(None),
    visual_rule_check: bool = Form(True),
):
    """
    Backward-compatible multipart/form-data endpoint for starting a job from an
    uploaded video file or YouTube URL.
    """
    global _main_loop
    _main_loop = asyncio.get_running_loop()

    if file and file.filename:
        temp_id = str(uuid.uuid4())[:8]
        upload_dir = STORAGE_DIR / f"upload_{temp_id}"
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename).name
        file_path = upload_dir / safe_name
        with open(file_path, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        video_source = str(file_path)
        source_label = safe_name
        source_kind = "upload"
    elif youtube_url and youtube_url.strip():
        video_source = youtube_url.strip()
        source_label = video_source
        source_kind = "youtube"
    else:
        raise HTTPException(
            status_code=400,
            detail="Must provide either 'youtube_url' or an uploaded video file.",
        )

    return _enqueue_job(
        background_tasks=background_tasks,
        video_source=video_source,
        source_label=source_label,
        source_kind=source_kind,
        aspect_ratio=aspect_ratio,
        clip_video=clip_video,
        num_clips=num_clips,
        caption_style=caption_style,
        user_focus=(user_focus or "").strip() or None,
        burn_subtitles=burn_subtitles,
        campaign_id=campaign_id,
        visual_rule_check=visual_rule_check,
    )


@app.get("/api/progress/{task_id}")
async def stream_progress(task_id: str):
    """Server-Sent Events (SSE) endpoint providing live status updates for a task."""
    global _main_loop
    _main_loop = asyncio.get_running_loop()

    if task_id not in tasks_state:
        raise HTTPException(status_code=404, detail="Task not found")

    sub_queue: asyncio.Queue = asyncio.Queue()
    task_subscribers.setdefault(task_id, []).append(sub_queue)

    async def event_generator():
        try:
            initial = tasks_state[task_id]
            init_payload = {
                "stage": initial["stage"],
                "message": initial["message"],
                "percent": initial["percent"],
                "project_slug": initial.get("project_slug"),
            }
            yield f"data: {json.dumps(init_payload)}\n\n"

            if initial["status"] in ("completed", "failed"):
                return

            while True:
                try:
                    event = await asyncio.wait_for(sub_queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("stage") in ("completed", "error"):
                        break
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    if tasks_state.get(task_id, {}).get("status") in ("completed", "failed"):
                        break
        finally:
            subs = task_subscribers.get(task_id, [])
            if sub_queue in subs:
                subs.remove(sub_queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/tasks/{task_id}")
def get_task_details(task_id: str):
    """Returns full results, metadata, logs, and URLs for a processed task."""
    if task_id not in tasks_state:
        raise HTTPException(status_code=404, detail="Task not found")
    return tasks_state[task_id]


# ---------------------------------------------------------------------------
# Social OAuth & Direct Official Video Publishing Endpoints
# ---------------------------------------------------------------------------

def _request_origin(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def _oauth_html_page(title: str, subtitle: str, is_error: bool = False) -> HTMLResponse:
    badge_bg = "#fef2f2" if is_error else "#ebf7f2"
    badge_fg = "#d92d20" if is_error else "#12805c"
    badge_text = "Connection failed" if is_error else "Connected"
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title} - ClippedAI</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; background: #fff; color: #141414;
      display: grid; place-items: center; min-height: 100vh; margin: 0; padding: 24px; }}
    .card {{ max-width: 440px; width: 100%; border: 1px solid #e2e2e2; border-radius: 24px; padding: 28px; text-align: center; }}
    .pill {{ display: inline-block; padding: 4px 12px; border-radius: 9999px; font-size: 12px; font-weight: 600;
      background: {badge_bg}; color: {badge_fg}; margin-bottom: 14px; }}
    h1 {{ font-size: 20px; margin: 0 0 8px; letter-spacing: -0.02em; }}
    p {{ font-size: 14px; color: #666; line-height: 1.5; margin: 0; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="pill">{badge_text}</div>
    <h1>{title}</h1>
    <p>{subtitle}</p>
  </div>
</body>
</html>"""
    return HTMLResponse(content=html, status_code=400 if is_error else 200)


@app.get("/api/social/status")
def social_status(request: Request):
    """Returns OAuth connection status and app configuration for YouTube, Instagram, X, and TikTok."""
    return get_social_status(_request_origin(request))


@app.post("/api/social/credentials")
def save_social_credentials(payload: SocialCredentialsRequest, request: Request):
    """Saves OAuth app Client ID / Secret values to backend/.env."""
    try:
        res = update_social_credentials(payload.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **res, "social": get_social_status(_request_origin(request))}


@app.post("/api/social/auth/{platform}/start")
def social_oauth_start(platform: str, request: Request):
    """Generates a PKCE-protected OAuth 2.0 authorization URL for the chosen platform."""
    try:
        return start_oauth(platform, _request_origin(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_PLATFORM_DISPLAY_NAMES = {
    "youtube": "YouTube",
    "instagram": "Instagram",
    "x": "X",
    "tiktok": "TikTok",
}


@app.get("/api/social/auth/{platform}/callback")
def social_oauth_callback(
    platform: str,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    error_description: Optional[str] = None,
):
    """Handles OAuth 2.0 callback redirect from Google, Meta, X, or TikTok."""
    display = _PLATFORM_DISPLAY_NAMES.get(platform, platform.title())
    if error:
        return _oauth_html_page(
            f"Could not connect {display}",
            error_description or error,
            is_error=True,
        )
    if not code or not state:
        return _oauth_html_page(
            "Missing authorization parameters",
            "The OAuth callback did not include a code and state. Please retry from ClippedAI Settings.",
            is_error=True,
        )
    try:
        record = complete_oauth_callback(platform, code, state)
        shown_platform = record.get("platform_display") or display
        handle = record.get("username") or record.get("display_name") or shown_platform
        return _oauth_html_page(
            f"{shown_platform} connected ({handle})",
            "You can close this browser tab and return to ClippedAI Desktop.",
        )
    except Exception as exc:
        logger.exception("OAuth callback failed for %s", platform)
        return _oauth_html_page(
            f"Could not connect {display}",
            str(exc),
            is_error=True,
        )


@app.post("/api/social/auth/instagram/token")
def social_instagram_direct_token(payload: InstagramTokenRequest, request: Request):
    """Connects an Instagram Business Account directly via a Meta Developer Access Token."""
    try:
        record = connect_instagram_direct_token(payload.access_token)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "account": {
            "username": record.get("username"),
            "display_name": record.get("display_name"),
            "account_id": record.get("account_id"),
        },
        "social": get_social_status(_request_origin(request)),
    }


@app.delete("/api/social/accounts/{platform}")
def social_disconnect(platform: str, request: Request):
    """Disconnects a social account and deletes its local OAuth token."""
    try:
        disconnect_platform(platform)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "social": get_social_status(_request_origin(request))}


class GDriveSettingsRequest(BaseModel):
    auto_upload: Optional[bool] = None
    delete_local: Optional[bool] = None
    root_folder: Optional[str] = None


@app.get("/api/gdrive/status")
def gdrive_status():
    return get_gdrive_status(CLIPS_DIR)


@app.post("/api/gdrive/settings")
def gdrive_update_settings(payload: GDriveSettingsRequest):
    set_gdrive_settings(
        auto_upload=payload.auto_upload,
        delete_local=payload.delete_local,
        root_folder=payload.root_folder,
    )
    return {"ok": True, "gdrive": get_gdrive_status(CLIPS_DIR)}


@app.post("/api/gdrive/offload-all")
def gdrive_offload_all():
    try:
        res = offload_all_projects_to_drive(CLIPS_DIR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **res, "gdrive": get_gdrive_status(CLIPS_DIR)}


@app.get("/api/gdrive/file/{file_id}")
def gdrive_stream_file(file_id: str, request: Request):
    return stream_drive_file(file_id, request.headers.get("range"))


@app.get("/api/social/publications/{slug}")
def get_publications(slug: str):
    """Returns saved social publishing history for every clip in a project."""
    try:
        pubs = load_project_publications(CLIPS_DIR, slug)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"slug": slug, "publications": pubs}


@app.post("/api/social/publish")
def publish_clip(payload: PublishClipRequest):
    """
    Publishes a rendered clip directly to one or more connected social platforms
    via their official APIs and persists returned URLs to assets/publications.json.
    """
    if not payload.platforms:
        raise HTTPException(status_code=400, detail="Select at least one platform to publish to.")

    if "/" in payload.project_slug or "\\" in payload.project_slug or payload.project_slug in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid project slug.")

    proj_dir = (CLIPS_DIR / payload.project_slug).resolve()
    if proj_dir.parent != CLIPS_DIR.resolve() or not proj_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Project '{payload.project_slug}' not found.")

    video_path = proj_dir / f"clip_{payload.clip_index}.mp4"
    temp_drive_download = False
    meta_file = proj_dir / "assets" / "metadata.json"
    cover_offset_ms = 2000
    drive_file_id: Optional[str] = None
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            for c in meta.get("clips", []):
                if int(c.get("index", -1)) == payload.clip_index:
                    dur_s = float(c.get("duration") or 0.0)
                    if dur_s > 0:
                        cover_offset_ms = int(min(2.0, dur_s / 2.0) * 1000)
                    drive_file_id = c.get("drive_file_id")
                    break
        except Exception:
            pass

    if not video_path.exists():
        if drive_file_id:
            try:
                temp_path = STORAGE_DIR / f"pub_tmp_{payload.project_slug}_{payload.clip_index}.mp4"
                video_path = download_drive_file_to_path(drive_file_id, temp_path)
                temp_drive_download = True
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed fetching clip from Google Drive for publishing: {exc}",
                ) from exc
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Clip file not found: clip_{payload.clip_index}.mp4",
            )

    thumb_candidate = proj_dir / "assets" / f"clip_{payload.clip_index}_thumb.jpg"
    thumb_path = thumb_candidate if thumb_candidate.is_file() else None

    results: List[Dict[str, Any]] = []
    saved_records: List[Dict[str, Any]] = []

    for plat in payload.platforms:
        opts = payload.options.get(plat) or PublishPlatformOptions()
        try:
            if plat == "youtube":
                res = publish_youtube_short(
                    video_path=video_path,
                    title=opts.title or f"Clip {payload.clip_index}",
                    description=opts.description or opts.caption or "",
                    tags=opts.tags,
                    privacy_status=opts.privacy_status or "public",
                    thumbnail_path=thumb_path,
                )
            elif plat == "instagram":
                res = publish_instagram_reel(
                    video_path=video_path,
                    caption=opts.caption or opts.description or opts.title or "",
                    thumb_offset_ms=cover_offset_ms,
                )
            elif plat == "x":
                res = publish_x_video(
                    video_path=video_path,
                    caption=opts.caption or opts.title or "",
                )
            elif plat == "tiktok":
                res = publish_tiktok_video(
                    video_path=video_path,
                    caption=opts.caption or opts.title or "",
                    mode=opts.tiktok_mode or "inbox",
                    privacy_level=opts.tiktok_privacy or "SELF_ONLY",
                    cover_timestamp_ms=cover_offset_ms,
                )
            else:
                raise ValueError(f"Unsupported platform: {plat}")

            results.append(res)
            saved_records.append(res)
        except Exception as exc:
            logger.exception("Publishing clip_%s to %s failed", payload.clip_index, plat)
            results.append({
                "platform": plat,
                "status": "failed",
                "error": str(exc),
                "url": None,
                "published_at": datetime.now(timezone.utc).isoformat(),
            })

    all_pubs = (
        save_clip_publications(CLIPS_DIR, payload.project_slug, payload.clip_index, saved_records)
        if saved_records
        else load_project_publications(CLIPS_DIR, payload.project_slug)
    )

    if temp_drive_download:
        video_path.unlink(missing_ok=True)

    return {
        "ok": any(r["status"] != "failed" for r in results),
        "results": results,
        "publications": all_pubs.get(str(payload.clip_index), []),
    }


# ---------------------------------------------------------------------------
# Live Watch API (Real-Time Twitch & YouTube Live Auto-Clipping)
# ---------------------------------------------------------------------------

@app.on_event("startup")
def _startup_live_watch():
    live_watch_manager.restore_saved_sessions(get_campaign_fn=get_campaign)


@app.on_event("shutdown")
def _shutdown_live_watch():
    live_watch_manager.stop_all()


@app.get("/api/live/discover")
def api_discover_live_streams(
    query: str = "GTA 6",
    platform: str = "all",
    language: str = "en",
    min_viewers: int = 0,
    limit: int = 24,
    refresh: bool = False,
):
    try:
        return discover_live_streams(
            query=query,
            platform=platform,
            language=language,
            min_viewers=min_viewers,
            limit=limit,
            refresh=refresh,
        )
    except Exception as exc:
        logger.exception("Live stream discovery failed")
        raise HTTPException(status_code=500, detail=f"Live discovery failed: {exc}") from exc


@app.get("/api/live/sessions")
def list_live_sessions():
    return {"sessions": live_watch_manager.list_sessions()}


@app.post("/api/live/sessions")
def start_live_session(payload: LiveSessionCreateRequest):
    aspect_ratio = payload.aspect_ratio if payload.aspect_ratio in ("gaming_split", "9:16", "original") else "gaming_split"
    sensitivity = payload.sensitivity if payload.sensitivity in ("low", "medium", "high") else "high"
    cooldown = max(30, min(300, int(payload.cooldown_seconds or 75)))
    min_score = max(40, min(95, int(payload.min_ai_score or 72)))
    auto_pub_plats = [p for p in (payload.auto_publish_platforms or []) if p in SUPPORTED_PLATFORMS]
    auto_pub_min_score = max(60, min(100, int(payload.auto_publish_min_score or 85)))
    auto_pub_privacy = (
        payload.auto_publish_privacy
        if payload.auto_publish_privacy in ("public", "unlisted", "private")
        else "public"
    )
    auto_pub_max_hr = max(1, min(20, int(payload.auto_publish_max_per_hour or 4)))
    campaign_obj = get_campaign(payload.campaign_id) if payload.campaign_id else None
    try:
        session = live_watch_manager.start_session(
            url=payload.url,
            aspect_ratio=aspect_ratio,
            sensitivity=sensitivity,
            burn_subtitles=payload.burn_subtitles,
            cooldown_seconds=cooldown,
            min_ai_score=min_score,
            user_focus=(payload.user_focus or "").strip() or None,
            auto_publish=bool(payload.auto_publish and auto_pub_plats),
            auto_publish_platforms=auto_pub_plats,
            auto_publish_min_score=auto_pub_min_score,
            auto_publish_privacy=auto_pub_privacy,
            auto_publish_max_per_hour=auto_pub_max_hr,
            campaign=campaign_obj,
            visual_rule_check=bool(payload.visual_rule_check and campaign_obj is not None),
        )
        return {"session": session}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to start Live Watch session")
        raise HTTPException(status_code=500, detail=f"Failed to start live watch: {exc}") from exc


@app.post("/api/live/sessions/{session_id}/stop")
def stop_live_session(session_id: str):
    try:
        return {"session": live_watch_manager.stop_session(session_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/live/sessions/{session_id}/clip-now")
def manual_live_clip(session_id: str):
    try:
        return {"session": live_watch_manager.trigger_manual_clip(session_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/live/sessions/{session_id}/reset-facecam")
def reset_live_facecam(session_id: str):
    try:
        return {"session": live_watch_manager.reset_facecam_lock(session_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/live/sessions/{session_id}")
def delete_live_session(session_id: str):
    try:
        live_watch_manager.delete_session(session_id)
        return {"ok": True}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Campaign Importer (Dedicated Chrome Profile) & Brief Presets
# ---------------------------------------------------------------------------

@app.get("/api/campaigns")
def api_list_campaigns():
    return {"campaigns": list_campaigns()}


@app.delete("/api/campaigns/{campaign_id}")
def api_delete_campaign(campaign_id: str):
    if not delete_campaign(campaign_id):
        raise HTTPException(status_code=404, detail="Campaign not found.")
    return {"ok": True}


@app.get("/api/campaigns/browser/status")
def api_campaign_browser_status():
    return get_campaign_browser_status()


@app.post("/api/campaigns/browser/open")
def api_open_campaign_browser(payload: CampaignBrowserOpenRequest):
    try:
        return open_campaign_browser(payload.url)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to open campaign browser")
        raise HTTPException(status_code=500, detail=f"Could not launch Chrome: {exc}") from exc


@app.post("/api/campaigns/import-from-browser")
def api_import_campaign_from_browser(payload: CampaignImportBrowserRequest):
    try:
        raw = read_campaign_from_browser(payload.tab_id)
        parsed = enrich_and_parse_campaign(
            raw_text=raw["text"],
            campaign_url=raw["url"],
            page_title=raw["title"],
            links=raw.get("links") or [],
        )
        saved = save_campaign(parsed)
        return {"campaign": saved}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to import campaign from Chrome")
        raise HTTPException(status_code=500, detail=f"Campaign import failed: {exc}") from exc


@app.post("/api/campaigns/parse-text")
def api_parse_campaign_text(payload: CampaignParseTextRequest):
    if not payload.raw_text.strip():
        raise HTTPException(status_code=400, detail="Paste campaign brief text first.")
    parsed = parse_campaign_brief(
        raw_text=payload.raw_text,
        campaign_url=payload.campaign_url,
        page_title=payload.title,
    )
    saved = save_campaign(parsed)
    return {"campaign": saved}


@app.get("/api/sample")
def get_sample_clips():
    """Provides sample demonstration data for quick testing."""
    return {
        "task_id": "sample_demo",
        "status": "completed",
        "source_title": "The Secrets of High-Retention Content",
        "total_duration": 180.0,
        "elapsed_seconds": 24.5,
        "clips": [
            {
                "id": "sample_1",
                "index": 1,
                "title": "The Biggest Mistake 99% Of Creators Make",
                "start_time": 12.4,
                "end_time": 39.8,
                "duration": 27.4,
                "virality_score": 96,
                "hook_type": "contrarian",
                "hook_rationale": "Opens with an intriguing counter-intuitive claim, challenges conventional wisdom, and ends on a curiosity cliffhanger.",
                "video_url": "/media/sample_1.mp4",
                "thumbnail_url": "/media/sample_1_thumb.jpg",
                "seo_pack": {
                    "youtube_shorts": {
                        "title_options": [
                            "The Biggest Mistake 99% Of Creators Make",
                            "Why Most Creators Fail in the First 3 Seconds",
                            "Stop Doing This If You Want Views",
                        ],
                        "description": "The harsh reality about video hooks and viewer retention that nobody tells you.\n\n#shorts #viral #creator",
                        "tags": ["shorts", "viral", "contentcreator", "growth"],
                    },
                    "tiktok": {
                        "caption": "The biggest mistake 99% of creators make wait till the end! #fyp #creator #viral",
                        "hashtags": ["fyp", "foryou", "contentcreator", "viral"],
                    },
                    "instagram_reels": {
                        "caption": "Are you guilty of this? Be honest in the comments\n\n#reels #creators #viral",
                        "call_to_action": "Save this reel for your next upload",
                    },
                },
            }
        ],
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    reload_enabled = os.getenv("RELOAD", "0") == "1"
    logger.info("Starting ClippedAI Engine server on http://%s:%d (reload=%s)", host, port, reload_enabled)
    uvicorn.run("server:app", host=host, port=port, reload=reload_enabled)
