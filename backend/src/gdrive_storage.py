"""
Google Drive storage backend for ClippedAI.
Automatically uploads rendered clips to Google Drive (`ClippedAI/<project>/`),
optionally deletes heavy local MP4/scratch files to keep Mac storage free,
and proxies HTTP Range streams from Drive so the Desktop player still plays clips.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from config import BACKEND_DIR, SOURCES_CACHE_DIR, STORAGE_DIR, get_logger
from src.social import _ensure_valid_token, _read_tokens, get_platform_credentials

logger = get_logger(__name__)

_FOLDER_CACHE: Dict[Tuple[str, str], str] = {}
_FOLDER_LOCK = threading.Lock()
_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB (multiple of 256 KiB required by Drive resumable API)

_GDRIVE_ENV_KEYS = ("GDRIVE_AUTO_UPLOAD", "GDRIVE_DELETE_LOCAL", "GDRIVE_ROOT_FOLDER")


def _env_bool(key: str, default: bool = True) -> bool:
    raw = os.getenv(key, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _persist_env(updates: Dict[str, str]) -> None:
    env_path = BACKEND_DIR / ".env"
    existing_lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    filtered = {k: str(v).strip() for k, v in updates.items() if k in _GDRIVE_ENV_KEYS}
    if not filtered:
        return

    updated = set()
    new_lines: List[str] = []
    for line in existing_lines:
        stripped = line.strip()
        matched = None
        if stripped and not stripped.startswith("#") and "=" in stripped:
            cand = stripped.split("=", 1)[0].strip()
            if cand in filtered:
                matched = cand
        if matched:
            new_lines.append(f"{matched}={filtered[matched]}")
            os.environ[matched] = filtered[matched]
            updated.add(matched)
        else:
            new_lines.append(line)

    for key, val in filtered.items():
        if key not in updated:
            new_lines.append(f"{key}={val}")
            os.environ[key] = val

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def is_gdrive_connected() -> bool:
    tok = _read_tokens().get("gdrive")
    return bool(tok and tok.get("access_token"))


def is_gdrive_enabled() -> bool:
    return is_gdrive_connected() and _env_bool("GDRIVE_AUTO_UPLOAD", default=True)


def should_delete_local() -> bool:
    return _env_bool("GDRIVE_DELETE_LOCAL", default=True)


def get_root_folder_name() -> str:
    return os.getenv("GDRIVE_ROOT_FOLDER", "").strip() or "ClippedAI"


def _compute_local_clips_bytes(clips_dir: Optional[Path]) -> int:
    if not clips_dir or not clips_dir.exists():
        return 0
    total = 0
    for mp4 in clips_dir.glob("*/clip_*.mp4"):
        try:
            total += mp4.stat().st_size
        except OSError:
            pass
    return total


def get_gdrive_status(clips_dir: Optional[Path] = None) -> Dict[str, Any]:
    tokens = _read_tokens()
    tok = tokens.get("gdrive") or {}
    client_id, client_secret = get_platform_credentials("gdrive")
    return {
        "connected": bool(tok.get("access_token")),
        "app_configured": bool(client_id and client_secret),
        "username": tok.get("username"),
        "display_name": tok.get("display_name"),
        "connected_at": tok.get("connected_at"),
        "auto_upload": _env_bool("GDRIVE_AUTO_UPLOAD", default=True),
        "delete_local": _env_bool("GDRIVE_DELETE_LOCAL", default=True),
        "root_folder": get_root_folder_name(),
        "local_clips_bytes": _compute_local_clips_bytes(clips_dir),
    }


def set_gdrive_settings(
    auto_upload: Optional[bool] = None,
    delete_local: Optional[bool] = None,
    root_folder: Optional[str] = None,
) -> Dict[str, Any]:
    updates: Dict[str, str] = {}
    if auto_upload is not None:
        updates["GDRIVE_AUTO_UPLOAD"] = "1" if auto_upload else "0"
    if delete_local is not None:
        updates["GDRIVE_DELETE_LOCAL"] = "1" if delete_local else "0"
    if root_folder is not None:
        cleaned = re.sub(r"[\\/\r\n]+", " ", root_folder).strip()[:80]
        if cleaned:
            updates["GDRIVE_ROOT_FOLDER"] = cleaned
            with _FOLDER_LOCK:
                _FOLDER_CACHE.clear()
    if updates:
        _persist_env(updates)
    return get_gdrive_status()


def _escape_q(val: str) -> str:
    return val.replace("\\", "\\\\").replace("'", "\\'")


def ensure_drive_folder(access_token: str, folder_name: str, parent_id: Optional[str] = None) -> str:
    cache_key = (parent_id or "root", folder_name)
    with _FOLDER_LOCK:
        cached = _FOLDER_CACHE.get(cache_key)
        if cached:
            return cached

    headers = {"Authorization": f"Bearer {access_token}"}
    q_parts = [
        f"name = '{_escape_q(folder_name)}'",
        "mimeType = 'application/vnd.google-apps.folder'",
        "trashed = false",
    ]
    if parent_id:
        q_parts.append(f"'{parent_id}' in parents")

    with httpx.Client(timeout=30.0) as client:
        resp = client.get(
            "https://www.googleapis.com/drive/v3/files",
            params={"q": " and ".join(q_parts), "fields": "files(id,name)", "pageSize": 1},
            headers=headers,
        )
        if resp.is_success:
            files = resp.json().get("files", [])
            if files:
                fid = files[0]["id"]
                with _FOLDER_LOCK:
                    _FOLDER_CACHE[cache_key] = fid
                return fid

        meta: Dict[str, Any] = {
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if parent_id:
            meta["parents"] = [parent_id]
        create_resp = client.post(
            "https://www.googleapis.com/drive/v3/files",
            params={"fields": "id,name"},
            headers={**headers, "Content-Type": "application/json"},
            json=meta,
        )
        if not create_resp.is_success:
            raise RuntimeError(f"Failed creating Google Drive folder '{folder_name}': {create_resp.text[:240]}")
        fid = create_resp.json()["id"]
        with _FOLDER_LOCK:
            _FOLDER_CACHE[cache_key] = fid
        return fid


def upload_file_resumable(
    local_path: Path,
    access_token: str,
    parent_id: str,
    filename: Optional[str] = None,
    mime_type: str = "video/mp4",
) -> Dict[str, Any]:
    if not local_path.exists():
        raise FileNotFoundError(f"Local file missing: {local_path}")

    target_name = filename or local_path.name
    file_size = local_path.stat().st_size
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Type": mime_type,
        "X-Upload-Content-Length": str(file_size),
    }

    with httpx.Client(timeout=180.0) as client:
        init_resp = client.post(
            "https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "resumable", "fields": "id,name,webViewLink,size"},
            headers=headers,
            json={"name": target_name, "parents": [parent_id]},
        )
        if not init_resp.is_success or "location" not in init_resp.headers:
            raise RuntimeError(f"Google Drive upload init failed ({init_resp.status_code}): {init_resp.text[:240]}")

        upload_url = init_resp.headers["location"]
        offset = 0
        with open(local_path, "rb") as fh:
            while offset < file_size:
                chunk = fh.read(_CHUNK_SIZE)
                if not chunk:
                    break
                end = offset + len(chunk) - 1
                put_resp = client.put(
                    upload_url,
                    content=chunk,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{file_size}",
                        "Content-Type": mime_type,
                    },
                )
                if put_resp.status_code in (200, 201):
                    return put_resp.json()
                if put_resp.status_code == 308:
                    offset = end + 1
                    continue
                raise RuntimeError(f"Google Drive chunk upload failed ({put_resp.status_code}): {put_resp.text[:240]}")

    raise RuntimeError("Google Drive upload ended without completion metadata.")


def _safe_drive_filename(idx: int, title: str) -> str:
    clean = re.sub(r"[\\/*?:\"<>|\r\n]+", "", title or "").strip()
    clean = re.sub(r"\s+", "_", clean)[:48].strip("_")
    return f"clip_{idx}_{clean}.mp4" if clean else f"clip_{idx}.mp4"


def upload_clip_to_drive(
    project_slug: str,
    clip_entry: Dict[str, Any],
    delete_local: Optional[bool] = None,
) -> Dict[str, Any]:
    """Uploads a single rendered clip MP4 to Google Drive and optionally deletes local MP4."""
    vid_path_raw = clip_entry.get("video_path")
    if not vid_path_raw:
        return clip_entry
    vid_path = Path(vid_path_raw)
    if not vid_path.exists():
        return clip_entry

    tok = _ensure_valid_token("gdrive")
    access_token = tok["access_token"]
    root_id = ensure_drive_folder(access_token, get_root_folder_name())
    proj_folder_id = ensure_drive_folder(access_token, project_slug, parent_id=root_id)

    idx = int(clip_entry.get("index") or 1)
    drive_name = _safe_drive_filename(idx, str(clip_entry.get("title") or ""))
    uploaded = upload_file_resumable(
        local_path=vid_path,
        access_token=access_token,
        parent_id=proj_folder_id,
        filename=drive_name,
    )

    file_id = uploaded["id"]
    clip_entry["drive_file_id"] = file_id
    clip_entry["drive_url"] = uploaded.get("webViewLink") or f"https://drive.google.com/file/d/{file_id}/view"
    clip_entry["drive_folder_id"] = proj_folder_id
    clip_entry["stored_in_drive"] = True
    clip_entry["file_size_bytes"] = clip_entry.get("file_size_bytes") or vid_path.stat().st_size

    do_delete = should_delete_local() if delete_local is None else delete_local
    if do_delete:
        try:
            vid_path.unlink(missing_ok=True)
            clip_entry["video_url"] = f"/api/gdrive/file/{file_id}"
        except OSError as exc:
            logger.warning("Could not delete local clip %s after Drive upload: %s", vid_path, exc)

    return clip_entry


def sync_project_clips_to_drive(
    project_dir: Path,
    task_dir: Optional[Path] = None,
    delete_local: Optional[bool] = None,
    source_video_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Uploads all un-synced clips in a library project directory to Google Drive."""
    meta_path = project_dir / "assets" / "metadata.json"
    if not meta_path.exists():
        return {"uploaded": 0, "freed_bytes": 0}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    slug = meta.get("slug") or project_dir.name
    do_delete = should_delete_local() if delete_local is None else delete_local
    uploaded_count = 0
    freed_bytes = 0

    new_clips: List[Dict[str, Any]] = []
    for clip in meta.get("clips", []):
        c = dict(clip)
        vp = Path(c["video_path"]) if c.get("video_path") else None
        if vp and vp.exists():
            size_before = vp.stat().st_size
            if not c.get("drive_file_id"):
                c = upload_clip_to_drive(slug, c, delete_local=do_delete)
                uploaded_count += 1
            elif do_delete:
                vp.unlink(missing_ok=True)
                c["video_url"] = f"/api/gdrive/file/{c['drive_file_id']}"
                c["stored_in_drive"] = True
            if do_delete and not vp.exists():
                freed_bytes += size_before
        new_clips.append(c)

    meta["clips"] = new_clips
    tmp_path = meta_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(meta_path)

    if do_delete and task_dir and task_dir.exists():
        shutil.rmtree(task_dir, ignore_errors=True)

    if do_delete and source_video_path:
        try:
            src_resolved = source_video_path.resolve()
            if src_resolved.parent.parent == SOURCES_CACHE_DIR.resolve():
                shutil.rmtree(src_resolved.parent, ignore_errors=True)
        except OSError:
            pass

    return {"uploaded": uploaded_count, "freed_bytes": freed_bytes, "clips": new_clips}


def offload_all_projects_to_drive(clips_dir: Path) -> Dict[str, Any]:
    if not is_gdrive_connected():
        raise RuntimeError("Google Drive is not connected. Connect it in Settings first.")

    total_uploaded = 0
    total_freed = 0
    for proj_dir in sorted(clips_dir.iterdir()):
        if not proj_dir.is_dir():
            continue
        res = sync_project_clips_to_drive(proj_dir, delete_local=True)
        total_uploaded += res.get("uploaded", 0)
        total_freed += res.get("freed_bytes", 0)

    # Also clean finished task scratch folders in STORAGE_DIR
    for task_dir in STORAGE_DIR.glob("task_*"):
        if task_dir.is_dir():
            shutil.rmtree(task_dir, ignore_errors=True)

    return {"uploaded": total_uploaded, "freed_bytes": total_freed}


def stream_drive_file(file_id: str, range_header: Optional[str] = None) -> StreamingResponse:
    """Proxies Google Drive media with HTTP Range support for the Desktop video player."""
    tok = _ensure_valid_token("gdrive")
    req_headers: Dict[str, str] = {"Authorization": f"Bearer {tok['access_token']}"}
    if range_header:
        req_headers["Range"] = range_header

    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
    client = httpx.Client(timeout=60.0)
    req = client.build_request("GET", url, headers=req_headers)
    resp = client.send(req, stream=True)
    if resp.status_code not in (200, 206):
        body = resp.read().decode("utf-8", errors="replace")[:200]
        resp.close()
        client.close()
        raise HTTPException(status_code=resp.status_code, detail=f"Google Drive stream error: {body}")

    out_headers: Dict[str, str] = {"Accept-Ranges": "bytes"}
    for h in ("Content-Range", "Content-Length"):
        if h in resp.headers:
            out_headers[h] = resp.headers[h]

    def _iter_bytes() -> Iterator[bytes]:
        try:
            for chunk in resp.iter_bytes(chunk_size=262144):
                yield chunk
        finally:
            resp.close()
            client.close()

    return StreamingResponse(
        _iter_bytes(),
        status_code=resp.status_code,
        media_type=resp.headers.get("Content-Type", "video/mp4"),
        headers=out_headers,
    )


def download_drive_file_to_path(file_id: str, dest_path: Path) -> Path:
    """Downloads a Google Drive file to a local path (used when publishing Drive-offloaded clips)."""
    tok = _ensure_valid_token("gdrive")
    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
    headers = {"Authorization": f"Bearer {tok['access_token']}"}
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=180.0) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if not resp.is_success:
                raise RuntimeError(f"Google Drive download failed ({resp.status_code}): {resp.text[:200]}")
            with open(dest_path, "wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=262144):
                    fh.write(chunk)
    return dest_path


def delete_project_from_drive(project_dir: Path) -> Dict[str, int]:
    """
    Deletes a Library project's uploaded folder and/or clip files from Google Drive
    using `drive_folder_id` / `drive_file_id` stored in `assets/metadata.json`.
    """
    if not is_gdrive_connected():
        return {"deleted_folders": 0, "deleted_files": 0}

    meta_path = project_dir / "assets" / "metadata.json"
    if not meta_path.is_file():
        return {"deleted_folders": 0, "deleted_files": 0}

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {"deleted_folders": 0, "deleted_files": 0}

    folder_ids = set()
    orphan_file_ids = set()
    for clip in meta.get("clips") or []:
        if not isinstance(clip, dict):
            continue
        fid = clip.get("drive_folder_id")
        file_id = clip.get("drive_file_id")
        if fid:
            folder_ids.add(str(fid))
        elif file_id:
            orphan_file_ids.add(str(file_id))

    if not folder_ids and not orphan_file_ids:
        return {"deleted_folders": 0, "deleted_files": 0}

    tok = _ensure_valid_token("gdrive")
    headers = {"Authorization": f"Bearer {tok['access_token']}"}
    del_folders = 0
    del_files = 0

    with httpx.Client(timeout=30.0) as client:
        for fid in folder_ids:
            resp = client.delete(f"https://www.googleapis.com/drive/v3/files/{fid}", headers=headers)
            if resp.status_code in (200, 204, 404):
                del_folders += 1
            else:
                logger.warning("Google Drive folder delete failed (%s): %s", fid, resp.text[:200])
        for file_id in orphan_file_ids:
            resp = client.delete(f"https://www.googleapis.com/drive/v3/files/{file_id}", headers=headers)
            if resp.status_code in (200, 204, 404):
                del_files += 1
            else:
                logger.warning("Google Drive file delete failed (%s): %s", file_id, resp.text[:200])

    if folder_ids:
        with _FOLDER_LOCK:
            stale = [k for k, v in _FOLDER_CACHE.items() if v in folder_ids]
            for k in stale:
                _FOLDER_CACHE.pop(k, None)

    logger.info(
        "Deleted project '%s' from Google Drive (%d folder(s), %d file(s))",
        project_dir.name,
        del_folders,
        del_files,
    )
    return {"deleted_folders": del_folders, "deleted_files": del_files}
