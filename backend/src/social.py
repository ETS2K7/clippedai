"""
Direct official OAuth 2.0 & video publishing integrations for ClippedAI:
  - YouTube Shorts (YouTube Data API v3 resumable upload)
  - Instagram Reels (Instagram Graph API resumable upload -> publish)
  - X / Twitter (X API v2 chunked media upload -> POST /2/tweets)
  - TikTok (Content Posting API v2 Inbox Draft upload or Direct Post)

Tokens are stored locally in backend/.social_tokens.json (gitignored, 0600 perms)
and OAuth app credentials are stored in backend/.env.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import httpx

from config import BACKEND_DIR, get_logger

logger = get_logger(__name__)

TOKENS_FILE = BACKEND_DIR / ".social_tokens.json"

SUPPORTED_PLATFORMS = ("youtube", "instagram", "x", "tiktok")
ALL_OAUTH_PLATFORMS = SUPPORTED_PLATFORMS + ("gdrive",)

SOCIAL_ENV_KEYS = (
    "YOUTUBE_CLIENT_ID",
    "YOUTUBE_CLIENT_SECRET",
    "INSTAGRAM_APP_ID",
    "INSTAGRAM_APP_SECRET",
    "X_CLIENT_ID",
    "X_CLIENT_SECRET",
    "TIKTOK_CLIENT_KEY",
    "TIKTOK_CLIENT_SECRET",
    "SOCIAL_REDIRECT_BASE",
)

PLATFORM_CRED_KEYS: Dict[str, Tuple[str, str]] = {
    "youtube": ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET"),
    "gdrive": ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET"),
    "instagram": ("INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET"),
    "x": ("X_CLIENT_ID", "X_CLIENT_SECRET"),
    "tiktok": ("TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET"),
}

# Short-lived in-memory PKCE + state store for active OAuth attempts
_PENDING_OAUTH: Dict[str, Dict[str, Any]] = {}


def _now_ts() -> float:
    return time.time()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mask(value: str) -> Optional[str]:
    v = value.strip()
    if not v:
        return None
    if len(v) <= 6:
        return "•" * len(v)
    return f"{v[:4]}••••{v[-4:]}"


def _read_tokens() -> Dict[str, Dict[str, Any]]:
    if not TOKENS_FILE.exists():
        return {}
    try:
        data = json.loads(TOKENS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Could not parse %s: %s", TOKENS_FILE, exc)
        return {}


def _write_tokens(tokens: Dict[str, Dict[str, Any]]) -> None:
    TOKENS_FILE.write_text(
        json.dumps(tokens, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    try:
        os.chmod(TOKENS_FILE, 0o600)
    except OSError:
        pass


def get_redirect_uri(platform: str, request_base_url: str) -> str:
    override = os.getenv("SOCIAL_REDIRECT_BASE", "").strip().rstrip("/")
    base = override if override else request_base_url.rstrip("/")
    cb_platform = "youtube" if platform == "gdrive" else platform
    return f"{base}/api/social/auth/{cb_platform}/callback"


def get_platform_credentials(platform: str) -> Tuple[str, str]:
    id_key, secret_key = PLATFORM_CRED_KEYS[platform]
    return os.getenv(id_key, "").strip(), os.getenv(secret_key, "").strip()


def update_social_credentials(updates: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Safely updates allowed social OAuth app keys in backend/.env and os.environ."""
    env_path = BACKEND_DIR / ".env"
    existing_lines: List[str] = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    filtered: Dict[str, str] = {}
    for key, val in updates.items():
        if key not in SOCIAL_ENV_KEYS or val is None:
            continue
        cleaned = val.strip()
        if "\n" in cleaned or "\r" in cleaned:
            raise ValueError(f"Invalid value for {key}")
        filtered[key] = cleaned

    if not filtered:
        return {"updated": []}

    updated_keys = set()
    new_lines: List[str] = []
    for line in existing_lines:
        stripped = line.strip()
        matched = None
        if stripped and not stripped.startswith("#") and "=" in stripped:
            candidate = stripped.split("=", 1)[0].strip()
            if candidate in filtered:
                matched = candidate
        if matched:
            val = filtered[matched]
            if val:
                new_lines.append(f"{matched}={val}")
                os.environ[matched] = val
            else:
                os.environ.pop(matched, None)
            updated_keys.add(matched)
        else:
            new_lines.append(line)

    for key, val in filtered.items():
        if key not in updated_keys:
            if val:
                new_lines.append(f"{key}={val}")
                os.environ[key] = val
            else:
                os.environ.pop(key, None)

    env_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
    return {"updated": sorted(filtered.keys())}


def get_social_status(request_base_url: str) -> Dict[str, Any]:
    """Returns connection status, account handles, redirect URIs, and masked app creds."""
    tokens = _read_tokens()
    platforms: Dict[str, Any] = {}

    for plat in SUPPORTED_PLATFORMS:
        client_id, client_secret = get_platform_credentials(plat)
        tok = tokens.get(plat) or {}
        has_token = bool(tok.get("access_token"))
        id_key, secret_key = PLATFORM_CRED_KEYS[plat]

        platforms[plat] = {
            "platform": plat,
            "app_configured": bool(client_id and (client_secret or plat == "x")),
            "client_id_preview": _mask(client_id),
            "client_secret_configured": bool(client_secret),
            "id_env_key": id_key,
            "secret_env_key": secret_key,
            "connected": has_token,
            "username": tok.get("username"),
            "display_name": tok.get("display_name"),
            "account_id": tok.get("account_id"),
            "connected_at": tok.get("connected_at"),
            "expires_at": tok.get("expires_at"),
            "redirect_uri": get_redirect_uri(plat, request_base_url),
        }

    return {
        "redirect_base": os.getenv("SOCIAL_REDIRECT_BASE", "").strip() or request_base_url.rstrip("/"),
        "platforms": platforms,
    }


def disconnect_platform(platform: str) -> bool:
    if platform not in ALL_OAUTH_PLATFORMS:
        raise ValueError(f"Unsupported platform: {platform}")
    tokens = _read_tokens()
    if platform in tokens:
        del tokens[platform]
        _write_tokens(tokens)
        return True
    return False


# ---------------------------------------------------------------------------
# OAuth 2.0 Authorization Start & Callback
# ---------------------------------------------------------------------------

def _make_pkce() -> Tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _prune_pending_oauth() -> None:
    cutoff = _now_ts() - 900
    expired = [k for k, v in _PENDING_OAUTH.items() if v.get("created_at", 0) < cutoff]
    for k in expired:
        _PENDING_OAUTH.pop(k, None)


def start_oauth(platform: str, request_base_url: str) -> Dict[str, str]:
    if platform not in ALL_OAUTH_PLATFORMS:
        raise ValueError(f"Unsupported platform: {platform}")

    client_id, client_secret = get_platform_credentials(platform)
    if not client_id:
        id_key, _ = PLATFORM_CRED_KEYS[platform]
        raise ValueError(f"Configure {id_key} in Settings -> Social Accounts first.")
    if platform in ("youtube", "gdrive", "instagram", "tiktok") and not client_secret:
        _, sec_key = PLATFORM_CRED_KEYS[platform]
        raise ValueError(f"Configure {sec_key} in Settings -> Social Accounts first.")

    _prune_pending_oauth()
    state = secrets.token_urlsafe(24)
    verifier, challenge = _make_pkce()
    redirect_uri = get_redirect_uri(platform, request_base_url)

    _PENDING_OAUTH[state] = {
        "platform": platform,
        "code_verifier": verifier,
        "redirect_uri": redirect_uri,
        "created_at": _now_ts(),
    }

    if platform in ("youtube", "gdrive"):
        scope = (
            "https://www.googleapis.com/auth/drive.file https://www.googleapis.com/auth/userinfo.email"
            if platform == "gdrive"
            else "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"
        )
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": scope,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        auth_url = f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"
    elif platform == "instagram":
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "instagram_basic,instagram_content_publish,pages_show_list,pages_read_engagement",
            "state": state,
        }
        auth_url = f"https://www.facebook.com/v22.0/dialog/oauth?{urlencode(params)}"
    elif platform == "x":
        params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "scope": "tweet.read tweet.write users.read media.write offline.access",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        auth_url = f"https://x.com/i/oauth2/authorize?{urlencode(params)}"
    elif platform == "tiktok":
        params = {
            "client_key": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "user.info.basic,video.upload,video.publish",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        auth_url = f"https://www.tiktok.com/v2/auth/authorize/?{urlencode(params)}"
    else:
        raise ValueError(f"Unsupported platform: {platform}")

    return {"auth_url": auth_url, "redirect_uri": redirect_uri, "state": state}


def complete_oauth_callback(platform: str, code: str, state: str) -> Dict[str, Any]:
    pending = _PENDING_OAUTH.pop(state, None)
    pending_plat = pending.get("platform") if pending else None
    is_gdrive_via_yt = platform == "youtube" and pending_plat == "gdrive"
    if not pending or (pending_plat != platform and not is_gdrive_via_yt):
        raise ValueError("Invalid or expired OAuth state. Start the connection again from ClippedAI.")

    effective_platform = pending_plat or platform
    redirect_uri = pending["redirect_uri"]
    verifier = pending["code_verifier"]
    client_id, client_secret = get_platform_credentials(effective_platform)

    with httpx.Client(timeout=30.0) as client:
        if effective_platform in ("youtube", "gdrive"):
            tok_resp = client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "code": code,
                    "code_verifier": verifier,
                    "grant_type": "authorization_code",
                    "redirect_uri": redirect_uri,
                },
            )
            tok_resp.raise_for_status()
            tok = tok_resp.json()
            access_token = tok["access_token"]
            refresh_token = tok.get("refresh_token")
            expires_at = _now_ts() + int(tok.get("expires_in", 3600))

            if effective_platform == "gdrive":
                about_resp = client.get(
                    "https://www.googleapis.com/drive/v3/about",
                    params={"fields": "user(displayName,emailAddress,permissionId)"},
                    headers={"Authorization": f"Bearer {access_token}"},
                )
                user_info = about_resp.json().get("user", {}) if about_resp.is_success else {}
                if not user_info.get("emailAddress"):
                    ui_resp = client.get(
                        "https://www.googleapis.com/oauth2/v2/userinfo",
                        headers={"Authorization": f"Bearer {access_token}"},
                    )
                    if ui_resp.is_success:
                        ui_data = ui_resp.json()
                        user_info.setdefault("emailAddress", ui_data.get("email"))
                        user_info.setdefault("displayName", ui_data.get("name") or ui_data.get("email"))
                email = user_info.get("emailAddress") or "Google Drive"
                display_name = user_info.get("displayName") or email
                record = {
                    "access_token": access_token,
                    "refresh_token": refresh_token,
                    "expires_at": expires_at,
                    "account_id": user_info.get("permissionId"),
                    "username": email,
                    "display_name": display_name,
                    "platform_display": "Google Drive",
                    "connected_at": _now_iso(),
                }
            else:
                ch_resp = client.get(
                    "https://www.googleapis.com/youtube/v3/channels",
                    params={"part": "snippet", "mine": "true"},
                    headers={"Authorization": f"Bearer {access_token}"},
                )
                ch_items = ch_resp.json().get("items", []) if ch_resp.is_success else []
                snippet = ch_items[0].get("snippet", {}) if ch_items else {}
                account_id = ch_items[0].get("id") if ch_items else None
                username = snippet.get("customUrl") or snippet.get("title") or "YouTube Channel"
                display_name = snippet.get("title") or username

                record = {
                    "access_token": access_token,
                    "refresh_token": refresh_token,
                    "expires_at": expires_at,
                    "account_id": account_id,
                    "username": username,
                    "display_name": display_name,
                    "connected_at": _now_iso(),
                }

        elif platform == "instagram":
            tok_resp = client.get(
                "https://graph.facebook.com/v22.0/oauth/access_token",
                params={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": redirect_uri,
                    "code": code,
                },
            )
            tok_resp.raise_for_status()
            short_token = tok_resp.json()["access_token"]
            record = _finalize_instagram_token(client, short_token, client_id, client_secret)

        elif platform == "x":
            headers = {"Content-Type": "application/x-www-form-urlencoded"}
            auth = (client_id, client_secret) if client_secret else None
            data = {
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": redirect_uri,
                "code_verifier": verifier,
            }
            if not client_secret:
                data["client_id"] = client_id
            tok_resp = client.post(
                "https://api.x.com/2/oauth2/token",
                data=data,
                headers=headers,
                auth=auth,
            )
            tok_resp.raise_for_status()
            tok = tok_resp.json()
            access_token = tok["access_token"]
            refresh_token = tok.get("refresh_token")
            expires_at = _now_ts() + int(tok.get("expires_in", 7200))

            me_resp = client.get(
                "https://api.x.com/2/users/me",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            me_data = me_resp.json().get("data", {}) if me_resp.is_success else {}
            username = me_data.get("username") or "X Account"
            record = {
                "access_token": access_token,
                "refresh_token": refresh_token,
                "expires_at": expires_at,
                "account_id": me_data.get("id"),
                "username": f"@{username.lstrip('@')}",
                "display_name": me_data.get("name") or username,
                "connected_at": _now_iso(),
            }

        elif platform == "tiktok":
            tok_resp = client.post(
                "https://open.tiktokapis.com/v2/oauth/token/",
                data={
                    "client_key": client_id,
                    "client_secret": client_secret,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": redirect_uri,
                    "code_verifier": verifier,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            tok_resp.raise_for_status()
            tok = tok_resp.json()
            if "access_token" not in tok:
                raise ValueError(tok.get("error_description") or str(tok))
            access_token = tok["access_token"]
            refresh_token = tok.get("refresh_token")
            expires_at = _now_ts() + int(tok.get("expires_in", 86400))

            u_resp = client.get(
                "https://open.tiktokapis.com/v2/user/info/",
                params={"fields": "open_id,display_name,username"},
                headers={"Authorization": f"Bearer {access_token}"},
            )
            u_data = u_resp.json().get("data", {}).get("user", {}) if u_resp.is_success else {}
            uname = u_data.get("username") or u_data.get("display_name") or "TikTok Account"
            record = {
                "access_token": access_token,
                "refresh_token": refresh_token,
                "expires_at": expires_at,
                "account_id": u_data.get("open_id") or tok.get("open_id"),
                "username": f"@{uname.lstrip('@')}" if u_data.get("username") else uname,
                "display_name": u_data.get("display_name") or uname,
                "connected_at": _now_iso(),
            }
        else:
            raise ValueError(f"Unsupported platform: {platform}")

    tokens = _read_tokens()
    tokens[effective_platform] = record
    _write_tokens(tokens)
    return record


def connect_instagram_direct_token(access_token: str) -> Dict[str, Any]:
    """
    Connects an Instagram Business Account directly using a Meta Graph API User Access Token
    (ideal for Meta Development Mode without needing an HTTPS OAuth callback tunnel).
    """
    cleaned = access_token.strip()
    if not cleaned:
        raise ValueError("Access token cannot be empty.")
    app_id, app_secret = get_platform_credentials("instagram")
    with httpx.Client(timeout=30.0) as client:
        record = _finalize_instagram_token(client, cleaned, app_id, app_secret)
    tokens = _read_tokens()
    tokens["instagram"] = record
    _write_tokens(tokens)
    return record


def _finalize_instagram_token(
    client: httpx.Client,
    token: str,
    app_id: str,
    app_secret: str,
) -> Dict[str, Any]:
    long_token = token
    expires_at = _now_ts() + 3600
    if app_id and app_secret:
        try:
            ex = client.get(
                "https://graph.facebook.com/v22.0/oauth/access_token",
                params={
                    "grant_type": "fb_exchange_token",
                    "client_id": app_id,
                    "client_secret": app_secret,
                    "fb_exchange_token": token,
                },
            )
            if ex.is_success and ex.json().get("access_token"):
                ex_data = ex.json()
                long_token = ex_data["access_token"]
                expires_at = _now_ts() + int(ex_data.get("expires_in", 60 * 86400))
        except Exception as exc:
            logger.warning("Instagram long-lived token exchange skipped: %s", exc)

    pages_resp = client.get(
        "https://graph.facebook.com/v22.0/me/accounts",
        params={
            "fields": "id,name,instagram_business_account{id,username,name}",
            "access_token": long_token,
        },
    )
    if not pages_resp.is_success:
        raise ValueError(
            f"Meta Graph API rejected token: {pages_resp.text[:240]}"
        )

    ig_account = None
    for page in pages_resp.json().get("data", []):
        if page.get("instagram_business_account"):
            ig_account = page["instagram_business_account"]
            break

    if not ig_account:
        raise ValueError(
            "No linked Instagram Business Account was found on your Facebook Pages. "
            "Ensure your Instagram account is a Business account linked to a Facebook Page."
        )

    uname = ig_account.get("username") or ig_account.get("name") or ig_account["id"]
    return {
        "access_token": long_token,
        "refresh_token": None,
        "expires_at": expires_at,
        "account_id": ig_account["id"],
        "username": f"@{uname.lstrip('@')}",
        "display_name": ig_account.get("name") or uname,
        "connected_at": _now_iso(),
    }


# ---------------------------------------------------------------------------
# Token Refresh Helpers
# ---------------------------------------------------------------------------

def _ensure_valid_token(platform: str) -> Dict[str, Any]:
    tokens = _read_tokens()
    tok = tokens.get(platform)
    if not tok or not tok.get("access_token"):
        raise RuntimeError(f"{platform.title()} is not connected. Connect it in Settings -> Social Accounts.")

    expires_at = float(tok.get("expires_at") or 0)
    if expires_at and expires_at > _now_ts() + 120:
        return tok

    refresh_token = tok.get("refresh_token")
    if not refresh_token:
        return tok

    client_id, client_secret = get_platform_credentials(platform)
    with httpx.Client(timeout=30.0) as client:
        if platform in ("youtube", "gdrive"):
            resp = client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            tok["access_token"] = data["access_token"]
            tok["expires_at"] = _now_ts() + int(data.get("expires_in", 3600))
        elif platform == "x":
            auth = (client_id, client_secret) if client_secret else None
            payload = {"refresh_token": refresh_token, "grant_type": "refresh_token"}
            if not client_secret:
                payload["client_id"] = client_id
            resp = client.post("https://api.x.com/2/oauth2/token", data=payload, auth=auth)
            resp.raise_for_status()
            data = resp.json()
            tok["access_token"] = data["access_token"]
            if data.get("refresh_token"):
                tok["refresh_token"] = data["refresh_token"]
            tok["expires_at"] = _now_ts() + int(data.get("expires_in", 7200))
        elif platform == "tiktok":
            resp = client.post(
                "https://open.tiktokapis.com/v2/oauth/token/",
                data={
                    "client_key": client_id,
                    "client_secret": client_secret,
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            resp.raise_for_status()
            data = resp.json()
            if "access_token" not in data:
                raise RuntimeError(f"TikTok token refresh failed: {data}")
            tok["access_token"] = data["access_token"]
            if data.get("refresh_token"):
                tok["refresh_token"] = data["refresh_token"]
            tok["expires_at"] = _now_ts() + int(data.get("expires_in", 86400))

    tokens[platform] = tok
    _write_tokens(tokens)
    return tok


# ---------------------------------------------------------------------------
# Direct Official Video Publishers
# ---------------------------------------------------------------------------

def publish_youtube_short(
    video_path: Path,
    title: str,
    description: str,
    tags: Optional[List[str]] = None,
    privacy_status: str = "public",
    thumbnail_path: Optional[Path] = None,
) -> Dict[str, Any]:
    tok = _ensure_valid_token("youtube")
    access_token = tok["access_token"]

    clean_title = (title or video_path.stem).strip()[:98]
    clean_desc = (description or "").strip()
    if "#shorts" not in clean_title.lower() and "#shorts" not in clean_desc.lower():
        clean_desc = f"{clean_desc}\n\n#Shorts".strip()

    if privacy_status not in ("public", "unlisted", "private"):
        privacy_status = "public"

    file_size = video_path.stat().st_size
    metadata = {
        "snippet": {
            "title": clean_title,
            "description": clean_desc[:4900],
            "tags": [t.lstrip("#") for t in (tags or ["shorts"])[:15]],
            "categoryId": "22",
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    thumbnail_uploaded = False
    thumbnail_warning: Optional[str] = None

    with httpx.Client(timeout=120.0) as client:
        init_resp = client.post(
            "https://www.googleapis.com/upload/youtube/v3/videos",
            params={"uploadType": "resumable", "part": "snippet,status"},
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(file_size),
                "X-Upload-Content-Type": "video/mp4",
            },
            json=metadata,
        )
        if not init_resp.is_success:
            raise RuntimeError(f"YouTube upload init failed ({init_resp.status_code}): {init_resp.text[:260]}")

        upload_url = init_resp.headers.get("Location")
        if not upload_url:
            raise RuntimeError("YouTube resumable upload did not return a Location URL.")

        chunk_size = 5 * 1024 * 1024
        video_id = None
        with open(video_path, "rb") as f:
            offset = 0
            while offset < file_size:
                chunk = f.read(chunk_size)
                end = offset + len(chunk) - 1
                put_resp = client.put(
                    upload_url,
                    content=chunk,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{file_size}",
                        "Content-Type": "video/mp4",
                    },
                )
                if put_resp.status_code in (200, 201):
                    video_id = put_resp.json().get("id")
                    break
                if put_resp.status_code != 308:
                    raise RuntimeError(f"YouTube chunk upload failed ({put_resp.status_code}): {put_resp.text[:260]}")
                offset += len(chunk)

        if not video_id:
            raise RuntimeError("YouTube upload finished without returning a video ID.")

        # Attach custom JPEG thumbnail if available (non-fatal if channel is unverified or Shorts rejects it)
        if thumbnail_path and thumbnail_path.is_file():
            try:
                thumb_bytes = thumbnail_path.read_bytes()
                if len(thumb_bytes) <= 2 * 1024 * 1024:
                    thumb_resp = client.post(
                        "https://www.googleapis.com/upload/youtube/v3/thumbnails/set",
                        params={"videoId": video_id, "uploadType": "media"},
                        headers={
                            "Authorization": f"Bearer {access_token}",
                            "Content-Type": "image/jpeg",
                        },
                        content=thumb_bytes,
                    )
                    if thumb_resp.is_success:
                        thumbnail_uploaded = True
                    else:
                        thumbnail_warning = f"Custom thumbnail skipped ({thumb_resp.status_code})"
                        logger.warning(
                            "YouTube thumbnail upload skipped for %s (%s): %s",
                            video_id,
                            thumb_resp.status_code,
                            thumb_resp.text[:200],
                        )
                else:
                    thumbnail_warning = "Custom thumbnail exceeded YouTube 2MB limit"
            except Exception as exc:
                thumbnail_warning = f"Custom thumbnail skipped: {exc}"
                logger.warning("YouTube thumbnail upload error for %s: %s", video_id, exc)

    result: Dict[str, Any] = {
        "platform": "youtube",
        "status": "published",
        "post_id": video_id,
        "url": f"https://www.youtube.com/shorts/{video_id}",
        "privacy_status": privacy_status,
        "thumbnail_uploaded": thumbnail_uploaded,
        "published_at": _now_iso(),
    }
    if thumbnail_warning:
        result["thumbnail_warning"] = thumbnail_warning
    return result


def publish_instagram_reel(
    video_path: Path,
    caption: str,
    thumb_offset_ms: int = 2000,
) -> Dict[str, Any]:
    tok = _ensure_valid_token("instagram")
    access_token = tok["access_token"]
    ig_user_id = tok.get("account_id")
    if not ig_user_id:
        raise RuntimeError("Missing Instagram Business Account ID. Reconnect Instagram in Settings.")

    file_size = video_path.stat().st_size

    with httpx.Client(timeout=120.0) as client:
        # 1. Initialize resumable container (uploads directly from local disk without S3)
        init_resp = client.post(
            f"https://graph.facebook.com/v22.0/{ig_user_id}/media",
            params={"access_token": access_token},
            json={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": (caption or "").strip()[:2200],
                "share_to_feed": True,
                "thumb_offset": max(0, int(thumb_offset_ms)),
            },
        )
        if not init_resp.is_success:
            raise RuntimeError(f"Instagram container init failed ({init_resp.status_code}): {init_resp.text[:260]}")

        init_data = init_resp.json()
        creation_id = init_data.get("id")
        upload_uri = init_data.get("uri")
        if not creation_id or not upload_uri:
            raise RuntimeError(f"Instagram resumable init missing id/uri: {init_data}")

        # 2. Upload binary video to rupload.facebook.com
        video_bytes = video_path.read_bytes()
        up_resp = client.post(
            upload_uri,
            content=video_bytes,
            headers={
                "Authorization": f"OAuth {access_token}",
                "offset": "0",
                "file_size": str(file_size),
                "Content-Type": "application/octet-stream",
            },
        )
        if not up_resp.is_success:
            raise RuntimeError(f"Instagram video upload failed ({up_resp.status_code}): {up_resp.text[:260]}")

        # 3. Poll container processing status
        for _ in range(36):
            st_resp = client.get(
                f"https://graph.facebook.com/v22.0/{creation_id}",
                params={"fields": "status_code,status", "access_token": access_token},
            )
            st_data = st_resp.json() if st_resp.is_success else {}
            code = st_data.get("status_code")
            if code == "FINISHED":
                break
            if code == "ERROR":
                raise RuntimeError(f"Instagram rejected video processing: {st_data}")
            time.sleep(3)
        else:
            raise RuntimeError("Timed out waiting for Instagram to process the Reel.")

        # 4. Publish container
        pub_resp = client.post(
            f"https://graph.facebook.com/v22.0/{ig_user_id}/media_publish",
            params={"access_token": access_token},
            json={"creation_id": creation_id},
        )
        if not pub_resp.is_success:
            raise RuntimeError(f"Instagram publish failed ({pub_resp.status_code}): {pub_resp.text[:260]}")
        media_id = pub_resp.json().get("id")

        # 5. Fetch live permalink
        permalink = None
        if media_id:
            perm_resp = client.get(
                f"https://graph.facebook.com/v22.0/{media_id}",
                params={"fields": "permalink", "access_token": access_token},
            )
            if perm_resp.is_success:
                permalink = perm_resp.json().get("permalink")

    return {
        "platform": "instagram",
        "status": "published",
        "post_id": media_id,
        "url": permalink,
        "published_at": _now_iso(),
    }


def publish_x_video(
    video_path: Path,
    caption: str,
) -> Dict[str, Any]:
    tok = _ensure_valid_token("x")
    access_token = tok["access_token"]
    username = (tok.get("username") or "i").lstrip("@")
    file_size = video_path.stat().st_size
    headers = {"Authorization": f"Bearer {access_token}"}

    with httpx.Client(timeout=120.0) as client:
        # 1. INIT
        init_resp = client.post(
            "https://api.x.com/2/media/upload/initialize",
            headers=headers,
            json={
                "media_type": "video/mp4",
                "total_bytes": file_size,
                "media_category": "tweet_video",
            },
        )
        if not init_resp.is_success:
            raise RuntimeError(f"X media init failed ({init_resp.status_code}): {init_resp.text[:260]}")
        media_id = init_resp.json().get("data", {}).get("id")
        if not media_id:
            raise RuntimeError(f"X media init returned no media id: {init_resp.text[:200]}")

        # 2. APPEND (4 MB chunks)
        chunk_size = 4 * 1024 * 1024
        with open(video_path, "rb") as f:
            seg = 0
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                app_resp = client.post(
                    f"https://api.x.com/2/media/upload/{media_id}/append",
                    headers=headers,
                    data={"segment_index": str(seg)},
                    files={"media": ("chunk.mp4", chunk, "video/mp4")},
                )
                if not app_resp.is_success:
                    raise RuntimeError(f"X media append failed ({app_resp.status_code}): {app_resp.text[:260]}")
                seg += 1

        # 3. FINALIZE
        fin_resp = client.post(
            f"https://api.x.com/2/media/upload/{media_id}/finalize",
            headers=headers,
        )
        if not fin_resp.is_success:
            raise RuntimeError(f"X media finalize failed ({fin_resp.status_code}): {fin_resp.text[:260]}")
        proc_info = fin_resp.json().get("data", {}).get("processing_info")

        # 4. STATUS polling
        while proc_info and proc_info.get("state") in ("pending", "in_progress"):
            wait_s = min(10, max(2, int(proc_info.get("check_after_secs", 3))))
            time.sleep(wait_s)
            st_resp = client.get(
                "https://api.x.com/2/media/upload",
                headers=headers,
                params={"command": "STATUS", "media_id": media_id},
            )
            if not st_resp.is_success:
                raise RuntimeError(f"X media status check failed: {st_resp.text[:240]}")
            proc_info = st_resp.json().get("data", {}).get("processing_info")
            if proc_info and proc_info.get("state") == "failed":
                raise RuntimeError(f"X video processing failed: {proc_info}")

        # 5. Create Tweet
        post_resp = client.post(
            "https://api.x.com/2/tweets",
            headers=headers,
            json={
                "text": (caption or "").strip()[:280],
                "media": {"media_ids": [str(media_id)]},
            },
        )
        if not post_resp.is_success:
            raise RuntimeError(f"X post creation failed ({post_resp.status_code}): {post_resp.text[:260]}")
        tweet_id = post_resp.json().get("data", {}).get("id")

    return {
        "platform": "x",
        "status": "published",
        "post_id": tweet_id,
        "url": f"https://x.com/{username}/status/{tweet_id}" if tweet_id else None,
        "published_at": _now_iso(),
    }


def publish_tiktok_video(
    video_path: Path,
    caption: str,
    mode: str = "inbox",
    privacy_level: str = "SELF_ONLY",
    cover_timestamp_ms: int = 2000,
) -> Dict[str, Any]:
    """
    Uploads a video via TikTok Content Posting API v2.
      - mode="inbox" (default): Sends clip to creator's TikTok app inbox as a draft
        (works immediately on unaudited apps and allows adding trending sounds).
      - mode="direct": Direct Post (requires TikTok audit for PUBLIC_TO_EVERYONE).
    """
    tok = _ensure_valid_token("tiktok")
    access_token = tok["access_token"]
    file_size = video_path.stat().st_size

    # TikTok requires chunk_size between 5MB and 64MB (or exact file_size if <= 64MB)
    chunk_size = file_size if file_size <= 64 * 1024 * 1024 else 10 * 1024 * 1024
    total_chunks = max(1, (file_size + chunk_size - 1) // chunk_size)

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
    }

    if mode == "direct":
        init_url = "https://open.tiktokapis.com/v2/post/publish/video/init/"
        body: Dict[str, Any] = {
            "post_info": {
                "title": (caption or "").strip()[:2200],
                "privacy_level": privacy_level,
                "disable_duet": False,
                "disable_comment": False,
                "disable_stitch": False,
                "video_cover_timestamp_ms": max(0, int(cover_timestamp_ms)),
            },
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": file_size,
                "chunk_size": chunk_size,
                "total_chunk_count": total_chunks,
            },
        }
    else:
        init_url = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
        body = {
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": file_size,
                "chunk_size": chunk_size,
                "total_chunk_count": total_chunks,
            }
        }

    with httpx.Client(timeout=120.0) as client:
        init_resp = client.post(init_url, headers=headers, json=body)
        if not init_resp.is_success:
            raise RuntimeError(f"TikTok upload init failed ({init_resp.status_code}): {init_resp.text[:260]}")
        init_json = init_resp.json()
        err = init_json.get("error", {})
        if err and err.get("code") not in (None, "ok"):
            raise RuntimeError(f"TikTok API error ({err.get('code')}): {err.get('message')}")

        data = init_json.get("data", {})
        publish_id = data.get("publish_id")
        upload_url = data.get("upload_url")
        if not publish_id or not upload_url:
            raise RuntimeError(f"TikTok init missing publish_id/upload_url: {init_json}")

        with open(video_path, "rb") as f:
            offset = 0
            while offset < file_size:
                chunk = f.read(chunk_size)
                end = offset + len(chunk) - 1
                put_resp = client.put(
                    upload_url,
                    content=chunk,
                    headers={
                        "Content-Type": "video/mp4",
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{file_size}",
                    },
                )
                if put_resp.status_code not in (200, 201, 206):
                    raise RuntimeError(f"TikTok chunk upload failed ({put_resp.status_code}): {put_resp.text[:260]}")
                offset += len(chunk)

        # Poll TikTok publish status
        final_status = "PROCESSING_UPLOAD"
        public_post_id = None
        for _ in range(24):
            st_resp = client.post(
                "https://open.tiktokapis.com/v2/post/publish/status/fetch/",
                headers=headers,
                json={"publish_id": publish_id},
            )
            if st_resp.is_success:
                st_data = st_resp.json().get("data", {})
                final_status = st_data.get("status", final_status)
                if final_status in ("PUBLISH_COMPLETE", "SEND_TO_USER_INBOX"):
                    post_ids = st_data.get("publicaly_available_post_id") or []
                    if post_ids:
                        public_post_id = str(post_ids[0])
                    break
                if final_status == "FAILED":
                    raise RuntimeError(
                        f"TikTok publish failed: {st_data.get('fail_reason') or st_data}"
                    )
            time.sleep(3)

    uname = (tok.get("username") or "").lstrip("@")
    live_url = (
        f"https://www.tiktok.com/@{uname}/video/{public_post_id}"
        if (public_post_id and uname)
        else None
    )

    return {
        "platform": "tiktok",
        "status": "draft_sent" if mode != "direct" else "published",
        "post_id": public_post_id or publish_id,
        "url": live_url,
        "mode": mode,
        "published_at": _now_iso(),
    }


# ---------------------------------------------------------------------------
# Per-Project Publication History Persistence
# ---------------------------------------------------------------------------

def _publications_file(clips_root: Path, slug: str) -> Path:
    if not slug or "/" in slug or "\\" in slug or slug in (".", ".."):
        raise ValueError("Invalid project slug")
    root_resolved = clips_root.resolve()
    proj_dir = (root_resolved / slug).resolve()
    if proj_dir.parent != root_resolved or not proj_dir.is_dir():
        raise ValueError(f"Project '{slug}' not found")
    assets_dir = proj_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    return assets_dir / "publications.json"


def load_project_publications(clips_root: Path, slug: str) -> Dict[str, List[Dict[str, Any]]]:
    pub_file = _publications_file(clips_root, slug)
    if not pub_file.exists():
        return {}
    try:
        data = json.loads(pub_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_clip_publications(
    clips_root: Path,
    slug: str,
    clip_index: int,
    records: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    pub_file = _publications_file(clips_root, slug)
    all_pubs = load_project_publications(clips_root, slug)
    key = str(clip_index)
    existing = list(all_pubs.get(key, []))
    existing.extend(records)
    all_pubs[key] = existing
    pub_file.write_text(json.dumps(all_pubs, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_pubs
