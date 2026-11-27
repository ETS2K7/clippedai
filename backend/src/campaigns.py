"""
Campaign Brief Importer (via dedicated interactive Google Chrome profile) &
Multimodal Visual + Transcript Compliance Checker for ClippedAI.
"""

from __future__ import annotations

import asyncio
import hashlib
import html as html_lib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import cv2
import httpx

from config import STORAGE_DIR, get_gemini_key, get_groq_key, get_logger
from src.vertex_llm import _extract_json_object, _get_vertex_client, get_vertex_config, is_vertex_enabled

logger = get_logger(__name__)

CAMPAIGNS_FILE = STORAGE_DIR / "campaigns.json"
CHROME_PROFILE_DIR = STORAGE_DIR / "chrome_campaign_profile"
CHROME_CDP_PORT = int(os.getenv("CLIPPEDAI_CHROME_CDP_PORT", "9223"))
DEFAULT_CAMPAIGNS_URL = "https://contentrewards.com/c/campaigns"


# ---------------------------------------------------------------------------
# Campaign Storage CRUD
# ---------------------------------------------------------------------------

def _read_campaigns() -> List[Dict[str, Any]]:
    if not CAMPAIGNS_FILE.is_file():
        return []
    try:
        data = json.loads(CAMPAIGNS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception as exc:
        logger.warning("Could not read campaigns.json: %s", exc)
        return []


def _write_campaigns(items: List[Dict[str, Any]]) -> None:
    CAMPAIGNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CAMPAIGNS_FILE.write_text(
        json.dumps(items, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def list_campaigns() -> List[Dict[str, Any]]:
    items = _read_campaigns()
    items.sort(key=lambda x: x.get("updated_at") or x.get("created_at") or "", reverse=True)
    return items


def get_campaign(campaign_id: str) -> Optional[Dict[str, Any]]:
    for item in _read_campaigns():
        if item.get("id") == campaign_id:
            return item
    return None


def save_campaign(campaign: Dict[str, Any]) -> Dict[str, Any]:
    items = _read_campaigns()
    now_iso = datetime.now(timezone.utc).isoformat()
    url_key = (campaign.get("campaign_url") or "").strip().split("?")[0]

    existing_idx = None
    for idx, it in enumerate(items):
        if campaign.get("id") and it.get("id") == campaign["id"]:
            existing_idx = idx
            break
        if url_key and (it.get("campaign_url") or "").strip().split("?")[0] == url_key:
            existing_idx = idx
            break

    if existing_idx is not None:
        cid = items[existing_idx]["id"]
        created_at = items[existing_idx].get("created_at", now_iso)
        items[existing_idx] = {**campaign, "id": cid, "created_at": created_at, "updated_at": now_iso}
        saved = items[existing_idx]
    else:
        cid = campaign.get("id") or f"camp_{uuid.uuid4().hex[:8]}"
        saved = {**campaign, "id": cid, "created_at": now_iso, "updated_at": now_iso}
        items.insert(0, saved)

    _write_campaigns(items)
    return saved


def delete_campaign(campaign_id: str) -> bool:
    items = _read_campaigns()
    filtered = [it for it in items if it.get("id") != campaign_id]
    if len(filtered) == len(items):
        return False
    _write_campaigns(filtered)
    return True


# ---------------------------------------------------------------------------
# Dedicated Interactive Google Chrome Launcher & CDP Tab Reader
# ---------------------------------------------------------------------------

def _find_chrome_executable() -> Optional[str]:
    system = platform.system()
    candidates: List[str] = []
    if system == "Darwin":
        candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
    elif system == "Windows":
        candidates = [
            os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
        ]
    else:
        for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
            found = shutil.which(name)
            if found:
                candidates.append(found)

    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _cdp_list_tabs() -> Optional[List[Dict[str, Any]]]:
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"http://127.0.0.1:{CHROME_CDP_PORT}/json/list")
            if resp.is_success:
                data = resp.json()
                if isinstance(data, list):
                    return [
                        t for t in data
                        if t.get("type") == "page"
                        and not str(t.get("url", "")).startswith("devtools://")
                    ]
    except Exception:
        return None
    return None


def get_campaign_browser_status() -> Dict[str, Any]:
    tabs = _cdp_list_tabs()
    chrome_bin = _find_chrome_executable()
    if tabs is None:
        return {
            "running": False,
            "chrome_installed": bool(chrome_bin),
            "cdp_port": CHROME_CDP_PORT,
            "tabs": [],
        }
    ensure_chrome_import_button_watcher()

    formatted = [
        {
            "id": t.get("id"),
            "title": t.get("title") or "Untitled tab",
            "url": t.get("url") or "",
            "is_campaign_page": bool(re.search(r"contentrewards\.com/.*/campaigns/[0-9a-f-]+", t.get("url") or "", re.I)),
        }
        for t in tabs
    ]
    return {
        "running": True,
        "chrome_installed": bool(chrome_bin),
        "cdp_port": CHROME_CDP_PORT,
        "tabs": formatted,
    }


def open_campaign_browser(url: str = DEFAULT_CAMPAIGNS_URL) -> Dict[str, Any]:
    target_url = (url or DEFAULT_CAMPAIGNS_URL).strip()
    if not re.match(r"^https?://", target_url, re.I):
        target_url = DEFAULT_CAMPAIGNS_URL

    tabs = _cdp_list_tabs()
    if tabs is not None:
        ensure_chrome_import_button_watcher()
        # Chrome with ClippedAI's dedicated profile is already running: open/focus tab
        try:
            with httpx.Client(timeout=4.0) as client:
                client.put(f"http://127.0.0.1:{CHROME_CDP_PORT}/json/new?{quote(target_url, safe=':/?&=')}")
        except Exception as exc:
            logger.warning("Could not open new tab via CDP: %s", exc)
        if platform.system() == "Darwin":
            try:
                subprocess.Popen(
                    ["osascript", "-e", 'tell application "Google Chrome" to activate'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
        return get_campaign_browser_status()

    chrome_bin = _find_chrome_executable()
    if not chrome_bin:
        raise RuntimeError(
            "Google Chrome was not found on this computer. Install Google Chrome or paste the campaign brief directly."
        )

    CHROME_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    # Launch genuine interactive Google Chrome WITHOUT --enable-automation so Google OAuth works cleanly.
    cmd = [
        chrome_bin,
        f"--user-data-dir={CHROME_PROFILE_DIR}",
        f"--remote-debugging-port={CHROME_CDP_PORT}",
        "--no-first-run",
        "--no-default-browser-check",
        target_url,
    ]
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    deadline = time.time() + 8.0
    while time.time() < deadline:
        status = get_campaign_browser_status()
        if status["running"]:
            ensure_chrome_import_button_watcher()
            return status
        time.sleep(0.35)

    ensure_chrome_import_button_watcher()
    return get_campaign_browser_status()


_WATCHER_LOCK = threading.Lock()
_WATCHER_THREAD: Optional[threading.Thread] = None

_INJECT_BUTTON_JS = r"""
(() => {
  const isCampaign = /contentrewards\.com\/.*\/campaigns\/[0-9a-f-]+/i.test(window.location.href);
  const existing = document.getElementById('clippedai-import-fab');
  if (!isCampaign) {
    if (existing) existing.remove();
    return { active: false };
  }
  if (!existing) {
    window.__clippedaiAction = window.__clippedaiAction || null;
    const btn = document.createElement('button');
    btn.id = 'clippedai-import-fab';
    btn.type = 'button';
    btn.textContent = 'Import to ClippedAI';
    Object.assign(btn.style, {
      position: 'fixed',
      right: '24px',
      bottom: '24px',
      zIndex: '2147483647',
      padding: '12px 18px',
      borderRadius: '999px',
      border: '1px solid rgba(255,255,255,0.18)',
      background: '#111111',
      color: '#ffffff',
      fontFamily: '-apple-system, BlinkMacSystemFont, Inter, sans-serif',
      fontSize: '13px',
      fontWeight: '600',
      boxShadow: '0 10px 28px rgba(0,0,0,0.32)',
      cursor: 'pointer',
      transition: 'transform 0.15s ease, background 0.15s ease',
    });
    btn.onmouseenter = () => { btn.style.transform = 'translateY(-1px)'; };
    btn.onmouseleave = () => { btn.style.transform = 'translateY(0)'; };
    btn.onclick = () => {
      if (window.__clippedaiAction === 'pending') return;
      window.__clippedaiAction = 'pending';
      btn.textContent = 'Importing to ClippedAI...';
      btn.style.background = '#27272a';
    };
    document.body.appendChild(btn);
  }
  if (window.__clippedaiAction === 'pending') {
    window.__clippedaiAction = 'processing';
    const links = Array.from(document.querySelectorAll('a[href]')).map(a => ({
      text: (a.innerText || a.textContent || '').trim().slice(0, 120),
      href: a.href || ''
    })).filter(x => x.href && !x.href.startsWith('javascript:'));
    return {
      active: true,
      clicked: true,
      url: window.location.href,
      title: document.title || '',
      text: (document.body ? document.body.innerText : '').slice(0, 24000),
      links: links.slice(0, 120)
    };
  }
  return { active: true, clicked: false };
})()
"""

_MARK_DONE_JS = r"""
(() => {
  window.__clippedaiAction = 'done';
  const btn = document.getElementById('clippedai-import-fab');
  if (btn) {
    btn.textContent = 'Imported to ClippedAI ✓';
    btn.style.background = '#15803d';
    setTimeout(() => {
      window.__clippedaiAction = null;
      if (btn && btn.isConnected) {
        btn.textContent = 'Re-import to ClippedAI';
        btn.style.background = '#111111';
      }
    }, 3500);
  }
})()
"""


def _chrome_button_watcher_loop() -> None:
    while True:
        try:
            tabs = _cdp_list_tabs()
            if tabs is None:
                time.sleep(2.0)
                continue
            for tab in tabs:
                url = str(tab.get("url") or "")
                ws_url = tab.get("webSocketDebuggerUrl")
                if not ws_url or "contentrewards.com" not in url.lower():
                    continue
                try:
                    res = asyncio.run(_cdp_eval_async(ws_url, _INJECT_BUTTON_JS))
                except Exception:
                    continue
                if isinstance(res, dict) and res.get("clicked") and res.get("text"):
                    try:
                        parsed = enrich_and_parse_campaign(
                            raw_text=res["text"],
                            campaign_url=res.get("url", ""),
                            page_title=res.get("title", ""),
                            links=res.get("links") or [],
                        )
                        saved = save_campaign(parsed)
                        logger.info("[CampaignWatcher] Imported '%s' directly from Chrome button!", saved.get("title"))
                        asyncio.run(_cdp_eval_async(ws_url, _MARK_DONE_JS))
                    except Exception as exc:
                        logger.warning("[CampaignWatcher] Direct Chrome import failed: %s", exc)
            time.sleep(1.0)
        except Exception:
            time.sleep(2.0)


def ensure_chrome_import_button_watcher() -> None:
    global _WATCHER_THREAD
    with _WATCHER_LOCK:
        if _WATCHER_THREAD is not None and _WATCHER_THREAD.is_alive():
            return
        _WATCHER_THREAD = threading.Thread(
            target=_chrome_button_watcher_loop,
            daemon=True,
            name="chrome-campaign-btn-watcher",
        )
        _WATCHER_THREAD.start()


async def _cdp_eval_async(ws_url: str, expression: str) -> Any:
    import websockets

    async with websockets.connect(ws_url, max_size=8 * 1024 * 1024, open_timeout=5) as ws:
        await ws.send(
            json.dumps({
                "id": 1,
                "method": "Runtime.evaluate",
                "params": {
                    "expression": expression,
                    "returnByValue": True,
                    "awaitPromise": True,
                },
            })
        )
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=8.0)
            msg = json.loads(raw)
            if msg.get("id") == 1:
                if "error" in msg:
                    raise RuntimeError(f"Chrome CDP error: {msg['error']}")
                res = msg.get("result", {}).get("result", {})
                if res.get("subtype") == "error":
                    raise RuntimeError(res.get("description") or "Page evaluation failed")
                return res.get("value")


def read_campaign_from_browser(tab_id: Optional[str] = None) -> Dict[str, Any]:
    tabs = _cdp_list_tabs()
    if tabs is None:
        raise RuntimeError(
            "ClippedAI's Chrome browser is not open yet. Click 'Open Chrome' first, sign in, and open a campaign page."
        )
    if not tabs:
        raise RuntimeError("No open tabs found in the ClippedAI Chrome window.")

    chosen = None
    if tab_id:
        chosen = next((t for t in tabs if t.get("id") == tab_id), None)
    if chosen is None:
        # Prefer a specific campaign detail page on contentrewards.com
        chosen = next(
            (t for t in tabs if re.search(r"contentrewards\.com/.*/campaigns/[0-9a-f-]+", t.get("url") or "", re.I)),
            None,
        )
    if chosen is None:
        chosen = next((t for t in tabs if "contentrewards.com" in (t.get("url") or "").lower()), None)
    if chosen is None:
        chosen = tabs[0]

    ws_url = chosen.get("webSocketDebuggerUrl")
    if not ws_url:
        raise RuntimeError("Selected Chrome tab does not expose a DevTools debugger URL.")

    js_expr = """
    (() => {
      const links = Array.from(document.querySelectorAll('a[href]')).map(a => ({
        text: (a.innerText || a.textContent || '').trim().slice(0, 120),
        href: a.href || ''
      })).filter(x => x.href && !x.href.startsWith('javascript:'));
      return {
        url: window.location.href,
        title: document.title || '',
        text: (document.body ? document.body.innerText : '').slice(0, 24000),
        links: links.slice(0, 120)
      };
    })()
    """
    payload = asyncio.run(_cdp_eval_async(ws_url, js_expr))
    if not isinstance(payload, dict) or not payload.get("text"):
        raise RuntimeError("Could not read text from the active Chrome tab.")
    return payload


# ---------------------------------------------------------------------------
# Targeted 1-Hop Reference Subpage & Google Drive Watermark Fetchers
# ---------------------------------------------------------------------------

CAMPAIGN_ASSETS_DIR = STORAGE_DIR / "campaign_assets"

_SKIP_DOMAINS = (
    "contentrewards.com",
    "discord.gg",
    "discord.com",
    "x.com",
    "twitter.com",
    "instagram.com",
    "tiktok.com",
    "youtube.com",
    "youtu.be",
    "twitch.tv",
    "kick.com",
    "drive.google.com",
    "apple.com",
    "play.google.com",
    "facebook.com",
)


def _strip_html_to_text(raw_html: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style|noscript|svg|header|footer|nav)\b.*?>.*?</\1>", " ", raw_html)
    cleaned = re.sub(r"(?is)<[^>]+>", "\n", cleaned)
    cleaned = html_lib.unescape(cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _fetch_reference_rules_text(links: List[Dict[str, str]], max_pages: int = 2) -> str:
    """Fetches up to `max_pages` external rules/requirements subpages (1-hop only)."""
    candidates: List[Tuple[int, str, str]] = []
    seen_urls: set[str] = set()
    for ln in links or []:
        href = str(ln.get("href") or "").strip()
        label = str(ln.get("text") or "").strip()
        low_href = href.lower()
        low_lbl = label.lower()
        if not low_href.startswith(("http://", "https://")):
            continue
        if any(dom in low_href for dom in _SKIP_DOMAINS):
            continue
        if low_href in seen_urls or any(low_href.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".zip")):
            continue
        seen_urls.add(low_href)

        score = 0
        if any(k in low_lbl for k in ("rule", "requirement", "brief", "guideline", "info", "detail")):
            score += 10
        if any(k in low_href for k in ("reachclipping", "notion", "docs.google.com", "rule", "campaign")):
            score += 5
        if score > 0:
            candidates.append((score, label, href))

    candidates.sort(key=lambda x: x[0], reverse=True)
    sections: List[str] = []
    for _, label, href in candidates[:max_pages]:
        try:
            with httpx.Client(timeout=6.0, follow_redirects=True) as client:
                resp = client.get(
                    href,
                    headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
                )
            if resp.is_success and "text/html" in (resp.headers.get("content-type") or "").lower():
                txt = _strip_html_to_text(resp.text)[:6000]
                if len(txt) >= 60:
                    sections.append(f"\n--- REFERENCE SUBPAGE ({label or href}) ---\n{txt}")
                    logger.info("[CampaignImport] Fetched reference subpage: %s (%d chars)", href, len(txt))
        except Exception as exc:
            logger.warning("[CampaignImport] Subpage fetch skipped (%s): %s", href, exc)

    return "\n".join(sections)


def _clean_logo_watermark(im: Any) -> Any:
    """
    Strips opaque dark/black pill backgrounds, drops trailing banner taglines after
    wide empty gaps, removes tiny rounded-corner artifacts, and tight-crops to the
    clean transparent brand logo.
    """
    import numpy as np
    from PIL import Image

    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    h, w = r.shape

    # Check if image is opaque with a dark/black background (e.g. pill banner)
    sample_pts = [arr[0, w // 2], arr[h - 1, w // 2], arr[h // 2, w - 1], arr[h - 1, 0]]
    is_opaque = float(a.min()) > 230.0
    is_dark_bg = sum(1 for c in sample_pts if max(c[0], c[1], c[2]) < 35.0) >= 3

    if is_opaque and is_dark_bg:
        mx = np.maximum(np.maximum(r, g), b)
        arr[:, :, 3] = np.clip((mx - 28.0) / 42.0, 0.0, 1.0) * 255.0

    # Strip tiny rounded-corner border smudges (connected to top-left/top-right corners)
    alpha_u8 = np.where(arr[:, :, 3] > 35, 255, 0).astype(np.uint8)
    num_lbls, labels, stats, _ = cv2.connectedComponentsWithStats(alpha_u8, connectivity=8)
    for lbl in range(1, num_lbls):
        lx, ly, lw, lh, area = stats[lbl]
        touches_outer_corner = (lx <= 2 and ly <= 2) or (lx + lw >= w - 2 and ly <= 2)
        if touches_outer_corner and area < (h * w * 0.03):
            arr[labels == lbl, 3] = 0.0

    # If super-wide banner (w/h >= 4.0), split at wide horizontal gap to keep only the brand logo
    col_fg = arr[:, :, 3].max(axis=0) > 40
    fg_xs = np.where(col_fg)[0]
    if len(fg_xs) > 0 and (w / float(max(1, h))) >= 4.0:
        start_x = int(fg_xs[0])
        min_gap = max(35, int(h * 0.65))
        gap_run = 0
        cut_x = w
        for x in range(start_x, w):
            if not col_fg[x]:
                gap_run += 1
                if gap_run >= min_gap:
                    cut_x = x - gap_run + 1
                    break
            else:
                gap_run = 0
        arr = arr[:, :cut_x, :]

    cleaned = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    bbox = cleaned.getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        pad = 6
        cleaned = cleaned.crop((
            max(0, x0 - pad),
            max(0, y0 - pad),
            min(cleaned.width, x1 + pad),
            min(cleaned.height, y1 + pad),
        ))
    return cleaned


def _download_campaign_watermark(
    links: List[Dict[str, str]],
    asset_key: str,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Finds at most 1 Google Drive folder/file or direct PNG link labeled as a watermark/logo
    and downloads the first valid PNG locally (<= 5 MB).
    Returns (local_path, filename, source_url).
    """
    chosen_href = ""
    best_score = -1
    for ln in links or []:
        href = str(ln.get("href") or "").strip()
        label = str(ln.get("text") or "").strip().lower()
        low = href.lower()
        if not low.startswith(("http://", "https://")):
            continue
        is_drive = "drive.google.com/drive/folders/" in low or "drive.google.com/file/d/" in low
        is_direct_png = low.endswith(".png") or ".png?" in low or low.endswith(".webp")
        if not (is_drive or is_direct_png):
            continue
        score = 1
        if any(k in label for k in ("watermark", "logo", "overlay", "asset", "brand")):
            score += 10
        if is_drive:
            score += 3
        if score > best_score:
            best_score = score
            chosen_href = href

    if not chosen_href:
        return None, None, None

    CAMPAIGN_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = CAMPAIGN_ASSETS_DIR / f"{asset_key}_watermark.png"

    try:
        with httpx.Client(timeout=12.0, follow_redirects=True) as client:
            file_id: Optional[str] = None
            file_name = "watermark.png"

            m_folder = re.search(r"drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]+)", chosen_href)
            m_file = re.search(r"drive\.google\.com/file/d/([A-Za-z0-9_-]+)", chosen_href)

            if m_folder:
                folder_id = m_folder.group(1)
                embed_url = f"https://drive.google.com/embeddedfolderview?id={folder_id}#list"
                resp = client.get(
                    embed_url,
                    headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
                )
                matches: List[Tuple[str, str]] = []
                if resp.is_success:
                    matches = re.findall(
                        r'href="https://drive\.google\.com/file/d/([A-Za-z0-9_-]{20,60})/[^"]*"[^>]*>([^<]+\.(?:png|webp))<',
                        resp.text,
                        re.I,
                    )
                if not matches:
                    folder_url = f"https://drive.google.com/drive/folders/{folder_id}"
                    resp2 = client.get(
                        folder_url,
                        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
                    )
                    if resp2.is_success:
                        # Match Drive grid/list DOM: data-id="<id>" ... data-tooltip="<filename> Image"
                        matches = re.findall(
                            r'data-id="([A-Za-z0-9_-]{20,60})"[^>]{0,220}data-tooltip="([^"]+\.(?:png|webp|jpg|jpeg))[^"]*"',
                            resp2.text,
                            re.I,
                        )
                        if not matches:
                            # Match _DRIVE_ivd JSON payload (\x22 escaped quotes)
                            matches = re.findall(
                                r'(?:\\x22|")([A-Za-z0-9_-]{25,60})(?:\\x22|"),\[(?:\\x22|")' + re.escape(folder_id) + r'(?:\\x22|")\],(?:\\x22|")([^"\\]+\.(?:png|webp|jpg|jpeg))(?:\\x22|")',
                                resp2.text,
                                re.I,
                            )
                if matches:
                    matches.sort(key=lambda pair: pair[1].lower())
                    file_id, file_name = matches[0][0], matches[0][1]
            elif m_file:
                file_id = m_file.group(1)

            dl_url = f"https://drive.google.com/uc?export=download&id={file_id}" if file_id else chosen_href
            dl_resp = client.get(
                dl_url,
                headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
            )
            data = dl_resp.content
            if dl_resp.is_success and 64 <= len(data) <= 5 * 1024 * 1024:
                try:
                    from PIL import Image

                    im = _clean_logo_watermark(Image.open(io.BytesIO(data)))
                    im.save(target_path, "PNG")
                    logger.info(
                        "[CampaignImport] Downloaded watermark %s (%dx%d -> PNG) -> %s",
                        file_name,
                        im.width,
                        im.height,
                        target_path,
                    )
                    return str(target_path), file_name, chosen_href
                except Exception as img_exc:
                    logger.warning("[CampaignImport] Watermark bytes could not decode as image: %s", img_exc)
            else:
                logger.warning("[CampaignImport] Watermark download failed (%s, %d bytes)", dl_resp.status_code, len(data))
    except Exception as exc:
        logger.warning("[CampaignImport] Watermark download failed (%s): %s", chosen_href, exc)

    return None, None, chosen_href


def enrich_and_parse_campaign(
    *,
    raw_text: str,
    campaign_url: str = "",
    page_title: str = "",
    links: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    links = links or []
    extra_rules = _fetch_reference_rules_text(links, max_pages=2)
    combined_text = raw_text + extra_rules

    parsed = parse_campaign_brief(
        raw_text=combined_text,
        campaign_url=campaign_url,
        page_title=page_title,
        links=links,
    )

    asset_key = hashlib.md5((campaign_url.split("?")[0] or parsed["title"]).encode("utf-8")).hexdigest()[:10]
    wm_path, wm_name, wm_src = _download_campaign_watermark(links, asset_key)
    if wm_path:
        parsed["watermark_path"] = wm_path
        parsed["watermark_name"] = wm_name
    if wm_src:
        parsed["watermark_source_url"] = wm_src
    return parsed


# ---------------------------------------------------------------------------
# Gemini Brief Parser -> Structured Campaign Preset
# ---------------------------------------------------------------------------

def parse_campaign_brief(
    *,
    raw_text: str,
    campaign_url: str = "",
    page_title: str = "",
    links: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    links = links or []
    link_lines = "\n".join(
        f"- {ln.get('text') or 'Link'}: {ln.get('href')}"
        for ln in links
        if any(dom in (ln.get("href") or "").lower() for dom in ("twitch.tv", "youtube.com", "youtu.be", "kick.com", "drive.google.com", "dropbox.com"))
    )

    prompt = (
        "Extract a structured clipping campaign preset from this webpage text and links.\n"
        f"Page URL: {campaign_url}\n"
        f"Page Title: {page_title}\n"
        f"Relevant Reference Links:\n{link_lines or '(none detected)'}\n\n"
        f"PAGE TEXT:\n{raw_text[:14000]}\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "title": "Campaign name",\n'
        '  "cpm_summary": "e.g. $1.00 / 1K views · $9.8K left",\n'
        '  "platforms": ["youtube", "tiktok", "instagram", "x"],\n'
        '  "reference_url": "best Twitch or YouTube stream/VOD URL from links, or empty string",\n'
        '  "focus_prompt": "concise 1-2 line prompt telling an AI clip picker what qualifies and what to reject",\n'
        '  "required_hashtags": ["#LUXDROP"],\n'
        '  "qualifies": ["short positive rule 1", "short positive rule 2"],\n'
        '  "disqualifies": ["short disqualifying rule 1", "short disqualifying rule 2"]\n'
        "}"
    )

    parsed: Optional[Dict[str, Any]] = None
    try:
        from src.vertex_llm import generate_vertex_json

        parsed = generate_vertex_json(
            prompt,
            model="gemini-3.8-flash",
            temperature=0.2,
            thinking_level="LOW",
            tag="CampaignParse",
        )
    except Exception as exc:
        logger.warning("[CampaignParse] Vertex AI failed: %s", exc)

    if parsed is None:
        groq_key = get_groq_key()
        if groq_key:
            for model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
                try:
                    with httpx.Client(timeout=20.0) as client:
                        resp = client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {groq_key}"},
                            json={
                                "model": model,
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.2,
                                "response_format": {"type": "json_object"},
                            },
                        )
                    if resp.is_success:
                        parsed = _extract_json_object(resp.json()["choices"][0]["message"]["content"])
                        if parsed:
                            break
                except Exception as exc:
                    logger.warning("[CampaignParse] Groq %s failed: %s", model, exc)

    if not isinstance(parsed, dict):
        parsed = {
            "title": page_title.split(":")[0].strip() or "Imported Campaign",
            "cpm_summary": "",
            "platforms": ["youtube", "tiktok", "instagram"],
            "reference_url": "",
            "focus_prompt": raw_text[:280].replace("\n", " ").strip(),
            "qualifies": [],
            "disqualifies": [],
        }

    # Ensure reference_url picks a real Twitch/YouTube link if LLM missed it
    ref_url = str(parsed.get("reference_url") or "").strip()
    if not ref_url:
        for ln in links:
            href = ln.get("href", "")
            if any(dom in href.lower() for dom in ("twitch.tv/", "youtube.com/", "youtu.be/")):
                ref_url = href
                break

    valid_plats = [
        p.lower() for p in (parsed.get("platforms") or [])
        if str(p).lower() in ("youtube", "tiktok", "instagram", "x")
    ]
    req_tags: List[str] = []
    for t in (parsed.get("required_hashtags") or []):
        tag = "#" + re.sub(r"[^A-Za-z0-9_]", "", str(t).lstrip("#"))
        if len(tag) >= 3 and tag not in req_tags:
            req_tags.append(tag)
    if not req_tags:
        # Fallback: detect explicit "#TAG" mentioned near "must include" / "caption" / "hashtag"
        for m in re.finditer(r"(?:must\s+include|include|caption|hashtag)[^\n]{0,40}(#[A-Za-z0-9_]{2,32})", raw_text, re.I):
            tag = "#" + m.group(1).lstrip("#")
            if tag not in req_tags:
                req_tags.append(tag)

    return {
        "title": str(parsed.get("title") or page_title or "Imported Campaign").strip()[:100],
        "campaign_url": campaign_url,
        "cpm_summary": str(parsed.get("cpm_summary") or "").strip()[:100],
        "platforms": valid_plats or ["youtube", "tiktok", "instagram"],
        "reference_url": ref_url,
        "focus_prompt": str(parsed.get("focus_prompt") or "").strip()[:450],
        "required_hashtags": req_tags[:5],
        "qualifies": [str(r).strip() for r in (parsed.get("qualifies") or []) if str(r).strip()][:8],
        "disqualifies": [str(r).strip() for r in (parsed.get("disqualifies") or []) if str(r).strip()][:8],
    }


# ---------------------------------------------------------------------------
# Multimodal Visual + Transcript Campaign Compliance Checker
# ---------------------------------------------------------------------------

def _sample_clip_frames_jpeg(
    video_path: str,
    start_s: float,
    end_s: float,
    count: int = 3,
) -> List[bytes]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    dur = max(1.0, end_s - start_s)
    fracs = [0.2, 0.5, 0.8] if count == 3 else [(i + 1) / (count + 1) for i in range(count)]
    frames_bytes: List[bytes] = []
    try:
        for frac in fracs:
            t = start_s + dur * frac
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            scale = min(1.0, 512.0 / float(max(1, w)))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok_enc:
                frames_bytes.append(buf.tobytes())
    finally:
        cap.release()
    return frames_bytes


def check_campaign_compliance(
    *,
    video_path: str,
    start_s: float,
    end_s: float,
    transcript_text: str,
    campaign: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Inspects 3 sampled frames + transcript against a campaign's Qualifies & Disqualifies
    rules using Gemini 4 Hydrogen multimodal vision.
    """
    qualifies = campaign.get("qualifies") or []
    disqualifies = campaign.get("disqualifies") or []
    if not qualifies and not disqualifies:
        return {
            "compliant": True,
            "confidence": 100,
            "reason": "No campaign rules specified.",
            "matched_rules": [],
            "violated_rules": [],
        }

    frames = _sample_clip_frames_jpeg(video_path, start_s, end_s, count=3)
    qual_block = "\n".join(f"- {r}" for r in qualifies) or "- Matches campaign topic"
    disq_block = "\n".join(f"- {r}" for r in disqualifies) or "- None"
    has_auto_watermark = bool(campaign.get("watermark_path") and os.path.isfile(str(campaign["watermark_path"])))
    has_auto_hashtags = bool(campaign.get("required_hashtags"))
    wm_note = (
        "\nIMPORTANT: ClippedAI will automatically overlay the required campaign watermark/logo and add required hashtags during export. "
        "Do NOT reject raw frames or transcripts for missing the watermark/logo or hashtag.\n"
        if (has_auto_watermark or has_auto_hashtags)
        else ""
    )

    prompt = (
        f"You are a strict campaign compliance reviewer for '{campaign.get('title', 'Campaign')}'.\n"
        "Inspect BOTH the 3 video frames (sampled from start/middle/end of the clip) AND the spoken transcript.\n"
        f"{wm_note}\n"
        f"WHAT QUALIFIES (look for positive evidence in video or speech):\n{qual_block}\n\n"
        f"WHAT DISQUALIFIES (reject immediately if ANY of these appear visually or verbally):\n{disq_block}\n\n"
        f"CLIP TRANSCRIPT:\n{(transcript_text or '(minimal speech)')[:1200]}\n\n"
        "Decide whether this clip passes ALL campaign rules.\n"
        "Return ONLY valid JSON:\n"
        '{"compliant": true, "confidence": 90, "reason": "One short sentence explaining the visual/verbal check", '
        '"matched_rules": ["..."], "violated_rules": []}'
    )

    if is_vertex_enabled():
        try:
            from google.genai import types

            client = _get_vertex_client()
            if client is not None:
                _, _, default_model = get_vertex_config()
                parts: List[Any] = [prompt]
                for fb in frames:
                    parts.append(types.Part.from_bytes(data=fb, mime_type="image/jpeg"))

                t0 = time.time()
                resp = client.models.generate_content(
                    model=default_model,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                    ),
                )
                parsed = _extract_json_object(getattr(resp, "text", "") or "")
                if parsed is not None:
                    logger.info(
                        "[CampaignCheck] Vertex AI (%s, %d frames) completed in %.2fs -> compliant=%s",
                        default_model,
                        len(frames),
                        time.time() - t0,
                        parsed.get("compliant"),
                    )
                    return {
                        "compliant": bool(parsed.get("compliant", True)),
                        "confidence": int(max(0, min(100, round(float(parsed.get("confidence", 80)))))),
                        "reason": str(parsed.get("reason") or "").strip() or "Checked against campaign rules.",
                        "matched_rules": list(parsed.get("matched_rules") or []),
                        "violated_rules": list(parsed.get("violated_rules") or []),
                    }
        except Exception as exc:
            logger.warning("[CampaignCheck] Vertex AI multimodal check failed: %s", exc)

    # Multimodal fallback: Gemini AI Studio (gemini-2.5-flash WITH all 3 frames!)
    gemini_key = get_gemini_key()
    if gemini_key:
        try:
            import base64

            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={gemini_key}"
            )
            parts_api: List[Dict[str, Any]] = [{"text": prompt}]
            for fb in frames:
                parts_api.append({
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(fb).decode("ascii"),
                    }
                })
            t0 = time.time()
            with httpx.Client(timeout=25.0) as client:
                resp = client.post(
                    url,
                    json={
                        "contents": [{"parts": parts_api}],
                        "generationConfig": {
                            "temperature": 0.1,
                            "responseMimeType": "application/json",
                            "thinkingConfig": {"thinkingBudget": 256},
                        },
                    },
                )
            if resp.is_success:
                txt = (
                    resp.json()
                    .get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                parsed = _extract_json_object(txt)
                if parsed is not None:
                    logger.info(
                        "[CampaignCheck] Gemini AI Studio (2.5-flash, %d frames) completed in %.2fs -> compliant=%s",
                        len(frames),
                        time.time() - t0,
                        parsed.get("compliant"),
                    )
                    return {
                        "compliant": bool(parsed.get("compliant", True)),
                        "confidence": int(max(0, min(100, round(float(parsed.get("confidence", 80)))))),
                        "reason": str(parsed.get("reason") or "").strip() or "Checked against campaign rules.",
                        "matched_rules": list(parsed.get("matched_rules") or []),
                        "violated_rules": list(parsed.get("violated_rules") or []),
                    }
        except Exception as exc:
            logger.warning("[CampaignCheck] Gemini AI Studio multimodal check failed: %s", exc)

    # Non-blocking fallback if both Vertex and Gemini AI Studio are unavailable
    return {
        "compliant": True,
        "confidence": 50,
        "reason": "Visual compliance check skipped (vision models unavailable).",
        "matched_rules": [],
        "violated_rules": [],
    }
