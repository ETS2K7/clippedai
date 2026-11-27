"""
Zero-key real-time live stream discovery across Twitch and YouTube Live.

Powers the "Discover Live Streams" panel in Live Watch so creators can filter
top live streams by game/category (e.g. GTA 6, GTA V RP, Fortnite, Just Chatting),
platform, language, and minimum concurrent viewers, then launch Live Watch in 1 click.

Sources:
  - Twitch: Official Helix API when TWITCH_CLIENT_ID + TWITCH_CLIENT_SECRET are set,
    falling back automatically to Twitch's public GQL directory endpoint (zero setup).
  - YouTube Live: Direct live search parsing (`sp=CAMSAkAB`, Live + View Count sort)
    with zero YouTube Data API quota cost.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

import httpx

from config import get_logger

logger = get_logger(__name__)

_TWITCH_PUBLIC_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"
_TWITCH_GQL_URL = "https://gql.twitch.tv/gql"

# Curated category presets mapping user-friendly names -> (twitch_slug, youtube_query)
CATEGORY_PRESETS: Dict[str, Tuple[str, str]] = {
    "gta 6": ("grand-theft-auto-vi", "GTA 6"),
    "gta vi": ("grand-theft-auto-vi", "GTA 6"),
    "grand theft auto vi": ("grand-theft-auto-vi", "GTA 6"),
    "grand theft auto 6": ("grand-theft-auto-vi", "GTA 6"),
    "gta 5": ("grand-theft-auto-v", "GTA 5 RP"),
    "gta v": ("grand-theft-auto-v", "GTA 5 RP"),
    "gta v rp": ("grand-theft-auto-v", "GTA 5 RP"),
    "gta rp": ("grand-theft-auto-v", "GTA RP"),
    "grand theft auto v": ("grand-theft-auto-v", "GTA 5"),
    "fortnite": ("fortnite", "Fortnite"),
    "just chatting": ("just-chatting", "IRL livestream"),
    "minecraft": ("minecraft", "Minecraft"),
    "valorant": ("valorant", "Valorant"),
    "call of duty": ("call-of-duty-warzone", "Call of Duty Warzone"),
    "warzone": ("call-of-duty-warzone", "Call of Duty Warzone"),
    "irl": ("irl", "IRL stream"),
}

_NON_EN_MARKERS_RE = re.compile(
    r"\b(?:ao vivo|en vivo|em directo|directo|en directo|quarto dia|terceiro dia|"
    r"subathon indonesia|lanjut|mabar|part\s*\d+\s*indo|deutsch|français|francais|"
    r"español|espanol|português|portugues|brasil|jugando|probando|jugamos|con amigos|"
    r"vem pra live|hoje|amanha|amanhã|dia\s+\d+|capítulo|capitulo|episodio)\b",
    re.IGNORECASE,
)

# Short-lived in-memory cache so repeated UI filter toggles are instant
_CACHE_LOCK = threading.Lock()
_DISCOVER_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CACHE_TTL_S = 45.0

# Optional Twitch Helix app token cache
_HELIX_TOKEN_LOCK = threading.Lock()
_HELIX_TOKEN: Tuple[str, float] = ("", 0.0)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return slug


def _looks_english(title: str, channel: str = "") -> bool:
    combined = f"{title} {channel}".strip()
    if not combined:
        return True
    if _NON_EN_MARKERS_RE.search(combined):
        return False
    letters = [ch for ch in combined if ch.isalpha()]
    if not letters:
        return True
    ascii_letters = sum(1 for ch in letters if ord(ch) < 128)
    return (ascii_letters / float(len(letters))) >= 0.78


def _resolve_twitch_slug_via_gql(query: str, client: httpx.Client) -> Optional[str]:
    q_low = query.strip().lower()
    if q_low in CATEGORY_PRESETS:
        return CATEGORY_PRESETS[q_low][0]

    gql = """
    query($q: String!) {
      searchCategories(query: $q, first: 3) {
        edges {
          node {
            slug
            displayName
          }
        }
      }
    }
    """
    try:
        resp = client.post(
            _TWITCH_GQL_URL,
            headers={"Client-ID": _TWITCH_PUBLIC_CLIENT_ID, "Content-Type": "application/json"},
            json={"query": gql, "variables": {"q": query.strip()}},
            timeout=8.0,
        )
        edges = (((resp.json().get("data") or {}).get("searchCategories") or {}).get("edges") or [])
        if edges:
            node = edges[0].get("node") or {}
            if node.get("slug"):
                return str(node["slug"])
    except Exception as exc:
        logger.debug("[LiveDiscovery] Twitch category lookup failed for %r: %s", query, exc)
    return _slugify(query) or None


def _get_twitch_helix_token() -> Optional[Tuple[str, str]]:
    global _HELIX_TOKEN
    client_id = (os.getenv("TWITCH_CLIENT_ID") or "").strip()
    client_secret = (os.getenv("TWITCH_CLIENT_SECRET") or "").strip()
    if not client_id or not client_secret:
        return None
    with _HELIX_TOKEN_LOCK:
        tok, exp = _HELIX_TOKEN
        if tok and time.time() < exp - 60:
            return client_id, tok
        try:
            r = httpx.post(
                "https://id.twitch.tv/oauth2/token",
                params={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "grant_type": "client_credentials",
                },
                timeout=8.0,
            )
            r.raise_for_status()
            data = r.json()
            tok = str(data["access_token"])
            exp = time.time() + float(data.get("expires_in", 3600))
            _HELIX_TOKEN = (tok, exp)
            return client_id, tok
        except Exception as exc:
            logger.warning("[LiveDiscovery] Twitch Helix token failed (%s), using public GQL", exc)
            return None


def _discover_twitch_streams(
    query: str,
    limit: int = 24,
    language: str = "all",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {"source": "twitch_gql", "category": query, "total_viewers": 0}
    lang_clean = (language or "all").strip().lower()

    # 1. Optional official Helix API if credentials are configured
    helix = _get_twitch_helix_token()
    if helix:
        cid, tok = helix
        try:
            headers = {"Client-ID": cid, "Authorization": f"Bearer {tok}"}
            q_low = query.strip().lower()
            game_name = "Grand Theft Auto VI" if q_low in ("gta 6", "gta vi", "grand theft auto 6", "grand theft auto vi") else query.strip()
            with httpx.Client(timeout=10.0) as client:
                gr = client.get("https://api.twitch.tv/helix/games", params={"name": game_name}, headers=headers)
                games = (gr.json().get("data") or []) if gr.is_success else []
                if games:
                    game_id = games[0]["id"]
                    meta["category"] = games[0].get("name") or game_name
                    meta["source"] = "twitch_helix"
                    params: Dict[str, Any] = {"game_id": game_id, "first": min(40, max(10, limit))}
                    if lang_clean == "en":
                        params["language"] = "en"
                    sr = client.get("https://api.twitch.tv/helix/streams", params=params, headers=headers)
                    rows = (sr.json().get("data") or []) if sr.is_success else []
                    out: List[Dict[str, Any]] = []
                    for row in rows:
                        login = str(row.get("user_login") or "").strip()
                        if not login:
                            continue
                        thumb = str(row.get("thumbnail_url") or "").replace("{width}", "440").replace("{height}", "248")
                        out.append({
                            "id": f"twitch:{login.lower()}",
                            "platform": "twitch",
                            "channel": str(row.get("user_name") or login),
                            "handle": f"@{login}",
                            "title": str(row.get("title") or f"{login} Live"),
                            "url": f"https://www.twitch.tv/{login}",
                            "viewers": int(row.get("viewer_count") or 0),
                            "language": str(row.get("language") or "en").lower(),
                            "thumbnail_url": thumb,
                            "category": meta["category"],
                        })
                    if out:
                        return out, meta
        except Exception as exc:
            logger.warning("[LiveDiscovery] Twitch Helix query failed (%s), falling back to GQL", exc)

    # 2. Zero-key Twitch public GQL directory query
    try:
        with httpx.Client(timeout=10.0) as client:
            slug = _resolve_twitch_slug_via_gql(query, client)
            if not slug:
                return [], meta

            lang_clause = ", broadcasterLanguages: [EN]" if lang_clean == "en" else ""
            gql = f"""
            query($slug: String!, $first: Int!) {{
              game(slug: $slug) {{
                displayName
                viewersCount
                streams(first: $first, options: {{sort: VIEWER_COUNT{lang_clause}}}) {{
                  edges {{
                    node {{
                      title
                      viewersCount
                      previewImageURL(width: 440, height: 248)
                      broadcaster {{
                        login
                        displayName
                        broadcastSettings {{
                          language
                        }}
                      }}
                    }}
                  }}
                }}
              }}
            }}
            """
            resp = client.post(
                _TWITCH_GQL_URL,
                headers={"Client-ID": _TWITCH_PUBLIC_CLIENT_ID, "Content-Type": "application/json"},
                json={"query": gql, "variables": {"slug": slug, "first": min(40, max(10, limit))}},
            )
            data = resp.json()
            game = (data.get("data") or {}).get("game")
            if not game:
                return [], meta

            meta["category"] = str(game.get("displayName") or query)
            meta["total_viewers"] = int(game.get("viewersCount") or 0)
            edges = ((game.get("streams") or {}).get("edges") or [])
            items: List[Dict[str, Any]] = []
            for edge in edges:
                node = (edge or {}).get("node") or {}
                bc = node.get("broadcaster") or {}
                login = str(bc.get("login") or "").strip()
                if not login:
                    continue
                b_lang = str(((bc.get("broadcastSettings") or {}).get("language")) or "").lower()
                items.append({
                    "id": f"twitch:{login.lower()}",
                    "platform": "twitch",
                    "channel": str(bc.get("displayName") or login),
                    "handle": f"@{login}",
                    "title": str(node.get("title") or f"{login} Live"),
                    "url": f"https://www.twitch.tv/{login}",
                    "viewers": int(node.get("viewersCount") or 0),
                    "language": b_lang or ("en" if lang_clean == "en" else ""),
                    "thumbnail_url": str(node.get("previewImageURL") or ""),
                    "category": meta["category"],
                })
            return items, meta
    except Exception as exc:
        logger.warning("[LiveDiscovery] Twitch GQL discovery failed: %s", exc)
        return [], meta


def _discover_youtube_live_streams(
    query: str,
    limit: int = 20,
    language: str = "all",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {"source": "youtube_live_search"}
    q_low = query.strip().lower()
    yt_query = CATEGORY_PRESETS[q_low][1] if q_low in CATEGORY_PRESETS else query.strip()
    search_term = f"{yt_query} live" if "live" not in yt_query.lower() else yt_query
    lang_clean = (language or "all").strip().lower()

    # sp=CAMSAkAB -> Filter: Live + Sort by: View count
    url = f"https://www.youtube.com/results?search_query={quote_plus(search_term)}&sp=CAMSAkAB"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        resp = httpx.get(url, headers=headers, timeout=10.0, follow_redirects=True)
        resp.raise_for_status()
        match = re.search(r"var ytInitialData = (\{.*?\});</script>", resp.text)
        if not match:
            return [], meta
        data = json.loads(match.group(1))
    except Exception as exc:
        logger.warning("[LiveDiscovery] YouTube Live search failed: %s", exc)
        return [], meta

    found: Dict[str, Dict[str, Any]] = {}

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if "videoRenderer" in obj and isinstance(obj["videoRenderer"], dict):
                v = obj["videoRenderer"]
                vid = str(v.get("videoId") or "").strip()
                if not vid or vid in found:
                    return
                vc_obj = v.get("viewCountText") or {}
                vt = vc_obj.get("simpleText") or "".join(
                    str(r.get("text") or "") for r in (vc_obj.get("runs") or [])
                )
                # Confirm it is actively live right now ("X watching")
                if "watching" not in vt.lower():
                    return
                digits = re.sub(r"[^0-9]", "", vt)
                viewers = int(digits) if digits else 0
                title = "".join(
                    str(r.get("text") or "") for r in ((v.get("title") or {}).get("runs") or [])
                ).strip()
                channel = "".join(
                    str(r.get("text") or "") for r in ((v.get("ownerText") or {}).get("runs") or [])
                ).strip() or "YouTube Live"

                if lang_clean == "en" and not _looks_english(title, channel):
                    return

                thumbs = ((v.get("thumbnail") or {}).get("thumbnails") or [])
                thumb_url = str(thumbs[-1].get("url") or "") if thumbs else f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
                if thumb_url.startswith("//"):
                    thumb_url = "https:" + thumb_url

                found[vid] = {
                    "id": f"youtube:{vid}",
                    "platform": "youtube",
                    "channel": channel,
                    "handle": channel,
                    "title": title or f"{channel} Live",
                    "url": f"https://www.youtube.com/live/{vid}",
                    "viewers": viewers,
                    "language": "en" if _looks_english(title, channel) else "",
                    "thumbnail_url": thumb_url,
                    "category": yt_query,
                }
                return
            for val in obj.values():
                _walk(val)
        elif isinstance(obj, list):
            for it in obj:
                _walk(it)

    _walk(data)
    items = sorted(found.values(), key=lambda x: x["viewers"], reverse=True)[:limit]
    return items, meta


def discover_live_streams(
    query: str = "GTA 6",
    platform: str = "all",
    language: str = "en",
    min_viewers: int = 0,
    limit: int = 24,
    refresh: bool = False,
) -> Dict[str, Any]:
    """
    Discovers top currently live streams across Twitch & YouTube Live sorted by
    concurrent viewer count (highest first).
    """
    clean_query = (query or "GTA 6").strip()[:80] or "GTA 6"
    clean_platform = platform if platform in ("all", "twitch", "youtube") else "all"
    clean_lang = language if language in ("all", "en") else "all"
    clean_min = max(0, int(min_viewers or 0))
    clean_limit = max(4, min(40, int(limit or 24)))

    cache_key = f"{clean_query.lower()}|{clean_platform}|{clean_lang}|{clean_limit}"
    now = time.time()
    if not refresh:
        with _CACHE_LOCK:
            cached = _DISCOVER_CACHE.get(cache_key)
            if cached and (now - cached[0]) <= _CACHE_TTL_S:
                base = cached[1]
                filtered = [s for s in base["streams"] if s["viewers"] >= clean_min]
                return {**base, "streams": filtered, "cached": True}

    twitch_items: List[Dict[str, Any]] = []
    youtube_items: List[Dict[str, Any]] = []
    twitch_meta: Dict[str, Any] = {}
    youtube_meta: Dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="live-discover") as pool:
        f_tw = (
            pool.submit(_discover_twitch_streams, clean_query, clean_limit, clean_lang)
            if clean_platform in ("all", "twitch")
            else None
        )
        f_yt = (
            pool.submit(_discover_youtube_live_streams, clean_query, clean_limit, clean_lang)
            if clean_platform in ("all", "youtube")
            else None
        )
        if f_tw:
            twitch_items, twitch_meta = f_tw.result()
        if f_yt:
            youtube_items, youtube_meta = f_yt.result()

    combined = twitch_items + youtube_items
    combined.sort(key=lambda s: s["viewers"], reverse=True)

    payload = {
        "query": clean_query,
        "platform": clean_platform,
        "language": clean_lang,
        "twitch_category": twitch_meta.get("category") or clean_query,
        "twitch_total_viewers": int(twitch_meta.get("total_viewers") or 0),
        "twitch_count": len(twitch_items),
        "youtube_count": len(youtube_items),
        "fetched_at": time.time(),
        "streams": combined[:clean_limit],
        "cached": False,
    }

    with _CACHE_LOCK:
        _DISCOVER_CACHE[cache_key] = (now, payload)

    filtered = [s for s in payload["streams"] if s["viewers"] >= clean_min]
    return {**payload, "streams": filtered}
