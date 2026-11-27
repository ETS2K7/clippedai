import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from config import get_gemini_key, get_groq_key, get_logger

logger = get_logger(__name__)

_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
    "why", "how", "who", "whom", "whose", "which", "will", "would", "could",
    "should", "have", "has", "had", "been", "being", "were", "was", "are", "is",
    "dont", "cant", "wont", "didnt", "doesnt", "isnt", "arent", "wasnt", "werent",
    "youre", "theyre", "hes", "shes", "its", "thats", "theres", "heres", "lets",
    "just", "like", "about", "into", "over", "after", "before", "under", "again",
    "then", "than", "them", "they", "their", "there", "these", "those", "your",
    "yours", "ours", "mine", "very", "really", "actually", "literally", "only",
    "more", "most", "some", "such", "make", "made", "gets", "getting", "going",
    "live", "clip", "clips", "video", "short", "shorts", "part", "best", "funny",
    "moment", "moments", "watch", "right", "now",
}


def ms_to_srt_time(ms: float) -> str:
    hours = int(ms // 3600000)
    minutes = int((ms % 3600000) // 60000)
    seconds = int((ms % 60000) // 1000)
    millis = int(ms % 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def ms_to_vtt_time(ms: float) -> str:
    hours = int(ms // 3600000)
    minutes = int((ms % 3600000) // 60000)
    seconds = int((ms % 60000) // 1000)
    millis = int(ms % 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def generate_srt_subtitles(
    words: List[Dict[str, Any]],
    clip_start_s: float,
    clip_end_s: float,
    output_srt_path: str,
) -> str:
    """Generates standard .srt format subtitle file."""
    clip_start_ms = clip_start_s * 1000.0
    clip_end_ms = clip_end_s * 1000.0

    clip_words = [
        w for w in words
        if w.get("start", 0) >= clip_start_ms and w.get("end", 0) <= clip_end_ms
    ]

    entries = []
    current_chunk = []
    max_chunk = 4

    for i, w in enumerate(clip_words):
        current_chunk.append(w)
        if len(current_chunk) >= max_chunk or i == len(clip_words) - 1:
            start_ms = max(0.0, current_chunk[0]["start"] - clip_start_ms)
            end_ms = min(clip_end_ms - clip_start_ms, current_chunk[-1]["end"] - clip_start_ms)
            text = " ".join(cw["text"] for cw in current_chunk)

            entries.append((start_ms, end_ms, text))
            current_chunk = []

    lines = []
    for idx, (s, e, txt) in enumerate(entries, start=1):
        lines.append(str(idx))
        lines.append(f"{ms_to_srt_time(s)} --> {ms_to_srt_time(e)}")
        lines.append(txt)
        lines.append("")

    Path(output_srt_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return output_srt_path


def _clean_hashtag(tag: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]", "", str(tag or "").lstrip("#")).lower()
    return cleaned if len(cleaned) >= 2 else ""


def _clean_tag_phrase(tag: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", str(tag or "").lstrip("#")).strip().lower()
    return cleaned[:40] if len(cleaned) >= 2 else ""


def _extract_topic_keywords(*texts: str) -> List[str]:
    """Extracts meaningful non-stopword topic keywords for offline SEO fallback."""
    seen: set[str] = set()
    keywords: List[str] = []
    combined = " ".join(t for t in texts if t)

    # Detect multi-word popular phrases first (e.g. GTA 6 / GTA VI)
    if re.search(r"\bgta\s*(6|vi)\b", combined, re.I):
        for kw in ("gta6", "gtavi", "gaming"):
            if kw not in seen:
                seen.add(kw)
                keywords.append(kw)

    for raw in re.findall(r"[A-Za-z0-9]+", combined):
        low = raw.lower()
        if len(low) < 3 or low in _STOP_WORDS or low.isdigit() or low in seen:
            continue
        seen.add(low)
        keywords.append(low)
        if len(keywords) >= 6:
            break

    return keywords


def _generate_seo_pack_llm(
    clip_title: str,
    hook_type: str,
    virality_score: int,
    transcript_snippet: str,
    source_title: str = "",
    channel_name: str = "",
    hook_rationale: str = "",
    aspect_ratio: str = "9:16",
    campaign_context: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Uses Vertex AI (`gemini-3.8-flash`) with Groq / Gemini API fallbacks to craft
    niche-accurate, high-CTR titles, descriptions, hashtags, and 2-line thumbnail hooks.
    """
    context_lines = [
        f"Source video / stream title: {source_title or 'Unknown'}",
    ]
    if channel_name:
        context_lines.append(f"Creator / channel: {channel_name}")
    if campaign_context:
        context_lines.append(f"Active campaign / brand context: {campaign_context}")
    context_lines.extend([
        f"Format: {'Gaming split-screen clip' if aspect_ratio == 'gaming_split' else aspect_ratio}",
        f"Draft clip title: {clip_title}",
        f"Hook type: {hook_type} (score: {virality_score}/100)",
    ])
    if hook_rationale:
        context_lines.append(f"Why this moment works: {hook_rationale}")
    context_lines.append(f"Clip transcript: {transcript_snippet[:650]}")

    prompt = (
        "You are an expert short-form growth strategist for YouTube Shorts, TikTok, Instagram Reels, and X.\n"
        "Write high-retention, search-optimized titles, descriptions, captions, and hashtags for this exact clip.\n\n"
        + "\n".join(context_lines)
        + "\n\nSTRICT RULES FOR MAXIMUM REACH & RETENTION:\n"
        "1. Match the ACTUAL niche and tone of the clip (e.g. GTA 6 / livestream comedy / tech commentary). "
        "NEVER use generic business/podcast boilerplate like 'creator growth', '#growthmindset', '#mindset', "
        "'#fyp', '#foryou', '#explorepage', '#viralvideos', 'wait till the end', or 'podcast' unless it actually IS a podcast.\n"
        "2. YouTube Shorts title_options: 3 distinct, punchy titles, EACH strictly under 58 characters so it never truncates on mobile. "
        "Include the real streamer/person/game/company/brand name naturally when known. Create a curiosity gap without spoiling the punchline.\n"
        "3. YouTube Shorts description: 2-3 natural lines with real searchable entity keywords + a short comment-sparking question "
        "+ 4 to 5 hashtags. If the clip/stream is GTA 6, ALWAYS prioritize high-traffic GTA 6 tags (#GTA6 #GTAVI #GTA6Clips #GTA6Gameplay #RockstarGames) alongside the creator/brand tags and #shorts (never generic #GamingClips).\n"
        "4. YouTube Shorts tags: 6 to 10 high-intent lowercase search keywords/phrases (no # symbol), covering 'gta 6', 'gta vi', 'gta 6 gameplay', 'gta 6 clips', 'rockstar games' (when GTA 6), plus the creator and moment.\n"
        "5. TikTok caption: 1 punchy, native-feeling line + 3 to 5 hashtags (for GTA 6, prioritize #GTA6 #GTAVI #GTA6Clips + creator/brand; total under 180 characters so it also works cleanly on X).\n"
        "6. Instagram Reels caption: 1 punchy hook line + 1 short question specifically about THIS clip to drive comments + 4 to 5 hashtags (for GTA 6, prioritize #GTA6 #GTAVI #GTA6Clips #GTA6Moments + creator/brand; no dot spacers).\n"
        "7. thumbnail_hook: 4 to 7 punchy curiosity words (strictly under 38 characters, NO emojis, NO hashtags) used both on the thumbnail and as the clip's opening on-screen retention hook (wraps cleanly across 1-2 lines). Create a curiosity gap with clear standalone context (real person/game/brand + setup) without spoiling the punchline. End with an exclamation mark (!) whenever the hook is exclamatory or high-energy, or (?) when it is a question (e.g. \"Wait until Speed checks the bushes!\", \"Never disrespect a GTA 6 NPC!\", \"Why did this GTA 6 cop vanish?\").\n"
        "8. Keep tone 100% human and concise. No em dashes.\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "thumbnail_hook": "4-7 punchy words with context",\n'
        '  "youtube_shorts": {\n'
        '    "title_options": ["title 1", "title 2", "title 3"],\n'
        '    "description": "2-3 lines + hashtags",\n'
        '    "tags": ["tag 1", "tag 2", "tag 3", "tag 4", "tag 5", "tag 6"]\n'
        "  },\n"
        '  "tiktok": {\n'
        '    "caption": "punchy line #tag1 #tag2 #tag3",\n'
        '    "recommended_sound": "short audio recommendation",\n'
        '    "hashtags": ["tag1", "tag2", "tag3", "tag4"]\n'
        "  },\n"
        '  "instagram_reels": {\n'
        '    "caption": "hook line\\n\\nclip-specific question\\n\\n#tag1 #tag2 #tag3 #tag4",\n'
        '    "call_to_action": "short comment prompt",\n'
        '    "hashtags": ["tag1", "tag2", "tag3", "tag4"]\n'
        "  }\n"
        "}"
    )

    parsed: Optional[Dict[str, Any]] = None

    # 1. Primary: Vertex AI (Gemini 3.8 Flash, thinking_level=LOW for fast/cheap creator copy)
    try:
        from src.vertex_llm import generate_vertex_json

        parsed = generate_vertex_json(
            prompt,
            model="gemini-3.8-flash",
            temperature=0.45,
            thinking_level="LOW",
            tag="SEO",
        )
    except Exception as exc:
        logger.warning("[SEO] Vertex AI failed: %s", exc)

    # 2. Fallback: Groq
    if parsed is None:
        groq_key = get_groq_key()
        if groq_key:
            for model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"):
                try:
                    with httpx.Client(timeout=18.0) as client:
                        resp = client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {groq_key}"},
                            json={
                                "model": model,
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.45,
                                "response_format": {"type": "json_object"},
                            },
                        )
                    if resp.is_success:
                        txt = resp.json()["choices"][0]["message"]["content"]
                        m = re.search(r"\{.*\}", txt, re.S)
                        if m:
                            parsed = json.loads(m.group(0))
                            break
                except Exception as exc:
                    logger.warning("[SEO] Groq %s failed: %s", model, exc)

    if parsed is None:
        gemini_key = get_gemini_key()
        if gemini_key:
            try:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.5-flash:generateContent?key={gemini_key}"
                )
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.45, "responseMimeType": "application/json"},
                }
                with httpx.Client(timeout=18.0) as client:
                    resp = client.post(url, json=payload)
                if resp.is_success:
                    txt = (
                        resp.json()
                        .get("candidates", [{}])[0]
                        .get("content", {})
                        .get("parts", [{}])[0]
                        .get("text", "")
                    )
                    m = re.search(r"\{.*\}", txt, re.S)
                    if m:
                        parsed = json.loads(m.group(0))
            except Exception as exc:
                logger.warning("[SEO] Gemini failed: %s", exc)

    if not isinstance(parsed, dict):
        return None

    # Validate & sanitize LLM output to guarantee schema parity
    yt_raw = parsed.get("youtube_shorts") or {}
    tt_raw = parsed.get("tiktok") or {}
    ig_raw = parsed.get("instagram_reels") or {}

    raw_titles = yt_raw.get("title_options") or []
    yt_titles = [
        str(t).strip().replace("\u2014", "-").replace("\u2013", "-")[:70]
        for t in raw_titles
        if str(t).strip()
    ][:3]
    if not yt_titles:
        return None

    yt_desc = str(yt_raw.get("description") or "").strip().replace("\u2014", "-").replace("\u2013", "-")
    yt_tags = [
        cleaned for cleaned in (_clean_tag_phrase(t) for t in (yt_raw.get("tags") or []))
        if cleaned
    ][:12]

    tt_tags = [
        cleaned for cleaned in (_clean_hashtag(t) for t in (tt_raw.get("hashtags") or []))
        if cleaned
    ][:6]
    tt_caption = str(tt_raw.get("caption") or "").strip().replace("\u2014", "-").replace("\u2013", "-")[:260]
    tt_sound = str(tt_raw.get("recommended_sound") or "Original Audio").strip()[:100]

    ig_tags = [
        cleaned for cleaned in (_clean_hashtag(t) for t in (ig_raw.get("hashtags") or []))
        if cleaned
    ][:6]
    ig_caption = str(ig_raw.get("caption") or "").strip().replace("\u2014", "-").replace("\u2013", "-")
    ig_cta = str(ig_raw.get("call_to_action") or "Drop your reaction below").strip()[:120]

    if not yt_desc or not tt_caption or not ig_caption:
        return None

    thumb_hook = str(parsed.get("thumbnail_hook") or "").strip().replace("\u2014", "-").replace("\u2013", "-")
    thumb_hook = re.sub(r"[#@]\S+", "", thumb_hook).strip()[:42]
    if not thumb_hook:
        thumb_hook = " ".join(yt_titles[0].split()[:6])[:38]

    return {
        "thumbnail_hook": thumb_hook,
        "youtube_shorts": {
            "title_options": yt_titles,
            "description": yt_desc,
            "tags": yt_tags or ["shorts"],
        },
        "tiktok": {
            "caption": tt_caption,
            "recommended_sound": tt_sound,
            "hashtags": tt_tags or ["shorts"],
        },
        "instagram_reels": {
            "caption": ig_caption,
            "call_to_action": ig_cta,
            "hashtags": ig_tags or ["reels"],
        },
    }


def _ensure_required_hashtags(pack: Dict[str, Any], required_hashtags: Optional[List[str]]) -> Dict[str, Any]:
    if not required_hashtags:
        return pack
    clean_req = []
    for t in required_hashtags:
        cleaned = _clean_hashtag(str(t))
        if cleaned and f"#{cleaned}" not in clean_req:
            clean_req.append(f"#{cleaned}")
    if not clean_req:
        return pack

    yt = pack.get("youtube_shorts") or {}
    yt_desc = str(yt.get("description") or "")
    missing_yt = [tag for tag in clean_req if tag.lower() not in yt_desc.lower()]
    if missing_yt:
        yt["description"] = f"{yt_desc.rstrip()} {' '.join(missing_yt)}".strip()
    yt_tags = list(yt.get("tags") or [])
    for tag in clean_req:
        plain = tag.lstrip("#").lower()
        if plain not in [t.lower() for t in yt_tags]:
            yt_tags.insert(0, plain)
    yt["tags"] = yt_tags[:12]
    pack["youtube_shorts"] = yt

    tt = pack.get("tiktok") or {}
    tt_cap = str(tt.get("caption") or "")
    missing_tt = [tag for tag in clean_req if tag.lower() not in tt_cap.lower()]
    if missing_tt:
        tt["caption"] = f"{tt_cap.rstrip()} {' '.join(missing_tt)}".strip()[:220]
    tt_tags = list(tt.get("hashtags") or [])
    for tag in clean_req:
        plain = tag.lstrip("#")
        if plain.lower() not in [t.lower() for t in tt_tags]:
            tt_tags.insert(0, plain)
    tt["hashtags"] = tt_tags[:6]
    pack["tiktok"] = tt

    ig = pack.get("instagram_reels") or {}
    ig_cap = str(ig.get("caption") or "")
    missing_ig = [tag for tag in clean_req if tag.lower() not in ig_cap.lower()]
    if missing_ig:
        ig["caption"] = f"{ig_cap.rstrip()} {' '.join(missing_ig)}".strip()
    ig_tags = list(ig.get("hashtags") or [])
    for tag in clean_req:
        plain = tag.lstrip("#")
        if plain.lower() not in [t.lower() for t in ig_tags]:
            ig_tags.insert(0, plain)
    ig["hashtags"] = ig_tags[:6]
    pack["instagram_reels"] = ig
    return pack


def build_creator_seo_pack(
    clip_title: str,
    hook_type: str,
    virality_score: int,
    transcript_snippet: str,
    source_title: str = "",
    channel_name: str = "",
    hook_rationale: str = "",
    aspect_ratio: str = "9:16",
    campaign_context: str = "",
    required_hashtags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Generates niche-aware, retention- and search-optimized social metadata
    for YouTube Shorts, TikTok, Instagram Reels, and X.
    Uses Vertex AI (`gemini-3.8-flash`) with Groq / Gemini / stopword-filtered fallbacks.
    """
    req_note = (
        f"{campaign_context} (REQUIRED hashtags: {' '.join(required_hashtags)})".strip()
        if required_hashtags
        else campaign_context
    )
    ai_pack = _generate_seo_pack_llm(
        clip_title=clip_title,
        hook_type=hook_type,
        virality_score=virality_score,
        transcript_snippet=transcript_snippet,
        source_title=source_title,
        channel_name=channel_name,
        hook_rationale=hook_rationale,
        aspect_ratio=aspect_ratio,
        campaign_context=req_note,
    )
    if ai_pack is not None:
        return _ensure_required_hashtags(ai_pack, required_hashtags)

    # Clean, entity-aware offline fallback (no hardcoded podcast/mindset clichés or stopword tags)
    clean_title = (clip_title or "Viral Clip").strip()
    keywords = _extract_topic_keywords(channel_name, source_title, clean_title)
    if not keywords:
        keywords = ["gaming", "clips"] if aspect_ratio == "gaming_split" else ["clips", "highlights"]

    hash_tags = [f"#{k}" for k in keywords[:4]]
    yt_hashes = " ".join(["#shorts"] + hash_tags[:3])
    tt_hashes = " ".join(hash_tags[:4])
    ig_hashes = " ".join(["#reels"] + hash_tags[:4])

    prefix = f"{channel_name}: " if (channel_name and channel_name.lower() not in clean_title.lower()) else ""
    primary_title = f"{prefix}{clean_title}"[:60]

    yt_titles = [
        primary_title,
        clean_title[:60],
        f"{clean_title[:48]}..." if len(clean_title) > 48 else f"Wait for this: {clean_title}"[:60],
    ]
    snippet_line = transcript_snippet.strip()[:140]
    yt_description = (
        f"{primary_title}\n\n"
        + (f"\"{snippet_line}\"\n\n" if snippet_line else "")
        + f"What would you have done here?\n\n{yt_hashes}"
    )

    tiktok_caption = f"{primary_title} {tt_hashes}"[:220]
    reels_caption = f"{primary_title}\n\nWhat do you think happened next?\n\n{ig_hashes}"

    thumb_words = clean_title.split()[:6]
    fallback_thumb_hook = " ".join(thumb_words)[:38].strip() or clean_title[:38]

    return _ensure_required_hashtags({
        "thumbnail_hook": fallback_thumb_hook,
        "youtube_shorts": {
            "title_options": yt_titles,
            "description": yt_description,
            "tags": ["shorts"] + keywords[:6],
        },
        "tiktok": {
            "caption": tiktok_caption,
            "recommended_sound": "Original Audio",
            "hashtags": keywords[:5],
        },
        "instagram_reels": {
            "caption": reels_caption,
            "call_to_action": "Drop your reaction in the comments",
            "hashtags": ["reels"] + keywords[:4],
        },
    }, required_hashtags)
