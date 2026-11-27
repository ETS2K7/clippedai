"""
Real-time 3-layer Live Watch auto-clipping engine for ClippedAI.

Supports Twitch and YouTube Live streams:
  1. Rolling HLS ring buffer (FFmpeg `-c copy` 6s segments, ~3 min window, near-zero CPU).
  2. 3-Layer Hype Trigger Engine:
       - Layer 1: Unique-chatter Median/MAD velocity + emote/short-burst ratio AND
                  audio loudness/peak Median/MAD + ZCR voice activity (baselines exclude last 10s).
       - Layer 2: Anti-spam & false-positive filters (ignore USERNOTICE raids/subs,
                  drop `!` commands & known bots, penalize single-user floods,
                  suppress static/BRB/ad screens, separate `!clip` quorum override).
       - Layer 3: Soft signal fusion + wave-peak wait (handles 5-15s chat lag) +
                  fast 2s Groq Whisper / Gemini AI Gate + separate candidate/saved cooldowns.
  3. Instant M4 VideoToolbox rendering:
       - Detects streamer facecam once per live stream and locks `facecam_box` for every
         subsequent clip (zero repeat face detection overhead).
       - Appends finished clips directly into `clips/<Stream_Slug>/` for Library & 1-click Publish.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np

from config import (
    FONTS_DIR,
    STORAGE_DIR,
    get_gemini_key,
    get_groq_key,
    get_logger,
)
from src.campaigns import check_campaign_compliance
from src.export_pack import build_creator_seo_pack, generate_srt_subtitles
from src.gaming_layout import analyze_gaming_split_direct, render_gaming_split_plan
from src.library import append_clip_to_library_project, sanitize_project_name
from src.social import (
    SUPPORTED_PLATFORMS,
    publish_instagram_reel,
    publish_tiktok_video,
    publish_x_video,
    publish_youtube_short,
    save_clip_publications,
)
from src.subtitles import generate_subtitles
from src.thumbnails import generate_hook_thumbnail
from src.assemblyai_realtime import AssemblyAIRealtimeTranscriber
from src.transcriber import transcribe_video, transcribe_slice_assemblyai, transcribe_exact_clip_audio
from src.virality import _group_into_sentences, snap_to_natural_boundaries
from src.video_processing import (
    extract_segment,
    merge_and_cleanup,
    render_original_clip_direct,
    track_speaker_and_frame,
)

logger = get_logger(__name__)

LIVE_STORAGE_DIR = (STORAGE_DIR / "live").resolve()
LIVE_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

KNOWN_BOTS = {
    "nightbot",
    "streamelements",
    "fossabot",
    "moobot",
    "streamlabs",
    "wizebot",
    "soundalerts",
    "botrixoficial",
    "sery_bot",
    "kofistreambot",
    "commanderroot",
    "pretzelrocks",
}

HYPE_REGEX = re.compile(
    r"(?i)\b("
    r"lmao+|lmfao+|kekw+|lulw*|omegalul|icant|rofl+|xd+|haha+|hahaha+|jaja+|kkkk+|www+|"
    r"no\s*way|wtf+|omg+|bro+|bruh+|insane|crazy|cooked|clip(\s*(it|that|this))?|"
    r"pog+|poggers|lets\s*go+|w+|l+|cooked|wild|ain'?t\s*no\s*way|nah+|sheesh+|"
    r"monkas|monkaw|catjam|pepelaugh|deadass|holyy*"
    r")\b|[😂🤣💀😭🔥😱😳🤯👏💯]"
)

CLIP_CMD_REGEX = re.compile(r"(?i)(^!clip\b|\bclip\s+(it|that|this)\b)")

SENSITIVITY_THRESHOLDS = {
    "low": 70.0,
    "medium": 55.0,
    "high": 42.0,
}


# ---------------------------------------------------------------------------
# URL Parsing & Live Stream Resolution (Twitch + YouTube Live)
# ---------------------------------------------------------------------------

def parse_live_url(raw_url: str) -> Dict[str, str]:
    """Identifies platform (`twitch` or `youtube`) and channel/video target from a URL."""
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("Live stream URL is required.")

    # Allow shorthand like `twitch.tv/ishowspeed` or `https://www.twitch.tv/ishowspeed`
    if not re.match(r"^https?://", url, re.I):
        if "twitch.tv/" in url.lower() or "youtube.com/" in url.lower() or "youtu.be/" in url.lower():
            url = "https://" + url
        elif re.match(r"^[a-zA-Z0-9_]{3,30}$", url):
            # Bare channel name defaults to Twitch
            return {
                "platform": "twitch",
                "url": f"https://www.twitch.tv/{url.lower()}",
                "channel": url.lower(),
            }
        else:
            raise ValueError("Enter a valid Twitch or YouTube Live URL.")

    m_tw = re.search(r"twitch\.tv/([a-zA-Z0-9_]+)", url, re.I)
    if m_tw:
        channel = m_tw.group(1).lower()
        return {
            "platform": "twitch",
            "url": f"https://www.twitch.tv/{channel}",
            "channel": channel,
        }

    if "youtube.com" in url.lower() or "youtu.be" in url.lower():
        return {
            "platform": "youtube",
            "url": url,
            "channel": "",
        }

    raise ValueError("Unsupported live stream URL. Currently supports Twitch and YouTube Live.")


def resolve_live_stream(raw_url: str) -> Dict[str, Any]:
    """
    Verifies a Twitch or YouTube stream is currently live and resolves its
    direct HLS stream URL + metadata via yt-dlp (with streamlink fallback).
    """
    parsed = parse_live_url(raw_url)
    url = parsed["url"]
    platform = parsed["platform"]

    import yt_dlp

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "best[height<=2160]/bestvideo[height<=2160]+bestaudio/best",
        "noplaylist": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise RuntimeError(f"Could not open live stream ({url}): {exc}") from exc

    if not info:
        raise RuntimeError("No stream metadata returned. Check that the channel is currently live.")

    is_live = bool(info.get("is_live"))
    live_status = str(info.get("live_status") or "")
    if not is_live and live_status != "is_live":
        raise RuntimeError(
            "This channel or video does not appear to be live right now. "
            "For finished streams/VODs, use + New clip instead."
        )

    stream_url = info.get("url")
    audio_url: Optional[str] = None
    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)

    # Prefer HLS (m3u8/m3u8_native) formats for live streams (DASH live fragments are not directly playable in FFmpeg)
    all_fmts = info.get("formats") or []
    m3u8_v = [
        f for f in all_fmts
        if f.get("url")
        and str(f.get("protocol") or "").startswith("m3u8")
        and f.get("vcodec") not in (None, "none")
        and (f.get("height") or 0) <= 2160
    ]
    if m3u8_v:
        m3u8_v.sort(
            key=lambda f: (f.get("height") or 0, f.get("acodec") != "none", f.get("tbr") or 0),
            reverse=True,
        )
        best_v = m3u8_v[0]
        stream_url = best_v["url"]
        width = int(best_v.get("width") or 1920)
        height = int(best_v.get("height") or 1080)
        if best_v.get("acodec") == "none":
            m3u8_a = [
                f for f in all_fmts
                if f.get("url")
                and str(f.get("protocol") or "").startswith("m3u8")
                and f.get("vcodec") in (None, "none")
            ]
            if m3u8_a:
                m3u8_a.sort(key=lambda f: (f.get("abr") or f.get("tbr") or 0, str(f.get("format_id") or "")), reverse=True)
                audio_url = m3u8_a[0]["url"]

    req_fmts = info.get("requested_formats") or []
    if not stream_url and req_fmts:
        for rf in req_fmts:
            vcodec = rf.get("vcodec")
            is_video = vcodec not in (None, "none")
            if is_video and not stream_url and rf.get("url"):
                stream_url = rf["url"]
                width = width or int(rf.get("width") or 1920)
                height = height or int(rf.get("height") or 1080)
            elif not is_video and not audio_url and rf.get("url"):
                audio_url = rf["url"]

    if not stream_url and info.get("formats"):
        # Pick best video format <= 2160p (plus separate audio if split HLS)
        vcands = [
            f for f in info["formats"]
            if f.get("url") and (f.get("height") or 0) <= 2160 and f.get("vcodec") not in (None, "none")
        ]
        if vcands:
            vcands.sort(key=lambda f: (f.get("height") or 0, f.get("tbr") or 0), reverse=True)
            best_v = vcands[0]
            stream_url = best_v["url"]
            width = width or int(best_v.get("width") or 1920)
            height = height or int(best_v.get("height") or 1080)
            if best_v.get("acodec") in (None, "none") and not audio_url:
                acands = [
                    f for f in info["formats"]
                    if f.get("url") and f.get("vcodec") in (None, "none") and f.get("acodec") not in (None, "none")
                ]
                if not acands:
                    acands = [
                        f for f in info["formats"]
                        if f.get("url") and f.get("vcodec") in (None, "none")
                    ]
                if acands:
                    acands.sort(key=lambda f: (f.get("abr") or f.get("tbr") or 0), reverse=True)
                    audio_url = acands[0]["url"]

    if not stream_url:
        raise RuntimeError("Could not extract playable HLS stream URL from live broadcast.")

    # Dedicated low-bandwidth audio-only HLS URL for AssemblyAI Real-Time STT
    # (Twitch offers `audio_only` at ~160 kbps - 50x smaller than downloading 1080p60 a second time!)
    stt_audio_url = audio_url
    if not stt_audio_url:
        audio_only_fmts = [
            f for f in all_fmts
            if f.get("url")
            and str(f.get("protocol") or "").startswith("m3u8")
            and (
                f.get("vcodec") in (None, "none")
                or "audio" in str(f.get("format_id") or "").lower()
            )
        ]
        if audio_only_fmts:
            audio_only_fmts.sort(key=lambda f: (f.get("abr") or f.get("tbr") or 0), reverse=True)
            stt_audio_url = audio_only_fmts[0]["url"]

    channel = parsed["channel"] or str(info.get("uploader_id") or info.get("channel") or info.get("uploader") or "live").lstrip("@")
    title = str(info.get("title") or f"{channel} Live")
    video_id = str(info.get("id") or "")
    width = width or 1920
    height = height or 1080

    return {
        "platform": platform,
        "url": url,
        "channel": channel,
        "title": title,
        "video_id": video_id,
        "stream_url": stream_url,
        "audio_url": audio_url,
        "stt_audio_url": stt_audio_url or stream_url,
        "width": width,
        "height": height,
        "http_headers": info.get("http_headers") or {},
    }


# ---------------------------------------------------------------------------
# 3-Layer Hype Trigger Engine (Pure Python/NumPy - Deterministic & Testable)
# ---------------------------------------------------------------------------

class HypeTriggerEngine:
    """
    Implements the 3-layer livestream trigger decision funnel:
      - Layer 1: Unique-chatter Median/MAD velocity + emote/short-burst ratio,
                 plus Audio RMS/Peak Median/MAD + ZCR human-voice check.
                 All baselines exclude the newest 10s so rising spikes never dilute baselines.
      - Layer 2: False-positive filters (single-user flood penalty, low unique-user penalty,
                 static/BRB frame suppression, `!clip` quorum override).
      - Layer 3: Soft fusion + wave-peak confirmation (waits for chat/reaction wave to peak
                 so the 5-15s viewer reaction lag + streamer punchline are captured cleanly) +
                 separate candidate/saved cooldowns with tier-upgrade bypass.
    """

    def __init__(
        self,
        sensitivity: str = "medium",
        cooldown_seconds: float = 75.0,
        candidate_cooldown_seconds: float = 35.0,
        warmup_seconds: float = 30.0,
    ):
        self.sensitivity = sensitivity if sensitivity in SENSITIVITY_THRESHOLDS else "high"
        self.threshold = SENSITIVITY_THRESHOLDS[self.sensitivity]
        self.cooldown_seconds = max(30.0, float(cooldown_seconds))
        self.candidate_cooldown_seconds = max(15.0, float(candidate_cooldown_seconds))
        self.warmup_seconds = max(10.0, float(warmup_seconds))

        self._lock = threading.Lock()
        self.started_at = time.time()

        # Chat messages: deque of (ts, user_id, text, is_hype, is_clip_cmd, msg_len)
        self._chat_msgs: Deque[Tuple[float, str, str, bool, bool, int]] = deque()
        # Rolling 2s bucket history for baseline: (ts, unique_users_in_10s)
        self._chat_history: Deque[Tuple[float, float]] = deque(maxlen=180)
        # Rolling audio chunk metrics: (ts, rms_db, peak_db, voiced_ratio)
        self._audio_history: Deque[Tuple[float, float, float, float]] = deque(maxlen=60)
        # Recent static/BRB screen flag from video motion check
        self._is_static_screen = False
        self._last_motion_score = 10.0

        # Wave-peak state machine
        self._wave_active = False
        self._wave_start_ts = 0.0
        self._wave_peak_score = 0.0
        self._wave_peak_ts = 0.0
        self._wave_peak_chat = 0.0
        self._wave_peak_audio = 0.0
        self._wave_reason = ""

        # Cooldowns
        self._last_candidate_ts = 0.0
        self._last_saved_clip_ts = 0.0
        self._last_saved_peak_score = 0.0

        # Live telemetry snapshot & sparkline history (last 60 ticks @ 2s = 2 min)
        self._speech_events: Deque[Tuple[float, float, str]] = deque(maxlen=40)
        self._latest_speech_text = ""
        self.latest_telemetry: Dict[str, Any] = {
            "chat_score": 0.0,
            "audio_score": 0.0,
            "speech_score": 0.0,
            "fused_score": 0.0,
            "latest_transcript": "",
            "unique_chatters_10s": 0,
            "msgs_per_min": 0,
            "hype_ratio": 0.0,
            "audio_rms_db": -60.0,
            "is_static_screen": False,
            "wave_active": False,
            "warmup_remaining_s": int(self.warmup_seconds),
            "threshold": self.threshold,
        }
        self.sparkline: Deque[Dict[str, Any]] = deque(maxlen=60)
        self.total_chat_messages = 0

    def add_chat_message(
        self,
        user_id: str,
        text: str,
        emote_count: int = 0,
        ts: Optional[float] = None,
    ) -> None:
        """Ingests a single filtered chat PRIVMSG into the rolling window."""
        now = ts if ts is not None else time.time()
        clean = (text or "").strip()
        if not clean:
            return

        uid = (user_id or "anon").strip().lower()
        if uid in KNOWN_BOTS:
            return

        is_clip_cmd = bool(CLIP_CMD_REGEX.search(clean))
        # Drop bot/giveaway commands (`!raffle`, `!drops`, `!join`, etc.) except `!clip`
        if clean.startswith("!") and not is_clip_cmd:
            return

        is_hype = emote_count > 0 or bool(HYPE_REGEX.search(clean))
        with self._lock:
            self.total_chat_messages += 1
            self._chat_msgs.append((now, uid, clean.lower(), is_hype, is_clip_cmd, len(clean)))
            # Keep last 210s of raw messages
            cutoff = now - 210.0
            while self._chat_msgs and self._chat_msgs[0][0] < cutoff:
                self._chat_msgs.popleft()

    def add_audio_metrics(
        self,
        rms_db: float,
        peak_db: float,
        voiced_ratio: float,
        motion_score: Optional[float] = None,
        ts: Optional[float] = None,
    ) -> None:
        """Ingests audio loudness + ZCR voice ratio + optional video motion score for a finished chunk."""
        now = ts if ts is not None else time.time()
        with self._lock:
            self._audio_history.append((now, float(rms_db), float(peak_db), float(voiced_ratio)))
            if motion_score is not None:
                self._last_motion_score = float(motion_score)
                # Near-zero mean pixel change across 6s = frozen/BRB/static ad screen
                self._is_static_screen = motion_score < 0.85

    def add_speech_signal(
        self,
        text: str,
        score: float,
        ts: Optional[float] = None,
    ) -> None:
        """Ingests a finalized AssemblyAI Real-Time speech turn and its verbal hook score (0..100)."""
        now = ts if ts is not None else time.time()
        clean = (text or "").strip()
        if not clean:
            return
        with self._lock:
            self._latest_speech_text = clean[-140:]
            if score > 0:
                self._speech_events.append((now, float(score), clean[:100]))
                cutoff = now - 30.0
                while self._speech_events and self._speech_events[0][0] < cutoff:
                    self._speech_events.popleft()

    def mark_clip_saved(self, peak_score: float, ts: Optional[float] = None) -> None:
        """Records an accepted clip so saved-clip cooldown + upgrade gating apply."""
        now = ts if ts is not None else time.time()
        with self._lock:
            self._last_saved_clip_ts = now
            self._last_saved_peak_score = float(peak_score)

    def _compute_chat_score_locked(self, now: float) -> Tuple[float, int, int, float, bool]:
        """Computes Layer 1 + Layer 2 chat excitement score (0..100) and `!clip` quorum flag."""
        cutoff = now - 210.0
        while self._chat_msgs and self._chat_msgs[0][0] < cutoff:
            self._chat_msgs.popleft()

        recent_10 = [m for m in self._chat_msgs if m[0] >= now - 10.0]
        recent_60 = [m for m in self._chat_msgs if m[0] >= now - 60.0]
        recent_30_clips = {m[1] for m in self._chat_msgs if m[0] >= now - 30.0 and m[4]}

        clip_quorum = len(recent_30_clips) >= 3

        users_10 = Counter(m[1] for m in recent_10)
        unique_10 = len(users_10)
        total_10 = len(recent_10)
        msgs_per_min = len(recent_60)

        # Record current 10s unique-chatter count in history
        self._chat_history.append((now, float(unique_10)))

        # Baseline strictly excludes the newest 10s (t - 190s .. t - 10s)
        base_vals = [val for (t, val) in self._chat_history if (now - 190.0) <= t <= (now - 10.0)]
        if len(base_vals) < 5:
            return (75.0 if clip_quorum else 0.0), unique_10, msgs_per_min, 0.0, clip_quorum

        med = float(np.median(base_vals))
        mad = float(np.median(np.abs(np.array(base_vals) - med)))
        scale = 1.4826 * max(mad, 0.1 * med, 1.0)
        z_score = (unique_10 - med) / scale
        ratio = unique_10 / max(med, 1.0)

        # Count hype/short/repeat signals per UNIQUE user (1 vote per chatter in the 10s window)
        # so a single spammer sending 30 messages cannot inflate hype_ratio or repeat_ratio.
        user_latest: Dict[str, Tuple[str, bool, int]] = {}
        for (_, uid, txt, is_h, _, mlen) in recent_10:
            prev = user_latest.get(uid)
            if prev is None:
                user_latest[uid] = (txt, is_h, mlen)
            else:
                user_latest[uid] = (txt, prev[1] or is_h, min(prev[2], mlen))

        hype_users = sum(1 for (_, is_h, _) in user_latest.values() if is_h)
        hype_ratio = hype_users / max(1, unique_10)

        # Short synchronized bursts (Lightor insight): short avg len + repeated tokens across unique users
        avg_len = float(np.mean([ml for (_, _, ml) in user_latest.values()])) if user_latest else 50.0
        short_bonus = 12.0 if (unique_10 >= 4 and avg_len <= 16.0) else 0.0

        token_counts = Counter(txt[:24] for (txt, _, _) in user_latest.values())
        repeat_ratio = (token_counts.most_common(1)[0][1] / max(1, unique_10)) if token_counts else 0.0
        repeat_bonus = min(repeat_ratio, 0.6) * 18.0 if unique_10 >= 3 else 0.0

        # Base excitement score from robust z-score + ratio + hype tokens
        raw_score = 0.0
        if z_score > 0.5 and ratio > 1.25:
            raw_score = max(0.0, (ratio - 1.0) * 24.0) + max(0.0, z_score * 8.0)
            raw_score += hype_ratio * 26.0 + short_bonus + repeat_bonus

        # Layer 2: Anti-spam single-user flood penalties
        if total_10 > 0:
            top_user_share = users_10.most_common(1)[0][1] / float(total_10)
            if top_user_share > 0.45 and total_10 >= 6:
                raw_score *= 0.2
            elif unique_10 < 3:
                raw_score *= 0.45

        if clip_quorum:
            raw_score = max(raw_score, 80.0)

        return float(max(0.0, min(100.0, raw_score))), unique_10, msgs_per_min, round(hype_ratio, 3), clip_quorum

    def _compute_audio_score_locked(self, now: float) -> Tuple[float, float]:
        """Computes Layer 1 audio scream/laugh score (0..100) using Median/MAD excluding last 10s."""
        if not self._audio_history:
            return 0.0, -60.0

        latest_ts, latest_rms, latest_peak, latest_voiced = self._audio_history[-1]
        if now - latest_ts > 20.0:
            return 0.0, latest_rms

        # Exclude newest 10s from baseline so screams never inflate baseline
        base = [a for a in self._audio_history if (now - 130.0) <= a[0] <= (now - 10.0)]
        if len(base) < 3:
            return 0.0, latest_rms

        rms_arr = np.array([a[1] for a in base], dtype=np.float32)
        peak_arr = np.array([a[2] for a in base], dtype=np.float32)
        med_rms = float(np.median(rms_arr))
        mad_rms = 1.4826 * float(np.median(np.abs(rms_arr - med_rms))) + 0.75
        med_peak = float(np.median(peak_arr))

        z_rms = (latest_rms - med_rms) / max(0.75, mad_rms)
        peak_bonus = max(0.0, (latest_peak - med_peak) / 3.0)

        # Require human-voiced content (filters constant static/fan/music hiss)
        if latest_voiced < 0.08 or latest_rms < -42.0:
            return 0.0, latest_rms

        score = max(0.0, z_rms * 18.0 + peak_bonus * 8.0)
        return float(min(100.0, score)), latest_rms

    def evaluate_tick(self, ts: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """
        Called every ~2s. Updates telemetry + wave-peak detector and returns a
        trigger event dict when a hype wave finishes peaking (ready to slice & AI-gate).
        """
        now = ts if ts is not None else time.time()
        with self._lock:
            chat_score, unique_10, msgs_per_min, hype_ratio, clip_quorum = self._compute_chat_score_locked(now)
            audio_score, latest_rms = self._compute_audio_score_locked(now)

            # Real-time AssemblyAI speech hook score (decays smoothly over 18s)
            speech_score = 0.0
            for (st, sc, _) in self._speech_events:
                age = now - st
                if 0.0 <= age <= 18.0:
                    decayed = sc * max(0.0, 1.0 - (age / 18.0))
                    if decayed > speech_score:
                        speech_score = decayed

            # Layer 3: Soft fusion of Chat + Audio + Real-Time Speech
            ordered = sorted((chat_score, audio_score, speech_score), reverse=True)
            fused = min(100.0, ordered[0] + 0.42 * ordered[1] + 0.15 * ordered[2])

            warmup_rem = max(0.0, self.warmup_seconds - (now - self.started_at))
            if self._is_static_screen and not clip_quorum:
                fused *= 0.2

            self.latest_telemetry = {
                "chat_score": round(chat_score, 1),
                "audio_score": round(audio_score, 1),
                "speech_score": round(speech_score, 1),
                "fused_score": round(fused, 1),
                "latest_transcript": self._latest_speech_text,
                "unique_chatters_10s": unique_10,
                "msgs_per_min": msgs_per_min,
                "hype_ratio": hype_ratio,
                "audio_rms_db": round(latest_rms, 1),
                "is_static_screen": self._is_static_screen,
                "wave_active": self._wave_active,
                "warmup_remaining_s": int(math.ceil(warmup_rem)),
                "threshold": self.threshold,
            }
            self.sparkline.append({
                "t": int(now),
                "chat": round(chat_score, 1),
                "audio": round(audio_score, 1),
                "fused": round(fused, 1),
            })

            if warmup_rem > 0 and not clip_quorum:
                return None

            # Check cooldowns (with tier-upgrade bypass if hype is dramatically bigger)
            since_cand = now - self._last_candidate_ts
            since_saved = now - self._last_saved_clip_ts
            is_tier_upgrade = (
                self._last_saved_clip_ts > 0
                and since_saved >= 25.0
                and fused >= (self._last_saved_peak_score + 25.0)
                and fused >= 80.0
            )
            in_cooldown = (
                since_cand < self.candidate_cooldown_seconds
                or (since_saved < self.cooldown_seconds and not is_tier_upgrade)
            )
            if in_cooldown and not clip_quorum:
                return None

            # Immediate `!clip` quorum trigger (still wait 6s for reaction wrap-up via wave)
            if clip_quorum and not self._wave_active:
                self._wave_active = True
                self._wave_start_ts = now
                self._wave_peak_score = max(fused, 80.0)
                self._wave_peak_ts = now
                self._wave_peak_chat = chat_score
                self._wave_peak_audio = audio_score
                self._wave_reason = "Viewer !clip quorum"
                self.latest_telemetry["wave_active"] = True
                return None

            if not self._wave_active:
                if fused >= self.threshold:
                    self._wave_active = True
                    self._wave_start_ts = now
                    self._wave_peak_score = fused
                    self._wave_peak_ts = now
                    self._wave_peak_chat = chat_score
                    self._wave_peak_audio = audio_score
                    if chat_score >= 45 and audio_score >= 45:
                        self._wave_reason = "Chat + Audio hype spike"
                    elif speech_score >= 55 and speech_score >= chat_score:
                        self._wave_reason = "Real-time speech hook"
                    elif chat_score >= audio_score:
                        self._wave_reason = "Chat velocity spike"
                    else:
                        self._wave_reason = "Audio scream/reaction spike"
                    self.latest_telemetry["wave_active"] = True
                return None

            # Wave is active: track peak and wait for wave crest or 12-16s post-roll capture
            if fused > self._wave_peak_score:
                self._wave_peak_score = fused
                self._wave_peak_ts = now
                self._wave_peak_chat = max(self._wave_peak_chat, chat_score)
                self._wave_peak_audio = max(self._wave_peak_audio, audio_score)

            wave_elapsed = now - self._wave_start_ts
            since_peak = now - self._wave_peak_ts
            dropped_after_peak = wave_elapsed >= 8.0 and fused <= self._wave_peak_score * 0.72 and since_peak >= 4.0
            stalled_after_peak = wave_elapsed >= 12.0 and since_peak >= 6.0
            hard_cap = wave_elapsed >= 18.0

            if dropped_after_peak or stalled_after_peak or hard_cap:
                event = {
                    "triggered_at": now,
                    "wave_start_ts": self._wave_start_ts,
                    "peak_ts": self._wave_peak_ts,
                    "peak_score": round(self._wave_peak_score, 1),
                    "chat_score": round(self._wave_peak_chat, 1),
                    "audio_score": round(self._wave_peak_audio, 1),
                    "reason": self._wave_reason,
                    "bypass_ai_gate": self._wave_reason == "Viewer !clip quorum",
                }
                self._wave_active = False
                self._last_candidate_ts = now
                self.latest_telemetry["wave_active"] = False
                return event

            return None


# ---------------------------------------------------------------------------
# Live Chat Connectors (Twitch IRC WebSocket + YouTube Live Chat)
# ---------------------------------------------------------------------------

class TwitchChatListener:
    """Anonymous read-only Twitch IRC listener via WebSocket (no Twitch login required)."""

    def __init__(self, channel: str, engine: HypeTriggerEngine, on_status: Callable[[str], None]):
        self.channel = channel.lower().lstrip("#")
        self.engine = engine
        self.on_status = on_status
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"twitch-chat-{self.channel}")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _run(self) -> None:
        asyncio.run(self._async_loop())

    async def _async_loop(self) -> None:
        import websockets

        nick = f"justinfan{random.randint(10000, 99999)}"
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    "wss://irc-ws.chat.twitch.tv:443",
                    ping_interval=30,
                    ping_timeout=15,
                    open_timeout=15,
                ) as ws:
                    await ws.send("CAP REQ :twitch.tv/tags")
                    await ws.send("PASS SCHMOOPIIE")
                    await ws.send(f"NICK {nick}")
                    await ws.send(f"JOIN #{self.channel}")
                    self.on_status(f"Connected to Twitch chat #{self.channel}")

                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue
                        for line in str(raw).splitlines():
                            if line.startswith("PING"):
                                await ws.send(line.replace("PING", "PONG", 1))
                                continue
                            self._parse_irc_line(line)
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.warning("[TwitchChat %s] Reconnecting after error: %s", self.channel, exc)
                self.on_status("Reconnecting to Twitch chat...")
                await asyncio.sleep(3.0)

    def _parse_irc_line(self, line: str) -> None:
        # Strictly parse PRIVMSG only (ignores USERNOTICE raids, subgifts, hype trains)
        if " PRIVMSG #" not in line:
            return
        tags_part = ""
        rest = line
        if line.startswith("@"):
            parts = line.split(" ", 1)
            if len(parts) < 2:
                return
            tags_part, rest = parts[0][1:], parts[1]

        tags: Dict[str, str] = {}
        for kv in tags_part.split(";"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                tags[k] = v

        # Extract message text after `PRIVMSG #chan :`
        m = re.search(r"PRIVMSG #\S+ :(.*)$", rest)
        if not m:
            return
        msg_text = m.group(1)

        user_id = tags.get("user-id") or tags.get("display-name") or ""
        if not user_id:
            m_u = re.match(r":([^!]+)!", rest)
            user_id = m_u.group(1) if m_u else "anon"

        # Count Twitch emotes from IRCv3 `emotes=` tag
        emotes_tag = tags.get("emotes", "")
        emote_count = emotes_tag.count(":") if emotes_tag else 0

        self.engine.add_chat_message(user_id=user_id, text=msg_text, emote_count=emote_count)


class YouTubeLiveChatListener:
    """
    Polls YouTube Live Chat natively via YouTube's public Innertube continuation
    endpoint (zero API key or quota required). Ignores paid/membership/system cards.
    """

    def __init__(self, watch_url: str, video_id: str, engine: HypeTriggerEngine, on_status: Callable[[str], None]):
        self.watch_url = watch_url
        self.video_id = video_id
        self.engine = engine
        self.on_status = on_status
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"yt-chat-{self.video_id}")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _fetch_initial_chat_tokens(self, client: httpx.Client) -> Tuple[Optional[str], Optional[str]]:
        target = f"https://www.youtube.com/watch?v={self.video_id}" if self.video_id else self.watch_url
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
        resp = client.get(target, headers=headers, follow_redirects=True, timeout=15.0)
        html = resp.text
        m_key = re.search(r'"INNERTUBE_API_KEY":"([^"]+)"', html)
        # Prefer live chat continuation inside liveChatRenderer
        m_cont = re.search(r'"liveChatRenderer".*?"continuation":"([^"]+)"', html, re.S)
        if not m_cont:
            m_cont = re.search(r'"reloadContinuationData":\{"continuation":"([^"]+)"', html)
        return (m_key.group(1) if m_key else None), (m_cont.group(1) if m_cont else None)

    def _run(self) -> None:
        with httpx.Client(timeout=15.0) as client:
            api_key: Optional[str] = None
            continuation: Optional[str] = None
            seen_ids: Deque[str] = deque(maxlen=400)
            seen_set: set[str] = set()

            while not self._stop_event.is_set():
                try:
                    if not api_key or not continuation:
                        api_key, continuation = self._fetch_initial_chat_tokens(client)
                        if not api_key or not continuation:
                            self.on_status("YouTube live chat unavailable (audio triggers active)")
                            self._stop_event.wait(15.0)
                            continue
                        self.on_status("Connected to YouTube Live chat")

                    url = f"https://www.youtube.com/youtubei/v1/live_chat/get_live_chat?key={api_key}"
                    payload = {
                        "context": {
                            "client": {
                                "clientName": "WEB",
                                "clientVersion": "2.20250101.00.00",
                            }
                        },
                        "continuation": continuation,
                    }
                    resp = client.post(url, json=payload)
                    if not resp.is_success:
                        continuation = None
                        self._stop_event.wait(4.0)
                        continue

                    data = resp.json()
                    chat_cont = data.get("continuationContents", {}).get("liveChatContinuation", {})
                    actions = chat_cont.get("actions", [])
                    for act in actions:
                        item = act.get("addChatItemAction", {}).get("item", {})
                        # Strictly normal text messages only (skip superchats/memberships/system cards)
                        renderer = item.get("liveChatTextMessageRenderer")
                        if not renderer:
                            continue
                        msg_id = str(renderer.get("id") or "")
                        if msg_id and msg_id in seen_set:
                            continue
                        if msg_id:
                            if len(seen_ids) == seen_ids.maxlen:
                                old = seen_ids.popleft()
                                seen_set.discard(old)
                            seen_ids.append(msg_id)
                            seen_set.add(msg_id)

                        author_id = str(
                            renderer.get("authorExternalChannelId")
                            or renderer.get("authorName", {}).get("simpleText")
                            or "anon"
                        )
                        runs = renderer.get("message", {}).get("runs", [])
                        text_parts: List[str] = []
                        emote_count = 0
                        for run in runs:
                            if "text" in run:
                                text_parts.append(str(run["text"]))
                            elif "emoji" in run:
                                emote_count += 1
                                shortcuts = run["emoji"].get("shortcuts") or []
                                if shortcuts:
                                    text_parts.append(str(shortcuts[0]))
                        self.engine.add_chat_message(
                            user_id=author_id,
                            text=" ".join(text_parts),
                            emote_count=emote_count,
                        )

                    # Extract next continuation + polling interval
                    next_cont = None
                    timeout_ms = 2000
                    for c in chat_cont.get("continuations", []):
                        for key in ("invalidationContinuationData", "timedContinuationData", "reloadContinuationData"):
                            if key in c and c[key].get("continuation"):
                                next_cont = c[key]["continuation"]
                                timeout_ms = int(c[key].get("timeoutMs", 2000))
                                break
                        if next_cont:
                            break
                    continuation = next_cont
                    sleep_s = max(1.0, min(5.0, timeout_ms / 1000.0))
                    self._stop_event.wait(sleep_s)
                except Exception as exc:
                    if self._stop_event.is_set():
                        break
                    logger.warning("[YouTubeChat] Poll error: %s", exc)
                    continuation = None
                    self._stop_event.wait(4.0)


# ---------------------------------------------------------------------------
# Rolling HLS Ring Buffer + Chunk Audio/Motion Analyzer
# ---------------------------------------------------------------------------

def analyze_chunk_audio_and_motion(
    chunk_path: Path,
    prev_thumb: Optional[np.ndarray],
) -> Tuple[float, float, float, Optional[float], Optional[np.ndarray]]:
    """
    Measures RMS dB, peak dB, ZCR human-voice ratio, and 1-frame motion diff
    on a completed 6-second `.ts` chunk (~60ms total on M4).
    """
    rms_db, peak_db, voiced_ratio = -60.0, -60.0, 0.0
    try:
        raw_pcm = subprocess.check_output(
            [
                "ffmpeg", "-v", "error",
                "-i", str(chunk_path),
                "-vn", "-ac", "1", "-ar", "16000",
                "-f", "s16le", "pipe:1",
            ],
            timeout=10,
        )
        samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size >= 400:
            rms = float(np.sqrt(np.mean(samples ** 2))) + 1e-7
            rms_db = float(20.0 * np.log10(rms))

            # 25ms frames (400 samples @ 16kHz) for peak dB + ZCR voice activity
            n_frames = samples.size // 400
            frames = samples[: n_frames * 400].reshape(n_frames, 400)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-7
            peak_db = float(20.0 * np.log10(float(np.percentile(frame_rms, 95))))

            floor = max(0.005, float(np.percentile(frame_rms, 20)) * 2.5)
            zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
            voiced_mask = (frame_rms > floor) & (zcr > 0.02) & (zcr < 0.35)
            voiced_ratio = float(np.mean(voiced_mask))
    except Exception:
        pass

    motion_score: Optional[float] = None
    next_thumb = prev_thumb
    try:
        cap = cv2.VideoCapture(str(chunk_path))
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            thumb = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev_thumb is not None:
                motion_score = float(np.mean(np.abs(thumb - prev_thumb)))
            next_thumb = thumb
    except Exception:
        pass

    return rms_db, peak_db, voiced_ratio, motion_score, next_thumb


class RollingStreamRecorder:
    """
    Captures a live HLS stream into rolling 6-second `.ts` chunks using FFmpeg `-c copy`
    (keeping the last ~3 minutes on disk, zero CPU video re-encode) and feeds audio/motion
    metrics from every completed chunk into the HypeTriggerEngine.
    """

    def __init__(
        self,
        session_dir: Path,
        raw_url: str,
        stream_url: str,
        http_headers: Dict[str, str],
        engine: HypeTriggerEngine,
        on_log: Callable[[str], None],
        audio_url: Optional[str] = None,
        on_url_refreshed: Optional[Callable[[str, Dict[str, str]], None]] = None,
    ):
        self.session_dir = session_dir
        self.chunks_dir = session_dir / "chunks"
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.raw_url = raw_url
        self.stream_url = stream_url
        self.audio_url = audio_url
        self.http_headers = http_headers
        self.engine = engine
        self.on_log = on_log
        self.on_url_refreshed = on_url_refreshed

        self._stop_event = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._proc_lock = threading.Lock()
        self._proc_started_at: float = time.time()
        self._rec_thread: Optional[threading.Thread] = None
        self._watch_thread: Optional[threading.Thread] = None

        # Ordered list of completed chunks: (mtime, path)
        self._completed_chunks: Deque[Tuple[float, Path]] = deque(maxlen=30)
        self._chunks_lock = threading.Lock()
        self.buffer_seconds = 0.0

    def is_buffer_fresh(self, max_age_s: float = 35.0) -> bool:
        """Returns True only if completed video chunks are actively updating (not frozen/stalled)."""
        with self._chunks_lock:
            if not self._completed_chunks:
                return False
            newest_mtime = self._completed_chunks[-1][0]
        return (time.time() - newest_mtime) <= max_age_s

    def start(self) -> None:
        self._rec_thread = threading.Thread(target=self._record_loop, daemon=True, name="live-recorder")
        self._watch_thread = threading.Thread(target=self._watch_chunks_loop, daemon=True, name="live-chunk-watcher")
        self._rec_thread.start()
        self._watch_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._proc_lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=3)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass

    @staticmethod
    def _parse_hls_playlist(text: str, base_url: str) -> Tuple[Optional[str], List[Tuple[int, str]]]:
        from urllib.parse import urljoin

        init_uri: Optional[str] = None
        media_seq = 0
        segs: List[Tuple[int, str]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
                try:
                    media_seq = int(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif line.startswith("#EXT-X-MAP:"):
                m = re.search(r'URI="([^"]+)"', line)
                if m:
                    init_uri = urljoin(base_url, m.group(1))
            elif not line.startswith("#"):
                segs.append((media_seq + len(segs), urljoin(base_url, line)))
        return init_uri, segs

    def _record_parallel_hls(self, m3u8_url: str, seg_pattern: str) -> None:
        """
        4-worker parallel HLS segment fetcher piped cleanly into FFmpeg segment muxer.
        Solves Twitch CloudFront single-connection HTTP throttling (which drops 2-6s between
        segments on 8 Mbps 1080p60 fMP4 streams) and keeps 100% continuous 60.0 fps chunks.
        """
        from concurrent.futures import ThreadPoolExecutor

        hdrs = dict(self.http_headers or {})
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", "pipe:0",
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-c", "copy",
            "-muxdelay", "0",
            "-muxpreload", "0",
            "-f", "segment",
            "-segment_time", "6",
            "-segment_wrap", "30",
            seg_pattern,
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self._proc_lock:
            self._proc = proc
            self._proc_started_at = time.time()

        pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hls-seg")
        client = httpx.Client(
            timeout=12.0,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
        )

        def _fetch_bytes(url: str) -> bytes:
            resp = client.get(url, headers=hdrs)
            resp.raise_for_status()
            return resp.content

        sent_init: Optional[str] = None
        in_flight: Dict[int, Any] = {}
        next_seq: Optional[int] = None
        last_write_ts = time.time()
        consecutive_errors = 0

        try:
            while not self._stop_event.is_set() and proc.poll() is None:
                try:
                    pl_resp = client.get(m3u8_url, headers=hdrs)
                    if pl_resp.status_code in (401, 403, 404, 410):
                        # Playlist token expired -> exit cleanly so _record_loop re-resolves URL
                        break
                    pl_resp.raise_for_status()
                    init_uri, segs = self._parse_hls_playlist(pl_resp.text, m3u8_url)
                    consecutive_errors = 0
                except Exception as exc:
                    consecutive_errors += 1
                    if consecutive_errors >= 5:
                        logger.warning("[LiveRecorder] HLS playlist failed 5x (%s); refreshing URL", exc)
                        break
                    self._stop_event.wait(1.0)
                    continue

                if init_uri and sent_init is not None and init_uri != sent_init:
                    # fMP4 init atom changed (e.g. Twitch ad splice boundary): restart FFmpeg cleanly
                    # so we never feed a mismatched MOOV atom into an open MP4 demuxer.
                    break

                if init_uri and sent_init is None:
                    try:
                        init_bytes = _fetch_bytes(init_uri)
                        assert proc.stdin is not None
                        proc.stdin.write(init_bytes)
                        proc.stdin.flush()
                        sent_init = init_uri
                    except Exception as exc:
                        logger.warning("[LiveRecorder] HLS init fetch failed: %s", exc)
                        break

                if segs:
                    earliest_avail = segs[0][0]
                    latest_avail = segs[-1][0]
                    if next_seq is None:
                        # Start 4 segments behind live edge for immediate parallel fill
                        start_idx = max(0, len(segs) - 5)
                        next_seq = segs[start_idx][0]
                    elif next_seq < earliest_avail - 2:
                        # Fell behind playlist window -> cleanly restart at live edge
                        break

                    for s_id, s_url in segs:
                        if s_id >= next_seq and s_id not in in_flight and len(in_flight) < 8:
                            in_flight[s_id] = pool.submit(_fetch_bytes, s_url)

                    # Drain completed segments in strict sequence order
                    while next_seq in in_flight and in_flight[next_seq].done():
                        fut = in_flight.pop(next_seq)
                        try:
                            data = fut.result()
                            if data and proc.stdin is not None:
                                proc.stdin.write(data)
                                proc.stdin.flush()
                                last_write_ts = time.time()
                        except BrokenPipeError:
                            return
                        except Exception as exc:
                            logger.warning("[LiveRecorder] Segment %d fetch failed: %s", next_seq, exc)
                            # If a segment failed and fell out of window, restart cleanly instead of leaving a hole
                            if next_seq < latest_avail - 4:
                                return
                        next_seq += 1

                if (time.time() - last_write_ts) > 25.0:
                    logger.warning("[LiveRecorder] Parallel HLS stalled >25s; re-resolving URL")
                    break

                self._stop_event.wait(0.4)
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            pool.shutdown(wait=False, cancel_futures=True)
            client.close()

    def _record_loop(self) -> None:
        seg_pattern = str(self.chunks_dir / "seg_%03d.ts")
        current_url = self.stream_url
        current_audio_url = self.audio_url
        while not self._stop_event.is_set():
            # For single-URL HLS streams (Twitch fMP4/CMAF), use the 4-worker parallel fetcher
            # so CloudFront per-connection throttling never drops segments or creates 2s freezes.
            if not current_audio_url and ".m3u8" in (current_url or ""):
                try:
                    self._record_parallel_hls(current_url, seg_pattern)
                except Exception as exc:
                    logger.warning("[LiveRecorder] Parallel HLS error: %s", exc)
            else:
                hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in (self.http_headers or {}).items())
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-copyts",
                    "-rw_timeout", "15000000",
                    "-reconnect", "1",
                    "-reconnect_streamed", "1",
                    "-reconnect_delay_max", "5",
                ]
                if current_audio_url:
                    cmd.extend(["-live_start_index", "-3"])
                if hdr_lines:
                    cmd.extend(["-headers", hdr_lines])
                cmd.extend(["-i", current_url])
                if current_audio_url:
                    cmd.extend([
                        "-rw_timeout", "15000000",
                        "-reconnect", "1",
                        "-reconnect_streamed", "1",
                        "-reconnect_delay_max", "5",
                        "-live_start_index", "-3",
                    ])
                    if hdr_lines:
                        cmd.extend(["-headers", hdr_lines])
                    cmd.extend(["-i", current_audio_url, "-map", "0:v:0", "-map", "1:a:0"])
                else:
                    cmd.extend(["-map", "0:v:0", "-map", "0:a:0?"])
                cmd.extend([
                    "-c", "copy",
                    "-muxdelay", "0",
                    "-muxpreload", "0",
                    "-f", "segment",
                    "-segment_time", "6",
                    "-segment_wrap", "30",
                    seg_pattern,
                ])

                try:
                    # IMPORTANT: Never use stderr=subprocess.PIPE without reading it (64KB pipe deadlock!)
                    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    with self._proc_lock:
                        self._proc = proc
                        self._proc_started_at = time.time()
                    proc.wait()
                except Exception as exc:
                    logger.warning("[LiveRecorder] FFmpeg spawn error: %s", exc)

            if self._stop_event.is_set():
                break

            self.on_log("Live stream buffer reconnecting...")
            self._stop_event.wait(2.0)
            if self._stop_event.is_set():
                break
            try:
                refreshed = resolve_live_stream(self.raw_url)
                current_url = refreshed["stream_url"]
                current_audio_url = refreshed.get("audio_url")
                self.http_headers = refreshed.get("http_headers") or {}
                if self.on_url_refreshed:
                    try:
                        self.on_url_refreshed(
                            refreshed.get("stt_audio_url") or current_audio_url or current_url,
                            self.http_headers,
                        )
                    except Exception:
                        pass
            except Exception as exc:
                self.on_log(f"Stream reconnect retry failed: {exc}")
                self._stop_event.wait(5.0)

    def _watch_chunks_loop(self) -> None:
        seen_mtimes: Dict[str, float] = {}
        prev_thumb: Optional[np.ndarray] = None
        last_activity_ts = time.time()

        while not self._stop_event.is_set():
            try:
                files = sorted(
                    self.chunks_dir.glob("seg_*.ts"),
                    key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
                )
                now = time.time()
                if files:
                    try:
                        newest_disk_mtime = files[-1].stat().st_mtime
                        if newest_disk_mtime > last_activity_ts:
                            last_activity_ts = newest_disk_mtime
                    except FileNotFoundError:
                        pass

                # Stale-buffer watchdog: Twitch/YouTube HLS tokens can silently freeze FFmpeg
                # at 0% CPU (or hang during ad splices). Force a clean reconnect after 35s stalled.
                with self._proc_lock:
                    active_proc = self._proc
                    proc_age = now - self._proc_started_at
                if (
                    active_proc is not None
                    and active_proc.poll() is None
                    and proc_age >= 35.0
                    and (now - last_activity_ts) >= 35.0
                ):
                    self.on_log("Stream buffer stalled (no new video for 35s) - refreshing HLS URL...")
                    try:
                        active_proc.terminate()
                        active_proc.wait(timeout=2)
                    except Exception:
                        try:
                            active_proc.kill()
                        except Exception:
                            pass
                    last_activity_ts = now
                    with self._proc_lock:
                        self._proc_started_at = now
                    self._stop_event.wait(2.0)
                    continue

                # The newest file may still be open/writing; analyze all files older than newest
                ready = files[:-1] if len(files) >= 2 else []
                for p in ready:
                    try:
                        st = p.stat()
                    except FileNotFoundError:
                        continue
                    if st.st_size < 4096:
                        continue
                    prev_m = seen_mtimes.get(p.name, 0.0)
                    if abs(st.st_mtime - prev_m) < 0.5:
                        continue
                    # Ensure file stopped growing (mtime >= 0.6s ago)
                    if now - st.st_mtime < 0.6:
                        continue
                    seen_mtimes[p.name] = st.st_mtime
                    rms_db, peak_db, voiced_ratio, motion_score, prev_thumb = analyze_chunk_audio_and_motion(
                        p, prev_thumb
                    )
                    self.engine.add_audio_metrics(
                        rms_db=rms_db,
                        peak_db=peak_db,
                        voiced_ratio=voiced_ratio,
                        motion_score=motion_score,
                        ts=st.st_mtime,
                    )
                    with self._chunks_lock:
                        # Remove older entry for wrapped filename if present
                        self._completed_chunks = deque(
                            [(m, cp) for (m, cp) in self._completed_chunks if cp != p],
                            maxlen=30,
                        )
                        self._completed_chunks.append((st.st_mtime, p))
                        self.buffer_seconds = min(180.0, len(self._completed_chunks) * 6.0)
            except Exception as exc:
                logger.warning("[LiveChunkWatcher] Error: %s", exc)
            self._stop_event.wait(1.5)

    def stitch_recent_window(self, out_mp4: Path, seconds: float = 54.0) -> Tuple[Path, float]:
        """
        Stitches the last `seconds` of completed `.ts` chunks into a single MP4
        via instant stream-copy (`-c copy`, ~0.1s).
        """
        num_chunks = max(2, min(20, int(math.ceil(seconds / 6.0))))
        with self._chunks_lock:
            selected = list(self._completed_chunks)[-num_chunks:]

        if len(selected) < 2:
            raise RuntimeError("Live buffer is still filling (need at least 12s of stream footage).")

        # Copy snapshots of selected chunks so ring wrap never overwrites them mid-stitch
        snap_dir = out_mp4.parent / f"snap_{uuid.uuid4().hex[:6]}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_files: List[Path] = []
        try:
            for idx, (_, src_p) in enumerate(selected):
                if not src_p.exists():
                    continue
                dst_p = snap_dir / f"c_{idx:02d}.ts"
                shutil.copy2(src_p, dst_p)
                snap_files.append(dst_p)

            if len(snap_files) < 2:
                raise RuntimeError("Not enough buffered chunks available to stitch clip.")

            # Continuity guard: if a stream reconnect happened mid-buffer, only stitch the
            # latest continuous PTS run (no >1.5s gap or backwards PTS jump -> zero freezes!).
            def _probe_chunk_bounds(chunk_p: Path) -> Optional[Tuple[float, float]]:
                try:
                    raw = subprocess.check_output(
                        [
                            "ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=start_time,duration",
                            "-of", "default=noprint_wrappers=1", str(chunk_p),
                        ],
                        text=True,
                        timeout=4,
                    )
                    kv = dict(line.split("=", 1) for line in raw.strip().splitlines() if "=" in line)
                    st = float(kv.get("start_time", "nan"))
                    du = float(kv.get("duration", "nan"))
                    if math.isfinite(st) and math.isfinite(du) and du > 0.2:
                        return st, du
                except Exception:
                    pass
                return None

            bounds = [_probe_chunk_bounds(p) for p in snap_files]
            # Walk backward from the newest chunk to find the longest continuous tail
            cut_idx = 0
            for idx_b in range(len(snap_files) - 1, 0, -1):
                cur_b = bounds[idx_b]
                prev_b = bounds[idx_b - 1]
                if cur_b is not None and prev_b is not None:
                    expected_next = prev_b[0] + prev_b[1]
                    gap = cur_b[0] - expected_next
                    if gap < -1.0 or gap > 1.5:
                        cut_idx = idx_b
                        break
            if cut_idx > 0 and (len(snap_files) - cut_idx) >= 2:
                logger.info(
                    "[LiveRecorder] Trimmed %d pre-reconnect chunk(s) to preserve 100%% smooth PTS continuity.",
                    cut_idx,
                )
                snap_files = snap_files[cut_idx:]

            # Use native MPEG-TS concat protocol + aresample=async=1 so continuous video/audio
            # PTS stay 100% locked across chunk boundaries (zero cumulative A/V drift).
            concat_spec = "concat:" + "|".join(str(p) for p in snap_files)
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-fflags", "+genpts+discardcorrupt",
                "-i", concat_spec,
                "-map", "0:v:0",
                "-map", "0:a:0?",
                "-c:v", "copy",
                "-af", "aresample=async=1:first_pts=0",
                "-c:a", "aac", "-b:a", "192k",
                "-avoid_negative_ts", "make_zero",
                "-movflags", "+faststart",
                str(out_mp4),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        finally:
            shutil.rmtree(snap_dir, ignore_errors=True)

        # Probe stitched duration
        dur_out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(out_mp4),
            ],
            text=True,
        ).strip()
        duration_s = float(dur_out) if dur_out else float(len(lines) * 6.0)
        return out_mp4, duration_s


# ---------------------------------------------------------------------------
# Fast Live Transcription (~1.5s via Groq Whisper) + AI Gate (~2s)
# ---------------------------------------------------------------------------

def transcribe_short_clip_fast(mp4_path: Path) -> List[Dict[str, Any]]:
    """
    Transcribes a short 45-60s live clip with word-level timestamps in ~1.5s
    using Groq Whisper (`whisper-large-v3-turbo`), falling back to AssemblyAI.
    Returns words in ClippedAI's standard format: `[{text, start (ms), end (ms), speaker}]`.
    """
    groq_key = get_groq_key()
    if groq_key:
        audio_mp3 = mp4_path.with_suffix(".mp3")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(mp4_path),
                    "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "libmp3lame", "-b:a", "48k",
                    str(audio_mp3),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=15,
            )
            with open(audio_mp3, "rb") as f:
                files = {"file": (audio_mp3.name, f, "audio/mpeg")}
                data = {
                    "model": "whisper-large-v3-turbo",
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": "word",
                }
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {groq_key}"},
                        data=data,
                        files=files,
                    )
            if resp.is_success:
                payload = resp.json()
                raw_words = payload.get("words") or []
                words: List[Dict[str, Any]] = []
                for w in raw_words:
                    txt = str(w.get("word") or w.get("text") or "").strip()
                    if not txt:
                        continue
                    st_ms = max(0, int(round(float(w.get("start", 0.0)) * 1000.0)))
                    en_ms = max(st_ms + 40, int(round(float(w.get("end", 0.0)) * 1000.0)))
                    if words:
                        # Enforce monotonic non-overlapping timestamps so ASS never stacks two lines
                        if st_ms < words[-1]["start"]:
                            st_ms = words[-1]["end"]
                            en_ms = max(st_ms + 40, en_ms)
                        elif words[-1]["end"] > st_ms:
                            words[-1]["end"] = max(words[-1]["start"] + 40, st_ms)
                    words.append({
                        "text": txt,
                        "start": st_ms,
                        "end": en_ms,
                        "speaker": "A",
                    })
                if words:
                    return words
            else:
                logger.warning("[LiveTranscribe] Groq Whisper returned %s: %s", resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.warning("[LiveTranscribe] Groq Whisper failed (%s); falling back to AssemblyAI", exc)
        finally:
            if audio_mp3.exists():
                try:
                    audio_mp3.unlink()
                except OSError:
                    pass

    # Fallback to AssemblyAI
    tr = transcribe_video(str(mp4_path), use_cache=False)
    return tr.get("words") or []


def evaluate_live_candidate(
    words: List[Dict[str, Any]],
    duration_s: float,
    trigger_event: Dict[str, Any],
    stream_title: str,
    user_focus: Optional[str] = None,
    video_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fast Layer-3 AI Gate: inspects sentence-segmented transcript + telemetry peak
    and decides (1) if it's a real viral moment (`keep`, `score 0..100`), (2) clean
    natural sentence/action `[start_time, end_time]` boundaries (15-50s), and (3) a
    punchy title + hook metadata.
    """
    sentences = _group_into_sentences(words)
    if sentences:
        from src.virality import _compute_sentence_audio_tags, _build_slice_contact_sheet
        audio_tags = _compute_sentence_audio_tags(video_path or "", sentences)
        transcript_block = "\n".join(
            f"[{s['start']:.2f}s - {s['end']:.2f}s{tag}] {s['text']}"
            for s, tag in zip(sentences, audio_tags)
        )
    else:
        from src.virality import _build_slice_contact_sheet
        transcript_block = "(mostly screaming/laughter or minimal speech)"

    contact_sheet = _build_slice_contact_sheet(video_path, duration_s) if video_path else None
    focus_line = f"Creator topic focus: {user_focus}\n" if user_focus else ""
    post_proc_note = (
        "POST-PROCESSING NOTE: ClippedAI automatically overlays any configured campaign watermark/logo "
        "and appends required hashtags during final rendering. NEVER reject or lower the score of raw "
        "stream footage for missing a watermark, logo, or hashtag!\n"
        if user_focus
        else ""
    )
    prompt = (
        f"You are a ruthless viral short-form editor judging a live gaming stream highlight for TikTok/Shorts/Reels.\n"
        f"Stream: {stream_title}\n"
        f"{focus_line}"
        f"{post_proc_note}"
        f"Trigger reason: {trigger_event.get('reason', 'Hype spike')} "
        f"(chat_score={trigger_event.get('chat_score', 0)}/100, "
        f"audio_score={trigger_event.get('audio_score', 0)}/100, "
        f"window_duration={duration_s:.1f}s)\n\n"
        f"TRANSCRIPT WITH EXACT SENTENCE TIMESTAMPS & AUDIO ENERGY:\n{transcript_block}\n\n"
        f"CALIBRATED SCORE ANCHORS:\n"
        f"- 0-49: routine driving/gameplay muttering, pause/map/loading/menu screen, ad break, or dead silence.\n"
        f"- 50-69: sub/donation/TTS readout, copyrighted car-radio singalong, or confusing mid-conversation chatter.\n"
        f"- 70-74: borderline moment with weak setup or flat payoff.\n"
        f"- 75-100: strong standalone highlight/viral clip worth keeping (absurd NPC AI, jump scare, physics fail, funny reaction, cool stunt, or hilarious twist).\n"
        f"VISUAL CHECK (inspect the attached 4-frame contact sheet): reject pause/menu/loading/BRB screens, nudity/strip-club scenes, or static gameplay with no action/reaction. Avoid opening the first 7s on graphic unfunny gunfights.\n"
        f"STRICT CONTEXT & RETENTION RULES:\n"
        f"1) FULL CONTEXT FIRST: NEVER cut straight to a scream or peak reaction without the setup that explains why it's funny or shocking! Include the full premise (plan, bet, dialogue, or action leading into the climax).\n"
        f"2) NO MEANINGLESS FRAGMENTS: If the selected segment has barely any speech (< 12 words), cuts off mid-sentence, or is just routine driving/walking while chat reacts to something earlier/outside the window, set keep=false and score <= 45!\n"
        f"3) FLEXIBLE RETENTION LENGTH: Target 18-36s (NEVER shorter than 15s!), and freely extend up to 48s within 0.0 to {duration_s:.1f}s whenever extra seconds are needed to preserve the complete setup and payoff.\n"
        f"4) TEMPORAL LAG: Chat spikes arrive 5-20s AFTER the event - pull start_time back to the setup before the spike, and end cleanly 1-2s after the payoff resolves.\n"
        f"Return ONLY valid JSON (ground moment_type, visual_check, opening_hook, and payoff_beat BEFORE keep/score/timestamps):\n"
        f'{{"moment_type": "quick_fail", "visual_check": "Active crash + visible facecam reaction", '
        f'"opening_hook": "Wait watch this jump", "payoff_beat": "Car flips and streamer screams", '
        f'"hook_rationale": "One short sentence explaining why to keep or reject this moment.", '
        f'"keep": true, "score": 86, "start_time": 12.0, "end_time": 30.0, '
        f'"title": "Short Punchy Title", "hook_type": "live_reaction"}}'
    )

    parsed: Optional[Dict[str, Any]] = None
    gate_provider = "heuristic"
    used_vision = False

    # 1. Primary: Vertex AI (Gemini 3.8 Flash, multimodal with 4-frame contact sheet)
    try:
        from src.vertex_llm import generate_vertex_json

        live_gate_model = "gemini-3.8-flash"
        parsed = generate_vertex_json(
            prompt,
            model=live_gate_model,
            temperature=0.2,
            thinking_level="MEDIUM",
            image_bytes=contact_sheet,
            tag="LiveGate",
        )
        if parsed is not None:
            gate_provider = f"Vertex {live_gate_model}"
            used_vision = bool(contact_sheet)
    except Exception as exc:
        logger.warning("[LiveGate] Vertex AI gate failed: %s", exc)

    # 2. Secondary (MULTIMODAL): Gemini AI Studio (gemini-2.5-flash WITH 4-frame contact sheet!)
    #    MUST run before blind text-only Groq so the gate actually SEES the gameplay frames
    #    and never hallucinates fake visual stunts on silent driving segments.
    if parsed is None:
        gemini_key = get_gemini_key()
        if gemini_key:
            try:
                import base64

                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.5-flash:generateContent?key={gemini_key}"
                )
                parts: List[Dict[str, Any]] = [{"text": prompt}]
                if contact_sheet:
                    parts.append({
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64.b64encode(contact_sheet).decode("ascii"),
                        }
                    })
                payload = {
                    "contents": [{"parts": parts}],
                    "generationConfig": {
                        "temperature": 0.2,
                        "responseMimeType": "application/json",
                        "thinkingConfig": {"thinkingBudget": 512},
                    },
                }
                with httpx.Client(timeout=25.0) as client:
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
                            gate_provider = "Gemini 2.5 Flash"
                            used_vision = bool(contact_sheet)
                    else:
                        logger.warning("[LiveGate] Gemini AI Studio returned %s: %s", resp.status_code, resp.text[:160])
            except Exception as exc:
                logger.warning("[LiveGate] Gemini AI Studio gate failed: %s", exc)

    # 3. Last-resort text-only fallback: Groq (explicitly told it has NO video frames!)
    if parsed is None:
        groq_key = get_groq_key()
        if groq_key:
            text_only_prompt = (
                prompt
                + "\n\nCRITICAL TEXT-ONLY CONSTRAINT: You do NOT have video frames attached. "
                "NEVER invent or guess visual stunts/NPC actions that are not explicitly spoken in the transcript! "
                "If the transcript does not clearly tell a complete funny/exciting self-contained story on its own, "
                "you MUST set keep=false and score <= 50."
            )
            for groq_model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"):
                try:
                    with httpx.Client(timeout=20.0) as client:
                        resp = client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {groq_key}"},
                            json={
                                "model": groq_model,
                                "messages": [{"role": "user", "content": text_only_prompt}],
                                "temperature": 0.2,
                                "response_format": {"type": "json_object"},
                            },
                        )
                        if resp.is_success:
                            txt = resp.json()["choices"][0]["message"]["content"]
                            m = re.search(r"\{.*\}", txt, re.S)
                            if m:
                                parsed = json.loads(m.group(0))
                                gate_provider = f"Groq {groq_model}"
                                break
                except Exception as exc:
                    logger.warning("[LiveGate] Groq %s failed: %s", groq_model, exc)

    if parsed is None:
        # Offline fallback: trust strong telemetry spike and snap cleanly to sentence/action boundaries
        peak = float(trigger_event.get("peak_score", 70.0))
        snapped = snap_to_natural_boundaries(
            max(0.0, duration_s - 28.0),
            duration_s,
            words,
            total_duration=duration_s,
            video_path=video_path,
            min_dur=min(15.0, duration_s),
            max_dur=min(48.0, duration_s),
        )
        return {
            "keep": peak >= 60.0,
            "score": int(min(95, max(50, round(peak)))),
            "start_time": snapped["start"],
            "end_time": snapped["end"],
            "title": f"{stream_title[:36]} Live Highlight",
            "hook_type": "live_reaction",
            "hook_rationale": f"Triggered by {trigger_event.get('reason', 'live hype spike')}.",
            "provider": gate_provider,
        }

    min_live_dur = min(15.0, duration_s)
    raw_end = max(min_live_dur, min(duration_s, float(parsed.get("end_time", duration_s))))
    raw_start = max(0.0, min(raw_end - min_live_dur, float(parsed.get("start_time", max(0.0, raw_end - 26.0)))))
    snapped = snap_to_natural_boundaries(
        raw_start,
        raw_end,
        words,
        total_duration=duration_s,
        video_path=video_path,
        min_dur=min_live_dur,
        max_dur=min(48.0, duration_s),
    )

    score = int(max(0, min(100, round(float(parsed.get("score", 75))))))
    keep = bool(parsed.get("keep", score >= 70))
    rationale = str(
        parsed.get("hook_rationale")
        or parsed.get("reason")
        or ("Low engagement or not a standalone moment." if not keep else "Live viral hype moment.")
    )

    # Anti-stub / anti-hallucination substance guard: never pass an almost-silent driving clip
    # (e.g. 6 words in 12s) unless a multimodal vision model confirmed an extreme visual climax.
    sel_start_ms = snapped["start"] * 1000.0
    sel_end_ms = snapped["end"] * 1000.0
    sel_dur = max(1.0, snapped["end"] - snapped["start"])
    sel_words = [
        w for w in words
        if float(w.get("end", 0)) >= sel_start_ms and float(w.get("start", 0)) <= sel_end_ms
    ]
    n_sel_words = len(sel_words)
    if keep:
        if (not used_vision and n_sel_words < 14) or (n_sel_words < 8 and (not used_vision or score < 90)):
            keep = False
            score = min(score, 48)
            rationale = f"Rejected sparse/no-context segment ({n_sel_words} words in {sel_dur:.1f}s)."
        elif sel_dur <= 14.0 and n_sel_words < 12:
            keep = False
            score = min(score, 52)
            rationale = f"Rejected short low-context fragment ({n_sel_words} words in {sel_dur:.1f}s)."

    return {
        "keep": keep,
        "score": score,
        "start_time": snapped["start"],
        "end_time": snapped["end"],
        "title": str(parsed.get("title") or "Live Stream Highlight")[:80],
        "hook_type": str(parsed.get("hook_type") or "live_reaction"),
        "hook_rationale": rationale,
        "provider": gate_provider,
    }


# ---------------------------------------------------------------------------
# Live Watch Session & Multi-Stream Manager
# ---------------------------------------------------------------------------

class LiveWatchSession:
    """Manages one active Twitch or YouTube Live monitoring + auto-clipping session."""

    def __init__(
        self,
        session_id: str,
        resolved: Dict[str, Any],
        clips_root: Path,
        aspect_ratio: str = "gaming_split",
        sensitivity: str = "high",
        burn_subtitles: bool = True,
        cooldown_seconds: int = 75,
        min_ai_score: int = 72,
        user_focus: Optional[str] = None,
        auto_publish: bool = False,
        auto_publish_platforms: Optional[List[str]] = None,
        auto_publish_min_score: int = 85,
        auto_publish_privacy: str = "public",
        auto_publish_max_per_hour: int = 4,
        campaign: Optional[Dict[str, Any]] = None,
        visual_rule_check: bool = True,
        on_clip_created: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ):
        self.session_id = session_id
        self.platform = resolved["platform"]
        self.url = resolved["url"]
        self.channel = resolved["channel"]
        self.title = resolved["title"]
        self.video_id = resolved["video_id"]
        self.width = resolved["width"]
        self.height = resolved["height"]
        self.clips_root = clips_root
        self.aspect_ratio = aspect_ratio
        self.sensitivity = sensitivity
        self.burn_subtitles = burn_subtitles
        self.cooldown_seconds = int(cooldown_seconds)
        self.min_ai_score = int(min_ai_score)
        self.campaign = dict(campaign) if campaign else None
        self.visual_rule_check = bool(visual_rule_check and self.campaign is not None)
        self.raw_user_focus = (user_focus or "").strip() or None
        focus_parts = [p.strip() for p in (user_focus or "", (self.campaign or {}).get("focus_prompt") or "") if p and p.strip()]
        self.user_focus = " | ".join(dict.fromkeys(focus_parts)) or None
        self.on_clip_created = on_clip_created

        # Saved launch config so Live Watch sessions auto-resume cleanly after an engine restart
        self.launch_config: Dict[str, Any] = {
            "url": self.url,
            "aspect_ratio": aspect_ratio,
            "sensitivity": sensitivity,
            "burn_subtitles": bool(burn_subtitles),
            "cooldown_seconds": int(cooldown_seconds),
            "min_ai_score": int(min_ai_score),
            "user_focus": self.raw_user_focus,
            "auto_publish": bool(auto_publish),
            "auto_publish_platforms": list(dict.fromkeys(p for p in (auto_publish_platforms or []) if p in SUPPORTED_PLATFORMS)),
            "auto_publish_min_score": max(60, min(100, int(auto_publish_min_score or 85))),
            "auto_publish_privacy": (
                auto_publish_privacy
                if auto_publish_privacy in ("public", "unlisted", "private")
                else "public"
            ),
            "auto_publish_max_per_hour": max(1, min(20, int(auto_publish_max_per_hour or 4))),
            "campaign_id": (self.campaign or {}).get("id"),
            "visual_rule_check": bool(self.visual_rule_check),
        }

        # Opt-in Auto-Publish settings + hourly rate-limit guardrails
        clean_plats = [
            p for p in (auto_publish_platforms or [])
            if p in SUPPORTED_PLATFORMS
        ]
        # Preserve order without duplicates
        dedup_plats = list(dict.fromkeys(clean_plats))
        self.auto_publish = bool(auto_publish and dedup_plats)
        self.auto_publish_platforms: List[str] = dedup_plats
        self.auto_publish_min_score = max(60, min(100, int(auto_publish_min_score or 85)))
        self.auto_publish_privacy = (
            auto_publish_privacy
            if auto_publish_privacy in ("public", "unlisted", "private")
            else "public"
        )
        self.auto_publish_max_per_hour = max(1, min(20, int(auto_publish_max_per_hour or 4)))
        self._auto_pub_timestamps: Deque[float] = deque()
        self.auto_published_count = 0

        date_tag = datetime.now().strftime("%b_%d")
        self.project_title = f"{self.channel} Live ({date_tag})"
        self.project_slug = sanitize_project_name(self.project_title)

        self.session_dir = LIVE_STORAGE_DIR / session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.status = "watching"  # watching | clipping | stopped | error
        self.chat_status = "Connecting to live chat..."
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.stopped_at: Optional[str] = None
        self.error: Optional[str] = None

        # Stream-locked facecam box (detected once on clip 1, reused for all clips!)
        self.locked_facecam_box: Optional[List[float]] = None

        self.candidates_checked = 0
        self.candidates_rejected = 0
        self.clips_saved: List[Dict[str, Any]] = []
        self.events_log: Deque[Dict[str, Any]] = deque(maxlen=60)
        self._state_lock = threading.Lock()
        self._clip_render_lock = threading.Lock()
        self._stop_event = threading.Event()

        self.engine = HypeTriggerEngine(
            sensitivity=sensitivity,
            cooldown_seconds=float(cooldown_seconds),
            candidate_cooldown_seconds=35.0,
            warmup_seconds=30.0,
        )

        self.recorder = RollingStreamRecorder(
            session_dir=self.session_dir,
            raw_url=self.url,
            stream_url=resolved["stream_url"],
            audio_url=resolved.get("audio_url"),
            http_headers=resolved.get("http_headers") or {},
            engine=self.engine,
            on_log=self._log,
            on_url_refreshed=lambda u, h: self.realtime_stt.update_stream(u, h),
        )

        if self.platform == "twitch":
            self.chat_listener: Any = TwitchChatListener(
                channel=self.channel,
                engine=self.engine,
                on_status=self._set_chat_status,
            )
        else:
            self.chat_listener = YouTubeLiveChatListener(
                watch_url=self.url,
                video_id=self.video_id,
                engine=self.engine,
                on_status=self._set_chat_status,
            )

        self.realtime_stt = AssemblyAIRealtimeTranscriber(
            stream_url=resolved.get("stt_audio_url") or resolved.get("audio_url") or resolved["stream_url"],
            http_headers=resolved.get("http_headers") or {},
            user_focus=self.user_focus,
            on_turn=self.engine.add_speech_signal,
            on_status=lambda msg: self._log(msg, kind="system"),
        )

        self._tick_thread: Optional[threading.Thread] = None

    def _log(self, message: str, kind: str = "info") -> None:
        logger.info("[LiveWatch %s] %s", self.channel, message)
        with self._state_lock:
            self.events_log.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "kind": kind,
                "message": message,
            })

    def _set_chat_status(self, status_text: str) -> None:
        with self._state_lock:
            self.chat_status = status_text
        self._log(status_text, kind="chat")

    def start(self) -> None:
        self._log(f"Started watching {self.platform.title()} stream: {self.title}", kind="system")
        self.recorder.start()
        self.chat_listener.start()
        self.realtime_stt.start()
        self._tick_thread = threading.Thread(target=self._tick_loop, daemon=True, name=f"live-tick-{self.session_id}")
        self._tick_thread.start()

    def stop(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        self.recorder.stop()
        self.chat_listener.stop()
        self.realtime_stt.stop()
        with self._state_lock:
            self.status = "stopped"
            self.stopped_at = datetime.now(timezone.utc).isoformat()
        self._log("Stopped Live Watch session.", kind="system")

    def cleanup_files(self) -> None:
        self.stop()
        shutil.rmtree(self.session_dir, ignore_errors=True)

    def _tick_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                event = self.engine.evaluate_tick()
                if (
                    event is not None
                    and self.recorder.buffer_seconds >= 30.0
                    and self.recorder.is_buffer_fresh(max_age_s=35.0)
                ):
                    self._log(
                        f"Trigger fired: {event['reason']} (hype={event['peak_score']}, "
                        f"chat={event['chat_score']}, audio={event['audio_score']})",
                        kind="trigger",
                    )
                    threading.Thread(
                        target=self._handle_candidate,
                        args=(event, False),
                        daemon=True,
                    ).start()
            except Exception as exc:
                logger.warning("[LiveWatch %s] Tick error: %s", self.channel, exc)
            self._stop_event.wait(2.0)

    def trigger_manual_clip(self) -> None:
        """Immediately slices & renders the last ~50s of buffered footage (bypasses AI rejection)."""
        if self._stop_event.is_set():
            raise RuntimeError("This Live Watch session is stopped.")
        if self.recorder.buffer_seconds < 12.0:
            raise RuntimeError("Live buffer is still filling (wait a few more seconds).")
        event = {
            "triggered_at": time.time(),
            "peak_score": 100.0,
            "chat_score": self.engine.latest_telemetry.get("chat_score", 0.0),
            "audio_score": self.engine.latest_telemetry.get("audio_score", 0.0),
            "reason": "Manual Clip Now",
            "bypass_ai_gate": True,
        }
        self._log("Manual 'Clip now' triggered - slicing last 50s...", kind="trigger")
        threading.Thread(
            target=self._handle_candidate,
            args=(event, True),
            daemon=True,
        ).start()

    def _handle_candidate(self, trigger_event: Dict[str, Any], is_manual: bool) -> None:
        if not self._clip_render_lock.acquire(blocking=False):
            self._log("Skipped overlapping trigger while previous clip is still rendering.", kind="info")
            return

        cand_id = uuid.uuid4().hex[:6]
        work_dir = self.session_dir / f"cand_{cand_id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        try:
            with self._state_lock:
                self.status = "clipping"
                self.candidates_checked += 1

            # 1. Stitch recent rolling chunks (~66s) so full setup context before the spike is always preserved
            raw_mp4 = work_dir / "candidate_raw.mp4"
            _, dur_s = self.recorder.stitch_recent_window(raw_mp4, seconds=66.0)

            # Probe actual frame dims of stitched MP4
            cap = cv2.VideoCapture(str(raw_mp4))
            vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.width or 1920)
            vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.height or 1080)
            cap.release()

            # 2. Frame-accurate word-level transcription (AssemblyAI Universal-2 -> Groq Whisper fallback)
            words = transcribe_slice_assemblyai(
                str(raw_mp4),
                speaker_labels=(self.aspect_ratio == "9:16"),
            )

            # 3. Fast ~2s Layer-3 AI Gate + natural sentence/action boundary trim
            verdict = evaluate_live_candidate(
                words=words,
                duration_s=dur_s,
                trigger_event=trigger_event,
                stream_title=self.title,
                user_focus=self.user_focus,
                video_path=str(raw_mp4),
            )

            gate_label = verdict.get("provider") or "AI"
            bypass = is_manual or bool(trigger_event.get("bypass_ai_gate"))
            if not bypass and (not verdict["keep"] or verdict["score"] < self.min_ai_score):
                with self._state_lock:
                    self.candidates_rejected += 1
                self._log(
                    f"AI Gate [{gate_label}] skipped candidate ({verdict['score']}/100 < {self.min_ai_score}): {verdict['hook_rationale']}",
                    kind="rejected",
                )
                return

            clip_start = verdict["start_time"]
            clip_end = verdict["end_time"]
            clip_dur = round(max(1.0, clip_end - clip_start), 2)
            snippet_words = [
                w["text"] for w in words
                if w.get("start", 0) >= clip_start * 1000 and w.get("end", 0) <= clip_end * 1000
            ]
            transcript_snippet = " ".join(snippet_words[:160])

            # 3b. Multimodal Campaign Brief & Visual Rule Check (3 frames + transcript)
            campaign_check: Optional[Dict[str, Any]] = None
            if self.campaign and self.visual_rule_check:
                campaign_check = check_campaign_compliance(
                    video_path=str(raw_mp4),
                    start_s=clip_start,
                    end_s=clip_end,
                    transcript_text=transcript_snippet,
                    campaign=self.campaign,
                )
                if not is_manual and not campaign_check.get("compliant", True):
                    with self._state_lock:
                        self.candidates_rejected += 1
                    self._log(
                        f"Campaign Check rejected ({self.campaign.get('title', 'Campaign')}): {campaign_check.get('reason')}",
                        kind="rejected",
                    )
                    return

            clip_obj = {
                "title": verdict["title"],
                "start_time": clip_start,
                "end_time": clip_end,
                "duration": clip_dur,
                "virality_score": verdict["score"],
                "hook_type": verdict["hook_type"],
                "hook_rationale": verdict["hook_rationale"],
            }
            self._log(
                f"AI Gate [{gate_label}] passed ({verdict['score']}/100): '{verdict['title']}' [{clip_start:.1f}s-{clip_end:.1f}s]. Rendering...",
                kind="rendering",
            )

            # 4. Build creator SEO pack first so the thumbnail gets its context-rich mobile hook
            camp_ctx = (self.campaign or {}).get("title") or ""
            camp_req_tags = (self.campaign or {}).get("required_hashtags") or []
            camp_wm_path = (self.campaign or {}).get("watermark_path")
            if camp_wm_path and not os.path.isfile(str(camp_wm_path)):
                camp_wm_path = None
            seo_pack = build_creator_seo_pack(
                clip_title=verdict["title"],
                hook_type=verdict["hook_type"],
                virality_score=verdict["score"],
                transcript_snippet=transcript_snippet,
                source_title=self.title,
                channel_name=self.channel,
                hook_rationale=verdict["hook_rationale"],
                aspect_ratio=self.aspect_ratio,
                campaign_context=camp_ctx,
                required_hashtags=camp_req_tags,
            )
            thumb_hook = seo_pack.get("thumbnail_hook") or verdict["title"]

            # 5. Render with single-pass M4 VideoToolbox pipeline (+ stream-locked facecam)
            final_mp4 = work_dir / "clip_1.mp4"
            thumb_jpg = work_dir / "clip_1_thumb.jpg"
            ass_file = work_dir / "clip_1_subtitles.ass"
            srt_file = work_dir / "clip_1_subtitles.srt"
            fonts_dir_str = str(FONTS_DIR) if FONTS_DIR.exists() else ""

            if self.burn_subtitles and clip_dur <= 90.0:
                exact_words = transcribe_exact_clip_audio(str(raw_mp4), clip_start, clip_end)
                if len(exact_words) >= 3:
                    words = exact_words

            generate_srt_subtitles(words, clip_start, clip_end, str(srt_file))

            if self.aspect_ratio == "gaming_split":
                plan = analyze_gaming_split_direct(
                    video_path=str(raw_mp4),
                    start_s=clip_start,
                    end_s=clip_end,
                    frame_w=vid_w,
                    frame_h=vid_h,
                    idx=1,
                    use_gemini_fallback=True,
                    custom_box=self.locked_facecam_box,
                    verify_custom_box=bool(self.locked_facecam_box),
                )
                # Lock only high-confidence edge-snapped webcam boxes (and auto-refresh if
                # a streamer moves their cam or a tighter bleed-trimmed box is discovered).
                fc = plan["facecam"]
                if fc.method in ("temporal_edge_snap", "edge_snap") and fc.confidence >= 0.85:
                    new_norm = fc.to_normalized()
                    if self.locked_facecam_box is None:
                        self.locked_facecam_box = new_norm
                        self._log(
                            f"Locked stream facecam box ({fc.width}x{fc.height}) for instant future clips.",
                            kind="info",
                        )
                    else:
                        self.locked_facecam_box = new_norm
                elif self.locked_facecam_box is not None and fc.method != "custom":
                    # Cached lock failed verification (e.g. cam moved or Clip 1 was on a static menu)
                    self.locked_facecam_box = None

                generated_ass = generate_subtitles(
                    words=words,
                    clip=clip_obj,
                    idx=1,
                    framing_meta=plan["chunk_meta"],
                    aspect_ratio="gaming_split",
                    video_width=vid_w,
                    video_height=vid_h,
                    work_dir=str(work_dir),
                    audio_source_path=str(raw_mp4),
                    hook_title=thumb_hook,
                )
                shutil.copy2(generated_ass, ass_file)
                sub_arg = generated_ass if self.burn_subtitles else None

                preview_frame = plan.pop("preview_frame", None)
                generate_hook_thumbnail(
                    str(raw_mp4),
                    str(thumb_jpg),
                    hook_text=thumb_hook,
                    virality_score=verdict["score"],
                    timestamp_s=min(2.0, clip_dur / 2.0),
                    aspect_ratio="gaming_split",
                    preloaded_frame=preview_frame,
                    seam_y=plan["top_h"],
                )

                render_gaming_split_plan(
                    clip_file=str(raw_mp4),
                    idx=1,
                    plan=plan,
                    out_path=str(final_mp4),
                    sub_file=sub_arg,
                    fonts_dir=fonts_dir_str,
                    include_audio=True,
                    use_gpu=False,
                    start_s=clip_start,
                    end_s=clip_end,
                    watermark_path=camp_wm_path,
                )
            elif self.aspect_ratio == "original":
                chunk_meta = [{"start_ms": 0, "end_ms": clip_dur * 1000.0, "flag": "ORIGINAL"}]
                generated_ass = generate_subtitles(
                    words=words,
                    clip=clip_obj,
                    idx=1,
                    framing_meta=chunk_meta,
                    aspect_ratio="original",
                    video_width=vid_w,
                    video_height=vid_h,
                    work_dir=str(work_dir),
                    audio_source_path=str(raw_mp4),
                    hook_title=thumb_hook,
                )
                shutil.copy2(generated_ass, ass_file)
                sub_arg = generated_ass if self.burn_subtitles else None
                render_original_clip_direct(
                    input_file=str(raw_mp4),
                    start_s=clip_start,
                    end_s=clip_end,
                    out_file=str(final_mp4),
                    idx=1,
                    sub_file=sub_arg,
                    fonts_dir=fonts_dir_str,
                    use_gpu=False,
                    watermark_path=camp_wm_path,
                )
                # Grab thumbnail from clean source video (before burning subtitles) to avoid overlapping captions
                generate_hook_thumbnail(
                    str(raw_mp4),
                    str(thumb_jpg),
                    hook_text=thumb_hook,
                    virality_score=verdict["score"],
                    timestamp_s=clip_start + min(2.0, clip_dur / 2.0),
                    aspect_ratio="original",
                )
            else:
                from fast_asd_local import LocalFastASDTracker
                tracker = LocalFastASDTracker.get_instance()
                ext_vid = extract_segment(str(raw_mp4), clip_obj, 1, work_dir=str(work_dir), use_gpu=False)
                trk_vid, chunk_meta = track_speaker_and_frame(
                    clip_file=ext_vid,
                    idx=1,
                    clip=clip_obj,
                    words=words,
                    work_dir=str(work_dir),
                    tracker=tracker,
                    use_gpu=False,
                )
                generated_ass = generate_subtitles(
                    words=words,
                    clip=clip_obj,
                    idx=1,
                    framing_meta=chunk_meta,
                    aspect_ratio="9:16",
                    video_width=vid_w,
                    video_height=vid_h,
                    work_dir=str(work_dir),
                    audio_source_path=str(raw_mp4),
                    hook_title=thumb_hook,
                )
                shutil.copy2(generated_ass, ass_file)
                sub_arg = generated_ass if self.burn_subtitles else None
                generate_hook_thumbnail(
                    trk_vid,
                    str(thumb_jpg),
                    hook_text=thumb_hook,
                    virality_score=verdict["score"],
                    timestamp_s=min(2.0, clip_dur / 2.0),
                    aspect_ratio="9:16",
                )
                merge_and_cleanup(
                    tracked_vid=trk_vid,
                    extract_vid=ext_vid,
                    sub_file=sub_arg,
                    idx=1,
                    work_dir=str(work_dir),
                    use_gpu=False,
                    fonts_dir=fonts_dir_str,
                    watermark_path=camp_wm_path,
                )

            # 6. Append directly into Library project
            elapsed_s = round(time.time() - t0, 1)

            clip_payload = {
                "title": verdict["title"],
                "start_time": clip_start,
                "end_time": clip_end,
                "duration": clip_dur,
                "virality_score": verdict["score"],
                "hook_type": verdict["hook_type"],
                "hook_rationale": verdict["hook_rationale"],
                "video_path": str(final_mp4),
                "thumbnail_path": str(thumb_jpg),
                "ass_path": str(ass_file),
                "srt_path": str(srt_file),
                "seo_pack": seo_pack,
                "elapsed_seconds": elapsed_s,
                "trigger_reason": trigger_event.get("reason", "Live hype"),
            }

            exported = append_clip_to_library_project(
                source_title=self.project_title,
                clip=clip_payload,
                aspect_ratio=self.aspect_ratio,
                clips_root=self.clips_root,
                slug_override=self.project_slug,
            )

            will_auto_pub = bool(
                self.auto_publish
                and self.auto_publish_platforms
                and int(verdict["score"]) >= self.auto_publish_min_score
            )
            try:
                from src.gdrive_storage import is_gdrive_enabled, sync_project_clips_to_drive
                if is_gdrive_enabled():
                    # Keep local MP4 until auto-publish finishes if this clip qualifies for auto-publish
                    sync_res = sync_project_clips_to_drive(
                        Path(exported["project_dir"]),
                        delete_local=(False if will_auto_pub else None),
                    )
                    for synced in sync_res.get("clips") or []:
                        if synced.get("index") == exported["clip"]["index"]:
                            exported["clip"] = synced
                            break
            except Exception as gdrive_exc:
                logger.warning("[LiveWatch] Google Drive sync skipped: %s", gdrive_exc)

            self.engine.mark_clip_saved(trigger_event.get("peak_score", 70.0))
            saved_entry = {
                "index": exported["clip"]["index"],
                "title": verdict["title"],
                "virality_score": verdict["score"],
                "duration": clip_dur,
                "trigger_reason": trigger_event.get("reason", "Live hype"),
                "project_slug": exported["slug"],
                "thumbnail_url": exported["clip"].get("thumbnail_url"),
                "video_url": exported["clip"].get("video_url"),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "render_seconds": elapsed_s,
                "publications": [],
            }
            with self._state_lock:
                self.clips_saved.insert(0, saved_entry)
            self._log(
                f"Saved clip #{saved_entry['index']} '{verdict['title']}' to Library in {elapsed_s}s!",
                kind="saved",
            )
            if self.auto_publish:
                self._maybe_schedule_auto_publish(
                    project_slug=exported["slug"],
                    clip_index=int(saved_entry["index"]),
                    clip_title=verdict["title"],
                    virality_score=int(verdict["score"]),
                    clip_duration=float(clip_dur),
                    seo_pack=seo_pack,
                    saved_entry=saved_entry,
                )
            if self.on_clip_created:
                try:
                    self.on_clip_created(exported["slug"], saved_entry)
                except Exception:
                    pass
        except Exception as exc:
            logger.exception("[LiveWatch %s] Candidate processing failed", self.channel)
            self._log(f"Clip error: {exc}", kind="error")
        finally:
            with self._state_lock:
                if not self._stop_event.is_set():
                    self.status = "watching"
            shutil.rmtree(work_dir, ignore_errors=True)
            self._clip_render_lock.release()

    def _prune_auto_pub_window_locked(self, now_ts: float) -> None:
        cutoff = now_ts - 3600.0
        while self._auto_pub_timestamps and self._auto_pub_timestamps[0] < cutoff:
            self._auto_pub_timestamps.popleft()

    def _maybe_schedule_auto_publish(
        self,
        *,
        project_slug: str,
        clip_index: int,
        clip_title: str,
        virality_score: int,
        clip_duration: float,
        seo_pack: Dict[str, Any],
        saved_entry: Dict[str, Any],
    ) -> None:
        if not self.auto_publish or not self.auto_publish_platforms:
            return
        if virality_score < self.auto_publish_min_score:
            self._log(
                f"Auto-publish skipped for clip #{clip_index}: score {virality_score} < min {self.auto_publish_min_score}.",
                kind="info",
            )
            return

        now_ts = time.time()
        cap_reached = False
        with self._state_lock:
            self._prune_auto_pub_window_locked(now_ts)
            if len(self._auto_pub_timestamps) >= self.auto_publish_max_per_hour:
                cap_reached = True
            else:
                self._auto_pub_timestamps.append(now_ts)

        if cap_reached:
            self._log(
                f"Auto-publish skipped for clip #{clip_index}: hourly cap reached ({self.auto_publish_max_per_hour}/hr).",
                kind="info",
            )
            return

        threading.Thread(
            target=self._run_auto_publish,
            kwargs={
                "project_slug": project_slug,
                "clip_index": clip_index,
                "clip_title": clip_title,
                "clip_duration": clip_duration,
                "seo_pack": seo_pack,
                "saved_entry": saved_entry,
            },
            daemon=True,
            name=f"live-autopub-{self.session_id}-{clip_index}",
        ).start()

    def _run_auto_publish(
        self,
        *,
        project_slug: str,
        clip_index: int,
        clip_title: str,
        clip_duration: float,
        seo_pack: Dict[str, Any],
        saved_entry: Dict[str, Any],
    ) -> None:
        proj_dir = (self.clips_root / project_slug).resolve()
        video_path = proj_dir / f"clip_{clip_index}.mp4"
        thumb_candidate = proj_dir / "assets" / f"clip_{clip_index}_thumb.jpg"
        thumb_path = thumb_candidate if thumb_candidate.is_file() else None
        cover_offset_ms = int(min(2.0, max(0.5, clip_duration / 2.0)) * 1000)

        temp_drive_download = False
        if not video_path.is_file():
            drive_fid = None
            meta_file = proj_dir / "assets" / "metadata.json"
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    for c in meta.get("clips") or []:
                        if int(c.get("index", -1)) == clip_index:
                            drive_fid = c.get("drive_file_id")
                            break
                except Exception:
                    pass
            if drive_fid:
                try:
                    from src.gdrive_storage import download_drive_file_to_path
                    tmp_path = STORAGE_DIR / f"live_pub_{project_slug}_{clip_index}.mp4"
                    video_path = download_drive_file_to_path(drive_fid, tmp_path)
                    temp_drive_download = True
                except Exception as exc:
                    self._log(f"Auto-publish failed fetching clip #{clip_index} from Drive: {exc}", kind="error")
                    return
            else:
                self._log(f"Auto-publish failed for clip #{clip_index}: video file missing.", kind="error")
                return

        yt_seo = (seo_pack or {}).get("youtube_shorts") or {}
        ig_seo = (seo_pack or {}).get("instagram_reels") or {}
        tt_seo = (seo_pack or {}).get("tiktok") or {}

        yt_titles = yt_seo.get("title_options") or []
        best_title = str(yt_titles[0]).strip() if yt_titles else clip_title
        yt_desc = str(yt_seo.get("description") or "").strip()
        yt_tags = yt_seo.get("tags") if isinstance(yt_seo.get("tags"), list) else None
        ig_caption = str(ig_seo.get("caption") or yt_desc or best_title).strip()
        tt_caption = str(tt_seo.get("caption") or best_title).strip()

        plat_labels = ", ".join(p.title() for p in self.auto_publish_platforms)
        self._log(f"Auto-publishing clip #{clip_index} to {plat_labels}...", kind="rendering")

        saved_records: List[Dict[str, Any]] = []
        for plat in self.auto_publish_platforms:
            try:
                if plat == "youtube":
                    res = publish_youtube_short(
                        video_path=video_path,
                        title=best_title,
                        description=yt_desc,
                        tags=yt_tags,
                        privacy_status=self.auto_publish_privacy,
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
                with self._state_lock:
                    self.auto_published_count += 1
                    pubs = saved_entry.setdefault("publications", [])
                    pubs.append(res)
                status_label = "draft sent" if res.get("status") == "draft_sent" else "published"
                self._log(
                    f"Auto-{status_label} clip #{clip_index} to {plat.title()} ({res.get('privacy_status') or status_label})!",
                    kind="saved",
                )
            except Exception as exc:
                logger.warning("[LiveWatch %s] Auto-publish clip #%d to %s failed: %s", self.channel, clip_index, plat, exc)
                self._log(
                    f"Auto-publish clip #{clip_index} to {plat.title()} failed: {exc}",
                    kind="error",
                )

        if saved_records:
            try:
                save_clip_publications(self.clips_root, project_slug, clip_index, saved_records)
            except Exception as exc:
                logger.warning("Could not persist live auto-publish history: %s", exc)

        if temp_drive_download:
            video_path.unlink(missing_ok=True)
        else:
            try:
                from src.gdrive_storage import is_gdrive_enabled, should_delete_local, sync_project_clips_to_drive
                if is_gdrive_enabled() and should_delete_local():
                    sync_project_clips_to_drive(proj_dir, delete_local=True)
            except Exception:
                pass

    def to_dict(self) -> Dict[str, Any]:
        now_ts = time.time()
        with self._state_lock:
            self._prune_auto_pub_window_locked(now_ts)
            return {
                "session_id": self.session_id,
                "platform": self.platform,
                "url": self.url,
                "channel": self.channel,
                "title": self.title,
                "project_title": self.project_title,
                "project_slug": self.project_slug,
                "status": self.status,
                "chat_status": self.chat_status,
                "aspect_ratio": self.aspect_ratio,
                "sensitivity": self.sensitivity,
                "burn_subtitles": self.burn_subtitles,
                "cooldown_seconds": self.cooldown_seconds,
                "min_ai_score": self.min_ai_score,
                "user_focus": self.user_focus,
                "campaign_id": (self.campaign or {}).get("id"),
                "campaign_title": (self.campaign or {}).get("title"),
                "visual_rule_check": self.visual_rule_check,
                "auto_publish": self.auto_publish,
                "auto_publish_platforms": list(self.auto_publish_platforms),
                "auto_publish_min_score": self.auto_publish_min_score,
                "auto_publish_privacy": self.auto_publish_privacy,
                "auto_publish_max_per_hour": self.auto_publish_max_per_hour,
                "auto_published_last_hour": len(self._auto_pub_timestamps),
                "auto_published_count": self.auto_published_count,
                "started_at": self.started_at,
                "stopped_at": self.stopped_at,
                "buffer_seconds": round(self.recorder.buffer_seconds, 1),
                "facecam_locked": self.locked_facecam_box is not None,
                "total_chat_messages": self.engine.total_chat_messages,
                "candidates_checked": self.candidates_checked,
                "candidates_rejected": self.candidates_rejected,
                "clips_count": len(self.clips_saved),
                "clips": list(self.clips_saved[:20]),
                "telemetry": dict(self.engine.latest_telemetry),
                "sparkline": list(self.engine.sparkline),
                "events": list(self.events_log)[-25:],
                "error": self.error,
            }


class LiveWatchManager:
    """Thread-safe registry for concurrent Live Watch sessions with auto-resume persistence."""

    def __init__(self, clips_root: Path):
        self.clips_root = clips_root
        self._sessions: Dict[str, LiveWatchSession] = {}
        self._lock = threading.Lock()
        self._state_file = LIVE_STORAGE_DIR / "active_sessions.json"

    def _save_active_sessions(self) -> None:
        """Persists currently watching/clipping session configs so restarts auto-resume them."""
        try:
            with self._lock:
                configs = [
                    dict(s.launch_config)
                    for s in self._sessions.values()
                    if s.status in ("watching", "clipping")
                ]
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._state_file.with_suffix(".json.tmp")
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(configs, fh, indent=2)
            tmp_path.replace(self._state_file)
        except Exception as exc:
            logger.warning("[LiveWatchManager] Failed to persist active sessions: %s", exc)

    def restore_saved_sessions(self, get_campaign_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None) -> None:
        """Background-restores any Live Watch sessions that were active before an engine restart."""
        if not self._state_file.exists():
            return
        try:
            with open(self._state_file, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            if not isinstance(saved, list) or not saved:
                return
        except Exception as exc:
            logger.warning("[LiveWatchManager] Could not read saved sessions: %s", exc)
            return

        def _worker() -> None:
            logger.info("[LiveWatchManager] Auto-resuming %d saved Live Watch session(s)...", len(saved))
            for cfg in saved:
                if not isinstance(cfg, dict) or not cfg.get("url"):
                    continue
                url = str(cfg["url"]).strip()
                with self._lock:
                    already = any(
                        s.url == url and s.status in ("watching", "clipping")
                        for s in self._sessions.values()
                    )
                if already:
                    continue
                camp_id = cfg.get("campaign_id")
                campaign_obj = get_campaign_fn(str(camp_id)) if (camp_id and get_campaign_fn) else None
                try:
                    self.start_session(
                        url=url,
                        aspect_ratio=str(cfg.get("aspect_ratio") or "gaming_split"),
                        sensitivity=str(cfg.get("sensitivity") or "high"),
                        burn_subtitles=bool(cfg.get("burn_subtitles", True)),
                        cooldown_seconds=int(cfg.get("cooldown_seconds") or 75),
                        min_ai_score=int(cfg.get("min_ai_score") or 72),
                        user_focus=cfg.get("user_focus") or None,
                        auto_publish=bool(cfg.get("auto_publish", False)),
                        auto_publish_platforms=cfg.get("auto_publish_platforms") or [],
                        auto_publish_min_score=int(cfg.get("auto_publish_min_score") or 85),
                        auto_publish_privacy=str(cfg.get("auto_publish_privacy") or "public"),
                        auto_publish_max_per_hour=int(cfg.get("auto_publish_max_per_hour") or 4),
                        campaign=campaign_obj,
                        visual_rule_check=bool(cfg.get("visual_rule_check", True) and campaign_obj is not None),
                    )
                    logger.info("[LiveWatchManager] Auto-resumed live stream: %s", url)
                except Exception as exc:
                    logger.warning("[LiveWatchManager] Skipped auto-resume for %s (%s)", url, exc)
            # Update persisted list to reflect streams that actually came back online
            self._save_active_sessions()

        threading.Thread(target=_worker, daemon=True, name="live-watch-restore").start()

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = [s.to_dict() for s in self._sessions.values()]
        # Active sessions first, then newest started
        items.sort(key=lambda x: (x["status"] == "stopped", x["started_at"]), reverse=False)
        items.sort(key=lambda x: 0 if x["status"] in ("watching", "clipping") else 1)
        return items

    def start_session(
        self,
        url: str,
        aspect_ratio: str = "gaming_split",
        sensitivity: str = "high",
        burn_subtitles: bool = True,
        cooldown_seconds: int = 75,
        min_ai_score: int = 72,
        user_focus: Optional[str] = None,
        auto_publish: bool = False,
        auto_publish_platforms: Optional[List[str]] = None,
        auto_publish_min_score: int = 85,
        auto_publish_privacy: str = "public",
        auto_publish_max_per_hour: int = 4,
        campaign: Optional[Dict[str, Any]] = None,
        visual_rule_check: bool = True,
    ) -> Dict[str, Any]:
        resolved = resolve_live_stream(url)
        session_id = f"live_{uuid.uuid4().hex[:8]}"
        session = LiveWatchSession(
            session_id=session_id,
            resolved=resolved,
            clips_root=self.clips_root,
            aspect_ratio=aspect_ratio,
            sensitivity=sensitivity,
            burn_subtitles=burn_subtitles,
            cooldown_seconds=cooldown_seconds,
            min_ai_score=min_ai_score,
            user_focus=user_focus,
            auto_publish=auto_publish,
            auto_publish_platforms=auto_publish_platforms,
            auto_publish_min_score=auto_publish_min_score,
            auto_publish_privacy=auto_publish_privacy,
            auto_publish_max_per_hour=auto_publish_max_per_hour,
            campaign=campaign,
            visual_rule_check=visual_rule_check,
        )
        with self._lock:
            self._sessions[session_id] = session
        session.start()
        self._save_active_sessions()
        return session.to_dict()

    def stop_session(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
        if not session:
            raise KeyError("Live Watch session not found.")
        session.stop()
        self._save_active_sessions()
        return session.to_dict()

    def trigger_manual_clip(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
        if not session:
            raise KeyError("Live Watch session not found.")
        session.trigger_manual_clip()
        return session.to_dict()

    def reset_facecam_lock(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
        if not session:
            raise KeyError("Live Watch session not found.")
        session.locked_facecam_box = None
        session._log("Reset stream facecam lock; will re-detect on next clip.", kind="info")
        return session.to_dict()

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if not session:
            raise KeyError("Live Watch session not found.")
        session.cleanup_files()
        self._save_active_sessions()

    def stop_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
        for s in sessions:
            try:
                s.stop()
            except Exception:
                pass
