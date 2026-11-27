"""
Module for generating dynamic ASS subtitles with karaoke animations and layout boundaries.
"""

from typing import List, Dict, Any, Optional
import os
import re
import subprocess
import numpy as np
from config import get_logger

logger = get_logger(__name__)

# ─── Default subtitle styling (Yellow Cinema Bold Italic) ──────────────────────
DEFAULT_FONT_FAMILY = "Arial"
DEFAULT_FONT_SIZE = 80
DEFAULT_FONT_COLOR = "&H0034D6FB"   # ASS format for #FBD634 (warm cinema yellow)

FONT_NAME_RE = re.compile(r"^[A-Za-z0-9 _.-]{1,128}$")


def hex_to_ass_color(value: Optional[str]) -> str:
    """Convert #RRGGBB to ASS &H00BBGGRR format."""
    if not value or not re.fullmatch(r"#[0-9A-Fa-f]{6}", value):
        return DEFAULT_FONT_COLOR
    red = value[1:3]
    green = value[3:5]
    blue = value[5:7]
    return f"&H00{blue}{green}{red}".upper()


def resolve_font_family(value: Optional[str]) -> str:
    if not value:
        return DEFAULT_FONT_FAMILY
    cleaned = value.replace("_", " ").strip()
    return cleaned if FONT_NAME_RE.fullmatch(cleaned) else DEFAULT_FONT_FAMILY


def ms_to_ass_time(ms: float) -> str:
    """Converts milliseconds to ASS video format (H:MM:SS.CC)."""
    hours = int(ms // 3600000)
    minutes = int((ms % 3600000) // 60000)
    seconds = int((ms % 60000) // 1000)
    cents = int((ms % 1000) // 10)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{cents:02d}"


def _estimate_text_width(text: str, font_size: int) -> float:
    """Estimates rendered pixel width for bold-italic proportional text."""
    total = 0.0
    for ch in text:
        if ch == " ":
            total += 0.28
        elif ch in "il|!.,':;jtfrI":
            total += 0.34
        elif ch in "MWmw@#%&":
            total += 0.78
        elif ch.isupper() or ch.isdigit():
            total += 0.64
        else:
            total += 0.54
    return total * font_size


def _align_words_to_audio_onsets(
    clip_words: List[Dict[str, Any]],
    audio_source_path: Optional[str],
    start_s: float,
    end_s: float,
) -> List[Dict[str, Any]]:
    """
    Snaps word starts and ends to the exact 10ms acoustic RMS waveform of `[start_s, end_s]`.
    Handles BOTH pre-speech silence padding on opening words AND Whisper's zero-gap
    silence-stuffing (where `word[i].start == word[i-1].end` across a 300-800ms pause,
    even with a short reverb tail from the previous word before the silent valley).
    """
    if not clip_words or not audio_source_path or not os.path.isfile(audio_source_path):
        return clip_words
    dur = max(0.5, float(end_s) - float(start_s))
    try:
        from src.video_processing import build_hybrid_seek_input_args

        cmd = [
            "ffmpeg", "-v", "error",
            *build_hybrid_seek_input_args(audio_source_path, float(start_s), dur),
            "-vn",
            "-af", "aresample=async=1:first_pts=0",
            "-ac", "1", "-ar", "16000",
            "-f", "s16le", "pipe:1",
        ]
        raw = subprocess.check_output(cmd, timeout=10)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        hop = 160  # 10ms frames @ 16kHz
        n_frames = len(samples) // hop
        if n_frames < 20:
            return clip_words
        frames = samples[: n_frames * hop].reshape(n_frames, hop)
        db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-7)
        floor_db = float(np.percentile(db, 15))
        speech_db = float(np.percentile(db, 90))
        if speech_db - floor_db < 8.0:
            # Constant loud background music/noise with no clear voice-silence contrast
            return clip_words
    except Exception:
        return clip_words

    start_ms = float(start_s) * 1000.0
    out = [dict(w) for w in clip_words]
    silence_thresh = floor_db + 6.0  # True noise floor: preserves soft consonants (s/th/h/wh) and voiced tails
    for i, w in enumerate(out):
        ws = float(w.get("start", 0)) - start_ms
        we = float(w.get("end", 0)) - start_ms
        word_dur = we - ws
        if word_dur < 240.0:
            # Already tight (e.g. normal AssemblyAI word); never squeeze short words into strobe flashes
            continue
        f0 = max(0, int(ws // 10))
        f1 = min(n_frames, int(we // 10) + 1)
        if f1 - f0 < 12:
            continue
        seg = db[f0:f1]
        peak = float(np.max(seg))
        if peak < floor_db + 8.0:
            continue

        pk_idx = int(np.argmax(seg))
        valley_thresh = min(silence_thresh, peak - 22.0)
        onset_thresh = max(silence_thresh, min(peak - 18.0, speech_db - 20.0))

        # 1. Internal dead-silence valley before the word's main peak:
        #    Only catches Whisper stuffing a long (>=120ms) pause into a zero-gap word,
        #    leaving 30ms of consonant lead-in before vocal onset.
        shifted_by_valley = False
        if word_dur >= 360.0 and pk_idx >= 15:
            quiet_before = seg[:pk_idx] < valley_thresh
            run = 0
            last_valley_end = -1
            for k, is_q in enumerate(quiet_before):
                if is_q:
                    run += 1
                    if run >= 12:  # >= 120ms true dead-silence valley
                        last_valley_end = k
                else:
                    run = 0
            if last_valley_end >= 0:
                after = np.where(seg[last_valley_end + 1 :] >= onset_thresh)[0]
                if len(after) > 0:
                    onset_rel = max(0, (last_valley_end + 1 + int(after[0])) - 3)
                    shift_ms = min(900.0, float(onset_rel) * 10.0)
                    max_shift = max(0.0, (we - ws) - 180.0)
                    shift_ms = min(shift_ms, max_shift)
                    if shift_ms >= 80.0:
                        w["start"] = float(w["start"]) + shift_ms
                        ws += shift_ms
                        shifted_by_valley = True

        # 2. Direct leading dead-silence trim (only trims genuine >=140ms silence padding,
        #    keeping 40ms lead-in so soft consonants like s/th/wh/h are never clipped):
        if not shifted_by_valley and (we - ws) >= 280.0:
            active_lead = np.where(seg >= silence_thresh)[0]
            if len(active_lead) > 0 and active_lead[0] >= 14:  # >= 140ms true dead silence at start
                shift_ms = min(600.0, float(max(0, int(active_lead[0]) - 4)) * 10.0)
                max_shift = max(0.0, (we - ws) - 180.0)
                shift_ms = min(shift_ms, max_shift)
                if shift_ms >= 80.0:
                    w["start"] = float(w["start"]) + shift_ms
                    ws += shift_ms

        # 3. Trailing dead-silence trim (only trims genuine >=160ms silence tails,
        #    keeping 50ms of natural decay so words never vanish before the speaker finishes):
        f0_new = max(0, int(ws // 10))
        if f1 - f0_new >= 18:
            seg_tail = db[f0_new:f1]
            active_tail = np.where(seg_tail >= silence_thresh)[0]
            if len(active_tail) > 0:
                trail_frames = (len(seg_tail) - 1) - int(active_tail[-1])
                if trail_frames >= 16:  # >= 160ms dead trailing silence
                    trim_ms = min(600.0, max(0.0, float(trail_frames - 5) * 10.0))
                    if (float(w["end"]) - trim_ms) - float(w["start"]) >= 180.0:
                        w["end"] = float(w["end"]) - trim_ms
    return out


def _escape_ass_char(ch: str) -> str:
    if ch == "\\":
        return "\\\\"
    if ch == "{":
        return "\\{"
    if ch == "}":
        return "\\}"
    return ch


def _build_typed_hook_ass(
    text: str,
    max_line_width: float,
    font_size: int,
    yellow_ass_color: str,
) -> tuple[str, str, float]:
    """
    Formats an ALL-CAPS two-tone (white + yellow) opening hook title using the same
    bold-italic caption aesthetic at a larger display size, with a zero-jitter human-like
    letter-by-letter typing animation (`\\alpha&HFF&` -> reveal via `\\t(...)`).

    Returns `(shadow_ass_text, fg_ass_text, typing_duration_ms)`.
    """
    import hashlib
    import random

    cleaned = re.sub(r"[^\x20-\x7E]", "", str(text or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).upper()
    if not cleaned:
        return "", "", 0.0

    words = cleaned.split(" ")[:7]
    single = " ".join(words)

    # Split into 2 visually balanced lines (Line 1 = White, Line 2 = Yellow).
    # If very short (<= 2 words and fits easily), keep 1 line with first word White + second word Yellow.
    if len(words) <= 2 and _estimate_text_width(single, font_size) <= max_line_width * 0.85:
        if len(words) == 2:
            segments = [(words[0] + " ", "&H00FFFFFF"), (words[1], yellow_ass_color)]
        else:
            segments = [(words[0], yellow_ass_color)]
        use_newline = False
    else:
        best_split = max(1, len(words) // 2)
        best_score = float("inf")
        for k in range(1, len(words)):
            l1 = " ".join(words[:k])
            l2 = " ".join(words[k:])
            w1 = _estimate_text_width(l1, font_size)
            w2 = _estimate_text_width(l2, font_size)
            overflow = max(0.0, w1 - max_line_width) * 4.0 + max(0.0, w2 - max_line_width) * 4.0
            orphan_penalty = 180.0 if (k == 1 or k == len(words) - 1) and len(words) >= 4 else 0.0
            score = abs(w1 - w2) + overflow + orphan_penalty
            if score < best_score:
                best_score = score
                best_split = k
        line1 = " ".join(words[:best_split])
        line2 = " ".join(words[best_split:])
        segments = [(line1, "&H00FFFFFF"), (line2, yellow_ass_color)]
        use_newline = True

    # Generate human-like keystroke timings (deterministic per hook string)
    seed = int(hashlib.md5(cleaned.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)

    # Compute raw timestamps for each character across segments
    events: List[tuple[str, str, float, bool]] = []  # (char_or_newline, color, reveal_ms, is_control)
    cur_ms = 20.0
    for seg_idx, (seg_str, color) in enumerate(segments):
        if seg_idx > 0 and use_newline:
            events.append(("\\N", color, cur_ms, True))
            cur_ms += rng.uniform(55.0, 80.0)
        for ch_idx, ch in enumerate(seg_str):
            if ch == " ":
                events.append((" ", color, cur_ms, True))
                cur_ms += rng.uniform(35.0, 58.0)
            else:
                events.append((ch, color, cur_ms, False))
                # Natural human rhythm: fast bursts inside words, slight breath on punctuation
                if ch in "!?.,'\"-:":
                    cur_ms += rng.uniform(48.0, 70.0)
                elif ch_idx > 0 and seg_str[ch_idx - 1] == ch:
                    # Double letters type faster
                    cur_ms += rng.uniform(22.0, 32.0)
                else:
                    cur_ms += rng.uniform(26.0, 46.0)

    # Normalize total typing span into an energetic [680ms, 1150ms] window
    raw_total = max(1.0, cur_ms)
    if raw_total > 1150.0:
        scale = 1150.0 / raw_total
    elif raw_total < 680.0 and len(cleaned) >= 6:
        scale = 680.0 / raw_total
    else:
        scale = 1.0

    shadow_parts: List[str] = []
    fg_parts: List[str] = []
    active_color: Optional[str] = None
    last_reveal_ms = 0.0

    for tok, color, t_ms, is_ctrl in events:
        if is_ctrl:
            shadow_parts.append(tok)
            fg_parts.append(tok)
            continue
        t0 = int(round(t_ms * scale))
        t1 = t0 + 18  # 18ms crisp letter pop-in (smooth at 60fps)
        last_reveal_ms = float(t1)
        esc = _escape_ass_char(tok)
        color_tag = f"\\c{color}&" if color != active_color else ""
        active_color = color
        shadow_parts.append(f"{{\\alpha&HFF&\\t({t0},{t1},\\alpha&H48&)}}{esc}")
        fg_parts.append(f"{{{color_tag}\\alpha&HFF&\\t({t0},{t1},\\alpha&H00&)}}{esc}")

    return "".join(shadow_parts), "".join(fg_parts), last_reveal_ms


def generate_subtitles(
    words: List[Dict[str, Any]],
    clip: Dict[str, Any],
    idx: int,
    framing_meta: List[Dict[str, Any]],
    aspect_ratio: str = "9:16",
    video_width: int = 1080,
    video_height: int = 1920,
    font_family: Optional[str] = None,
    font_size: Optional[int] = None,
    font_color: Optional[str] = None,
    work_dir: str = "",
    audio_source_path: Optional[str] = None,
    hook_title: Optional[str] = None,
) -> str:
    """
    Generates an .ASS subtitle file dynamically mapping words iteratively to
    the bounding box framing logic dictating its positional styling.

    Supports both 9:16 vertical (Shorts/Reels/TikTok) and original widescreen layouts.
    Accepts optional font configuration from the frontend typography bridge:
      - font_family: e.g. "Montserrat", "Impact" (default: "Komika Axis")
      - font_size:   e.g. 40, 60, 115
      - font_color:  hex string e.g. "#FFFFFF", "#FFD700" (default: white)
    """
    logger.info(
        f"==================== PHASE 6: SUBTITLE GENERATION (Clip {idx}) ===================="
    )
    out = f"{work_dir}/temp_subtitles_{idx}.ass" if work_dir else f"temp_subtitles_{idx}.ass"
    start_ms = clip["start_time"] * 1000
    end_ms = clip["end_time"] * 1000

    # Configure canvas dimensions and responsive layout geometry
    is_original = (aspect_ratio == "original")
    res_x = int(video_width) if (is_original and video_width > 0) else 1080
    res_y = int(video_height) if (is_original and video_height > 0) else 1920

    resolved_family = resolve_font_family(font_family)
    if font_size and isinstance(font_size, int) and 30 <= font_size <= 250:
        resolved_size = font_size
    elif is_original:
        # Scale proportionally to vertical resolution for landscape (e.g. ~64pt at 1080p)
        resolved_size = max(36, int(round(DEFAULT_FONT_SIZE * (res_y / 1920.0))))
    else:
        resolved_size = DEFAULT_FONT_SIZE

    scale_ratio = (res_y / 1920.0) if is_original else 1.0
    margin_v = int(res_y * 0.08) if is_original else 442
    outline_val = round(max(1.2, 2.1 * scale_ratio), 2)
    shadow_dx = max(2, int(round(4 * scale_ratio)))
    shadow_dy = max(2, int(round(6 * scale_ratio)))
    shadow_blur = round(max(3.0, 7.0 * scale_ratio), 1)
    margin_lr = max(20, int(round(40 * scale_ratio)))
    resolved_ass_color = hex_to_ass_color(font_color)

    logger.info(
        f"Subtitle style locked: {resolved_family} Bold Italic / {resolved_size}pt / "
        f"canvas={res_x}x{res_y} / margin_v={margin_v} / color={resolved_ass_color}"
    )

    def get_layout_for_time(ms: float) -> Dict[str, Any]:
        for meta in framing_meta:
            if meta["start_ms"] <= ms <= meta["end_ms"]:
                return meta
        return {"flag": "SINGLE"}

    clip_words = [
        dict(w) for w in words if w.get("start", 0) >= start_ms and w.get("end", 0) <= end_ms
    ]

    if audio_source_path:
        clip_words = _align_words_to_audio_onsets(
            clip_words,
            audio_source_path,
            float(clip["start_time"]),
            float(clip["end_time"]),
        )

    # Enforce monotonic non-overlapping word bounds so ASS lines never stack
    for i in range(len(clip_words) - 1):
        cur_s = float(clip_words[i].get("start", 0))
        cur_e = float(clip_words[i].get("end", cur_s + 40))
        nxt_s = float(clip_words[i + 1].get("start", cur_e))
        if cur_e > nxt_s:
            clip_words[i]["end"] = max(cur_s + 40, nxt_s)

    # —— Romanized Hindi Mapping Pass (V6: Anchor-Pair Sync Lock) ——
    # Uses 'Roman:Original' pairs to lock transliterations to exact timestamps.
    rom_input = clip.get("romanized_words")
    if isinstance(rom_input, list) and len(clip_words) > 0:
        logger.info(f"Applying Anchor-Pair sync lock for clip {idx} ({len(rom_input)} segments)")
        word_idx = 0
        for segment in rom_input:
            segment_pairs = [p.strip() for p in segment.split("|") if ":" in p]
            for pair in segment_pairs:
                if word_idx >= len(clip_words):
                    break
                parts = pair.split(":", 1)
                if len(parts) == 2:
                    roman = parts[0].strip()
                    clip_words[word_idx]["text"] = roman
                word_idx += 1
    elif clip.get("romanized_transcript"):
        # Fallback to V1 (Space-separated string) for backward compatibility with cached clips
        rom_words = str(clip["romanized_transcript"]).strip().split()
        if abs(len(rom_words) - len(clip_words)) <= max(2, len(clip_words) // 5):
            for i in range(min(len(rom_words), len(clip_words))):
                clip_words[i]["text"] = rom_words[i]

    # Two-layer ASS header: soft blurred drop shadow (Layer 0) + crisp yellow bold italic text (Layer 1)
    # Plus larger ALL-CAPS white+yellow HookTitle style (same bold-italic caption style, ~1.18x larger)
    # with human-like letter-by-letter typing animation for the opening retention hook.
    hook_size = max(44, int(round(resolved_size * 1.18)))
    hook_outline = round(max(1.8, outline_val * 1.25), 2)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {res_x}
PlayResY: {res_y}
WrapStyle: 1

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: YellowShadow,{resolved_family},{resolved_size},&H48000000,&H48000000,&H48000000,&HFF000000,-1,-1,0,0,100,100,0,0,1,{outline_val},0,2,{margin_lr + shadow_dx},{max(0, margin_lr - shadow_dx)},{max(0, margin_v - shadow_dy)},1
Style: YellowCinema,{resolved_family},{resolved_size},{resolved_ass_color},{resolved_ass_color},&H00000000,&HFF000000,-1,-1,0,0,100,100,0,0,1,{outline_val},0,2,{margin_lr},{margin_lr},{margin_v},1
Style: HookShadow,{resolved_family},{hook_size},&H48000000,&H48000000,&H48000000,&HFF000000,-1,-1,0,0,100,100,0,0,1,{hook_outline},0,2,{margin_lr + shadow_dx},{max(0, margin_lr - shadow_dx)},{max(0, margin_v - shadow_dy)},1
Style: HookTitle,{resolved_family},{hook_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&HFF000000,-1,-1,0,0,100,100,0,0,1,{hook_outline},0,2,{margin_lr},{margin_lr},{margin_v},1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = []
    chunks = []
    max_line_width = max(240.0, (res_x - 2 * margin_lr) * 0.88)
    max_phrase_gap_ms = 130.0
    max_chunk_span_ms = 850.0
    max_chunk_words = 3
    max_chunk_chars = 16

    # 1. Natural 1-3 word Shorts/TikTok pacing: group continuous back-to-back words into crisp
    #    single-line phrases (<= 850ms span, <= 16 chars, <= 3 words) so tiny connector words
    #    ("a", "to", "in", "me") never flash solo for 3-6 frames while still staying locked to speech.
    current_chunk: List[Dict[str, Any]] = []
    current_words: List[str] = []
    for w in clip_words:
        word_str = str(w.get("text", "")).strip()
        if not word_str:
            continue

        if current_chunk:
            prev_w = current_chunk[-1]
            gap_ms = float(w.get("start", 0)) - float(prev_w.get("end", 0))
            chunk_span_ms = float(w.get("end", w.get("start", 0))) - float(current_chunk[0].get("start", 0))
            prev_text = str(prev_w.get("text", "")).strip()
            candidate_line = " ".join(current_words + [word_str])
            exceeds_width = _estimate_text_width(candidate_line, resolved_size) > max_line_width
            cur_dur_ms = float(w.get("end", 0)) - float(w.get("start", 0))
            prev_dur_ms = float(prev_w.get("end", 0)) - float(prev_w.get("start", 0))
            # Always absorb an ultra-short orphan word (<= 140ms, e.g. "a", "in", "to") if it fits cleanly
            is_tiny_orphan = (
                (cur_dur_ms <= 140.0 or prev_dur_ms <= 140.0)
                and gap_ms <= 160.0
                and len(current_chunk) < max_chunk_words
                and not exceeds_width
                and chunk_span_ms <= 1100.0
                and not prev_text.endswith((".", "!", "?", ","))
            )
            should_split = (
                gap_ms > max_phrase_gap_ms
                or len(current_chunk) >= max_chunk_words
                or exceeds_width
                or len(candidate_line) > max_chunk_chars
                or chunk_span_ms > max_chunk_span_ms
                or prev_text.endswith((".", "!", "?", ",", ";", ":"))
            )
            if should_split and not is_tiny_orphan:
                chunks.append(current_chunk)
                current_chunk = []
                current_words = []

        current_chunk.append(w)
        current_words.append(word_str)

    if current_chunk:
        chunks.append(current_chunk)

    clip_end_rel = max(0.0, end_ms - start_ms)

    # 1b. Opening ALL-CAPS White+Yellow Hook Title with human-like letter-by-letter typing animation:
    #     Types in smoothly over ~0.7-1.15s, holds ~1.0s for full readability, clears cleanly on the
    #     nearest caption chunk boundary, and suppresses regular yellow captions until it clears.
    hook_end_rel = 0.0
    hook_shadow_txt, hook_fg_txt, typing_dur_ms = (
        _build_typed_hook_ass(hook_title or "", max_line_width, hook_size, resolved_ass_color)
        if (hook_title and clip_end_rel >= 4000.0)
        else ("", "", 0.0)
    )
    if hook_fg_txt:
        target_ms = max(2100.0, typing_dur_ms + 1000.0)
        min_hold_ms = typing_dur_ms + 650.0
        max_hold_ms = typing_dur_ms + 1450.0
        chunk_starts = [
            max(0.0, float(ch[0].get("start", start_ms)) - start_ms)
            for ch in chunks
            if ch
        ]
        # Snap cleanly to a natural chunk start after typing completes so captions never start mid-phrase
        window_starts = [ts for ts in chunk_starts if min_hold_ms <= ts <= max_hold_ms]
        if window_starts:
            hook_end_rel = min(window_starts, key=lambda ts: abs(ts - target_ms))
        else:
            hook_end_rel = min(target_ms, clip_end_rel * 0.42)

        hook_layout_meta = get_layout_for_time(0.0)
        hook_layout = hook_layout_meta.get("flag", "SINGLE")
        hook_ass_start = ms_to_ass_time(0.0)
        hook_ass_end = ms_to_ass_time(hook_end_rel)
        if not is_original and hook_layout == "GAMING_SPLIT":
            seam_y = int(round(float(hook_layout_meta.get("seam_y", 640))))
            caption_y = min(res_y - 260, seam_y + 24)
            h_shadow_tags = f"{{\\an8\\pos({540 + shadow_dx},{caption_y + shadow_dy})\\blur{shadow_blur}\\fad(0,120)}}"
            h_fg_tags = f"{{\\an8\\pos(540,{caption_y})\\fad(0,120)}}"
        elif not is_original and hook_layout == "SPLIT":
            h_shadow_tags = f"{{\\an5\\pos({540 + shadow_dx},{960 + shadow_dy})\\blur{shadow_blur}\\fad(0,120)}}"
            h_fg_tags = "{\\an5\\pos(540,960)\\fad(0,120)}"
        else:
            h_shadow_tags = f"{{\\blur{shadow_blur}\\fad(0,120)}}"
            h_fg_tags = "{\\fad(0,120)}"

        lines.append(f"Dialogue: 0,{hook_ass_start},{hook_ass_end},HookShadow,,0,0,0,,{h_shadow_tags}{hook_shadow_txt}")
        lines.append(f"Dialogue: 1,{hook_ass_start},{hook_ass_end},HookTitle,,0,0,0,,{h_fg_tags}{hook_fg_txt}")

    # 2. Display each natural phrase block synced to speech: bridge tiny (<= 150ms) mid-sentence
    #    gaps so captions flow smoothly without 3-frame flicker, enforce a >= 200ms readable floor,
    #    and clear cleanly on real pauses / sentence endings.
    min_display_ms = 200.0
    max_bridge_gap_ms = 150.0
    for c_idx, chunk in enumerate(chunks):
        next_chunk_start_rel = (
            max(0.0, float(chunks[c_idx + 1][0].get("start", float("inf"))) - start_ms)
            if c_idx + 1 < len(chunks)
            else clip_end_rel
        )

        c_start = max(0.0, float(chunk[0].get("start", start_ms)) - start_ms)
        if hook_end_rel > 0.0 and c_start < hook_end_rel:
            continue

        raw_phrase = " ".join(
            str(cw.get("text", "")).strip() for cw in chunk if str(cw.get("text", "")).strip()
        )
        clean_phrase = raw_phrase.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        if not clean_phrase:
            continue

        c_end = min(
            float(chunk[-1].get("end", start_ms)) - start_ms,
            next_chunk_start_rel,
            clip_end_rel,
        )
        # Bridge tiny mid-sentence gaps so consecutive phrases don't blink off for a few frames
        if (
            c_idx + 1 < len(chunks)
            and 0.0 < (next_chunk_start_rel - c_end) <= max_bridge_gap_ms
            and not raw_phrase.endswith((".", "!", "?"))
        ):
            c_end = min(next_chunk_start_rel, clip_end_rel)

        # Keep every caption on screen long enough to read cleanly (without overlapping next chunk)
        if (c_end - c_start) < min_display_ms:
            c_end = min(c_start + min_display_ms, next_chunk_start_rel, clip_end_rel)

        if c_end <= c_start:
            continue

        ass_start = ms_to_ass_time(c_start)
        ass_end = ms_to_ass_time(c_end)
        layout_meta = get_layout_for_time(c_start)
        layout = layout_meta.get("flag", "SINGLE")

        if not is_original and layout == "GAMING_SPLIT":
            seam_y = int(round(float(layout_meta.get("seam_y", 640))))
            caption_y = min(res_y - 260, seam_y + 24)
            shadow_tags = f"{{\\an8\\pos({540 + shadow_dx},{caption_y + shadow_dy})\\blur{shadow_blur}}}"
            fg_tags = f"{{\\an8\\pos(540,{caption_y})}}"
        elif not is_original and layout == "SPLIT":
            shadow_tags = f"{{\\an5\\pos({540 + shadow_dx},{960 + shadow_dy})\\blur{shadow_blur}}}"
            fg_tags = "{\\an5\\pos(540,960)}"
        else:
            shadow_tags = f"{{\\blur{shadow_blur}}}"
            fg_tags = ""

        lines.append(f"Dialogue: 0,{ass_start},{ass_end},YellowShadow,,0,0,0,,{shadow_tags}{clean_phrase}")
        lines.append(f"Dialogue: 1,{ass_start},{ass_end},YellowCinema,,0,0,0,,{fg_tags}{clean_phrase}")

    with open(out, "w", encoding="utf-8") as f:
        f.write(header)
        for line in lines:
            f.write(line + "\n")

    return out


def generate_karaoke_ass(
    words: List[Dict[str, Any]],
    clip_start_s: float,
    clip_end_s: float,
    output_ass_path: str,
    framing_meta: Optional[List[Dict[str, Any]]] = None,
    aspect_ratio: str = "9:16",
    video_width: int = 1080,
    video_height: int = 1920,
    preset_name: str = "hormozi",
) -> str:
    """Compatibility wrapper for generate_subtitles supporting direct path output."""
    clip_dict = {"start_time": clip_start_s, "end_time": clip_end_s}
    import tempfile
    import shutil
    with tempfile.TemporaryDirectory() as td:
        out_file = generate_subtitles(
            words=words,
            clip=clip_dict,
            idx=0,
            framing_meta=framing_meta or [],
            aspect_ratio=aspect_ratio,
            video_width=video_width,
            video_height=video_height,
            work_dir=td,
        )
        shutil.copy2(out_file, output_ass_path)
    return output_ass_path


def burn_subtitles_to_video(
    video_path: str,
    ass_path: str,
    output_path: str,
    fonts_dir: Optional[str] = None,
) -> str:
    """Burns ASS subtitles into video using FFmpeg libass filter."""
    import subprocess
    import pathlib
    safe_ass = str(pathlib.Path(ass_path).resolve()).replace("\\", "/").replace(":", "\\:")
    vf_filter = f"ass={safe_ass}"
    if fonts_dir and pathlib.Path(fonts_dir).exists():
        safe_fonts = str(pathlib.Path(fonts_dir).resolve()).replace("\\", "/").replace(":", "\\:")
        vf_filter += f":fontsdir={safe_fonts}"
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", vf_filter,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-crf", "23",
        "-c:a", "copy",
        "-movflags", "+faststart",
        output_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return output_path
