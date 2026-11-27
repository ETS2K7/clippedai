import os
import re
import json
import logging
import subprocess
import numpy as np
import requests
from typing import List, Dict, Any, Optional

from config import (
    get_logger,
    MIN_CLIP_DURATION,
    MAX_CLIP_DURATION,
    VIRALITY_CACHE_DIR,
)

logger = get_logger(__name__)

_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.",
    "vs.", "etc.", "e.g.", "i.e.", "u.s.", "u.k.", "a.m.", "p.m.",
}

_SHORT_REACTION_WORDS = {
    "no", "way", "what", "bro", "bruh", "yo", "wait", "damn", "crazy",
    "wild", "insane", "cooked", "real", "deadass", "facts", "fr", "wtf",
    "omg", "oh", "my", "god", "nah", "yeah", "yes", "lets", "let's", "go",
    "haha", "lmao", "stop", "hold", "on", "chill", "wow", "whoa",
}

HOOK_KEYWORDS = {
    "curiosity": [
        "secret", "why", "how", "nobody knows", "hidden", "reason", "truth",
        "actually", "realized", "discovered", "shocking", "insane", "crazy",
    ],
    "contrarian": [
        "stop", "wrong", "lie", "never", "myth", "worst", "mistake", "don't",
        "bad advice", "scam", "waste of time", "failed", "quit",
    ],
    "insight": [
        "formula", "framework", "step", "rule", "lesson", "strategy", "hack",
        "system", "principle", "key", "method", "learned",
    ],
}


def _group_into_sentences(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Groups word-level timestamps into natural sentences / speech utterances.
    Splits on:
      - terminal punctuation (`.`, `?`, `!`), ignoring abbreviations like `Mr.` / `Dr.`
      - natural speech or action pauses (`>= 0.75s`)
      - speaker changes with a pause (`>= 0.20s`)
    """
    if not words:
        return []

    sentences: List[Dict[str, Any]] = []
    current_words: List[str] = []
    sentence_start: Optional[float] = None

    for i, w in enumerate(words):
        txt = str(w.get("text", "")).strip()
        if not txt:
            continue

        w_start = float(w.get("start", 0)) / 1000.0
        w_end = float(w.get("end", w.get("start", 0))) / 1000.0

        if sentence_start is None:
            sentence_start = w_start
        current_words.append(txt)

        is_last = i == len(words) - 1
        lower_txt = txt.lower()
        ends_punct = (
            any(txt.endswith(p) for p in (".", "?", "!"))
            and lower_txt not in _ABBREVIATIONS
        )

        long_pause = False
        speaker_turn = False
        if not is_last:
            nxt = words[i + 1]
            nxt_start = float(nxt.get("start", w.get("end", 0))) / 1000.0
            gap = nxt_start - w_end
            long_pause = gap >= 0.75
            cur_spk = w.get("speaker")
            nxt_spk = nxt.get("speaker")
            if cur_spk and nxt_spk and cur_spk != nxt_spk and gap >= 0.20:
                speaker_turn = True

        # Avoid giant unpunctuated run-on blocks (> 14s) by splitting at smaller pauses
        cur_dur = w_end - sentence_start
        soft_pause_break = False
        if not is_last and cur_dur >= 10.0:
            nxt_start = float(words[i + 1].get("start", w.get("end", 0))) / 1000.0
            if (nxt_start - w_end) >= 0.35 or txt.endswith(","):
                soft_pause_break = True

        if ends_punct or long_pause or speaker_turn or soft_pause_break or is_last:
            sentences.append({
                "text": " ".join(current_words),
                "start": sentence_start,
                "end": max(sentence_start + 0.05, w_end),
                "duration": max(0.05, w_end - sentence_start),
                "word_count": len(current_words),
            })
            current_words = []
            sentence_start = None

    # Annotate exact silence gaps before/after each sentence
    for idx, s in enumerate(sentences):
        s["pause_before"] = (
            max(0.0, s["start"] - sentences[idx - 1]["end"]) if idx > 0 else s["start"]
        )
        s["pause_after"] = (
            max(0.0, sentences[idx + 1]["start"] - s["end"])
            if idx + 1 < len(sentences)
            else 999.0
        )

    return sentences


def _extend_end_for_action_audio(
    video_path: str,
    base_end: float,
    max_end: float,
) -> float:
    """
    Checks up to 3.0s of audio immediately after the final spoken sentence.
    If loud laughter, screaming, or gameplay explosion energy is still ongoing
    (during a speech gap before the next sentence), extends the clip end cleanly
    until the action energy settles so clips never slam shut mid-laugh or mid-action.
    """
    probe_dur = min(3.0, max_end - base_end)
    if probe_dur < 0.6 or not video_path or not os.path.exists(video_path):
        return base_end

    # Measure reference loudness over the 4s preceding base_end plus the 3s tail
    ref_start = max(0.0, base_end - 4.0)
    total_probe = (base_end - ref_start) + probe_dur
    try:
        raw_pcm = subprocess.check_output(
            [
                "ffmpeg", "-v", "error",
                "-ss", f"{ref_start:.3f}",
                "-i", video_path,
                "-t", f"{total_probe:.3f}",
                "-vn", "-ac", "1", "-ar", "8000",
                "-f", "s16le", "pipe:1",
            ],
            timeout=6,
        )
        samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size < 1600:
            return base_end

        # 100ms RMS windows (800 samples @ 8kHz)
        step = 800
        n_win = samples.size // step
        rms = np.sqrt(np.mean(samples[: n_win * step].reshape(n_win, step) ** 2, axis=1)) + 1e-7
        db = 20.0 * np.log10(rms)

        split_idx = int(round((base_end - ref_start) * 10.0))
        if split_idx < 5 or split_idx >= n_win:
            return base_end

        ref_db = float(np.median(db[:split_idx]))
        tail_db = db[split_idx:]
        # Action/laugh/scream threshold: stays near or above active speech level
        active_thresh = max(-34.0, ref_db - 2.0)

        # Walk forward through tail windows; stop once 3 consecutive quiet windows (300ms) appear
        quiet_run = 0
        last_active_idx = -1
        for k, val in enumerate(tail_db):
            if val >= active_thresh:
                last_active_idx = k
                quiet_run = 0
            else:
                quiet_run += 1
                if quiet_run >= 3:
                    break

        if last_active_idx >= 0:
            # Add 0.25s natural decay after the last loud beat
            extended = min(max_end, base_end + (last_active_idx + 1) * 0.1 + 0.25)
            return extended
    except Exception:
        pass
    return base_end


def snap_to_natural_boundaries(
    raw_start: float,
    raw_end: float,
    words: List[Dict[str, Any]],
    total_duration: Optional[float] = None,
    video_path: Optional[str] = None,
    min_dur: float = 8.0,
    max_dur: float = 48.0,
) -> Dict[str, float]:
    """
    Snaps raw LLM clip timestamps to clean, complete sentence and action boundaries:
      - Never cuts into the middle of a sentence at start.
      - Never cuts off mid-sentence or mid-reaction at end.
      - Automatically includes a brief trailing reaction exclamation (e.g. 'No way!')
        when it follows immediately after the closing line.
      - Applies gap-aware pre/post breath padding so adjacent sentences never bleed in.
      - Optionally inspects trailing audio energy to avoid cutting mid-laugh/explosion.
    """
    sentences = _group_into_sentences(words)
    if not sentences:
        s = max(0.0, float(raw_start))
        e = max(s + 5.0, float(raw_end))
        if total_duration:
            e = min(float(total_duration), e)
        return {"start": round(s, 2), "end": round(e, 2)}

    max_ts = float(total_duration) if total_duration and total_duration > 0 else (sentences[-1]["end"] + 1.0)

    # 1. Pick opening sentence index (never start mid-sentence)
    s_idx = 0
    for idx, sent in enumerate(sentences):
        if sent["start"] <= raw_start <= sent["end"]:
            frac = (raw_start - sent["start"]) / max(0.1, sent["duration"])
            # Only skip to next sentence if raw_start is near the very end of a long sentence
            if frac > 0.72 and sent["duration"] > 5.0 and idx + 1 < len(sentences):
                s_idx = idx + 1
            else:
                s_idx = idx
            break
        if sent["start"] > raw_start:
            # raw_start fell inside a silence gap before `idx`
            if idx > 0 and (raw_start - sentences[idx - 1]["end"]) < (sent["start"] - raw_start) and sentences[idx - 1]["duration"] <= 4.0:
                s_idx = idx
            else:
                s_idx = idx
            break
    else:
        s_idx = len(sentences) - 1

    # 2. Pick closing sentence index (always finish the active sentence completely!)
    e_idx = s_idx
    for idx in range(s_idx, len(sentences)):
        sent = sentences[idx]
        if sent["start"] <= raw_end <= sent["end"]:
            # If raw_end barely touches the very start (< 15%) of a new sentence after we already have >= 14s,
            # end cleanly on the previous completed sentence instead of pulling in an unrelated new topic.
            frac = (raw_end - sent["start"]) / max(0.1, sent["duration"])
            if idx > s_idx and frac < 0.15 and (sentences[idx - 1]["end"] - sentences[s_idx]["start"]) >= min_dur:
                e_idx = idx - 1
            else:
                e_idx = idx
            break
        if sent["start"] > raw_end:
            e_idx = max(s_idx, idx - 1)
            break
    else:
        e_idx = len(sentences) - 1

    # 3. Follow-through check: if a tiny immediate reaction follows (`No way!`, `Bro!`), keep it!
    while e_idx + 1 < len(sentences):
        nxt = sentences[e_idx + 1]
        gap = nxt["start"] - sentences[e_idx]["end"]
        nxt_tokens = {re.sub(r"\W+", "", t.lower()) for t in nxt["text"].split()}
        is_short_reaction = (
            gap <= 0.65
            and nxt["word_count"] <= 5
            and nxt["duration"] <= 2.6
            and (
                nxt["text"].endswith("!")
                or nxt["text"].endswith("?")
                or bool(nxt_tokens & _SHORT_REACTION_WORDS)
            )
        )
        if is_short_reaction and (nxt["end"] - sentences[s_idx]["start"]) <= max_dur:
            e_idx += 1
        else:
            break

    # 4. Enforce min/max duration strictly on complete sentence boundaries.
    #    When the climax sits near the end of a live buffer (`e_idx == last`), expand `s_idx`
    #    backward to pull in the setup context instead of shipping a 6-second contextless scream!
    while (sentences[e_idx]["end"] - sentences[s_idx]["start"]) < min_dur and e_idx + 1 < len(sentences):
        e_idx += 1
    while (sentences[e_idx]["end"] - sentences[s_idx]["start"]) < min_dur and s_idx > 0:
        s_idx -= 1
    while (sentences[e_idx]["end"] - sentences[s_idx]["start"]) > max_dur and e_idx > s_idx:
        e_idx -= 1

    # 5. Gap-aware pre-roll breath pad (never bleeds into previous sentence!)
    gap_before = sentences[s_idx]["pause_before"]
    pre_pad = min(0.25, gap_before * 0.45) if s_idx > 0 else min(0.25, sentences[s_idx]["start"])
    snapped_start = max(0.0, sentences[s_idx]["start"] - pre_pad)

    # 6. Gap-aware post-roll action/reaction tail pad (never bleeds into next sentence!)
    gap_after = sentences[e_idx]["pause_after"]
    base_end = sentences[e_idx]["end"]
    if e_idx + 1 < len(sentences):
        safe_ceiling = min(max_ts, sentences[e_idx + 1]["start"] - 0.12)
    else:
        safe_ceiling = max_ts

    if gap_after >= 1.2:
        post_pad = min(0.85, gap_after * 0.55)
    else:
        post_pad = min(0.32, gap_after * 0.45)

    snapped_end = min(safe_ceiling, base_end + post_pad)

    # 7. Optional audio-energy action-tail check during speech pauses (catches laughs/screams/explosions)
    if video_path and gap_after >= 1.0 and (safe_ceiling - snapped_end) >= 0.4:
        action_ceiling = min(safe_ceiling, base_end + 3.0, snapped_start + max_dur)
        if action_ceiling > snapped_end:
            snapped_end = max(snapped_end, _extend_end_for_action_audio(video_path, base_end, action_ceiling))

    snapped_end = max(snapped_start + 1.0, min(max_ts, snapped_end))
    # Final hard duration floor when the source window itself is long enough (e.g. silent visual setup before scream)
    eff_min = min(float(min_dur), max_ts)
    if (snapped_end - snapped_start) < eff_min:
        snapped_start = max(0.0, snapped_end - eff_min)
        if (snapped_end - snapped_start) < eff_min:
            snapped_end = min(max_ts, snapped_start + eff_min)
    return {
        "start": round(snapped_start, 2),
        "end": round(snapped_end, 2),
    }


def _snap_to_word_boundary(
    raw_start: float,
    raw_end: float,
    words: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Backwards-compatible alias delegating to natural sentence/action boundary snapping."""
    return snap_to_natural_boundaries(raw_start, raw_end, words)


def _heuristic_clip_selection(
    words: List[Dict[str, Any]],
    target_count: int = 3,
    user_focus: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    High-accuracy heuristic selector used if LLM providers are unavailable or quota-limited.
    Evaluates hook momentum, question/exclamation density, speech pace, and user focus keywords.
    """
    sentences = _group_into_sentences(words)
    if not sentences:
        total_duration = (words[-1]["end"] - words[0]["start"]) / 1000.0 if words else 30.0
        return [{
            "title": "Top Moment from Video",
            "start_time": 0.0,
            "end_time": min(total_duration, 35.0),
            "virality_score": 85,
            "hook_type": "curiosity_gap",
            "hook_rationale": "High-retention segment capturing the primary narrative flow.",
        }]

    focus_terms = (
        [t for t in re.split(r"\W+", user_focus.lower()) if len(t) > 2]
        if user_focus
        else []
    )

    scored_candidates = []
    min_dur = MIN_CLIP_DURATION
    max_dur = MAX_CLIP_DURATION

    # Scan multi-sentence windows within duration bounds
    for i in range(len(sentences)):
        curr_text = []
        start_t = sentences[i]["start"]
        for j in range(i, len(sentences)):
            curr_text.append(sentences[j]["text"])
            end_t = sentences[j]["end"]
            dur = end_t - start_t

            if min_dur <= dur <= max_dur:
                combined_text = " ".join(curr_text).lower()
                opening_sentence = sentences[i]["text"].lower()

                score = 60
                hook_type = "insight"

                # Boost if matches user focus topic/keyword
                if focus_terms:
                    matched_focus = [t for t in focus_terms if t in combined_text]
                    if matched_focus:
                        score += 25 * len(matched_focus)
                        if any(t in opening_sentence for t in matched_focus):
                            score += 15

                # Check opening hook strength
                for kw in HOOK_KEYWORDS["curiosity"]:
                    if kw in opening_sentence:
                        score += 8
                        hook_type = "curiosity_gap"
                for kw in HOOK_KEYWORDS["contrarian"]:
                    if kw in opening_sentence:
                        score += 10
                        hook_type = "contrarian"

                if "?" in opening_sentence:
                    score += 6
                if "!" in opening_sentence:
                    score += 4

                # Check speech cadence (words per minute)
                clip_words_count = sum(len(sentences[k]["text"].split()) for k in range(i, j + 1))
                wpm = (clip_words_count / dur) * 60.0
                if 130 <= wpm <= 180:
                    score += 6

                score = min(score, 98)

                scored_candidates.append({
                    "start_time": start_t,
                    "end_time": end_t,
                    "text": " ".join(curr_text),
                    "virality_score": score,
                    "hook_type": hook_type,
                    "title": sentences[i]["text"].strip()[:65],
                })

    scored_candidates.sort(key=lambda x: x["virality_score"], reverse=True)

    # Pick non-overlapping top clips
    selected: List[Dict[str, Any]] = []
    for cand in scored_candidates:
        if len(selected) >= target_count:
            break
        overlap = any(
            not (cand["end_time"] <= s["start_time"] or cand["start_time"] >= s["end_time"])
            for s in selected
        )
        if not overlap:
            selected.append({
                "title": cand["title"],
                "start_time": cand["start_time"],
                "end_time": cand["end_time"],
                "virality_score": cand["virality_score"],
                "hook_type": cand["hook_type"],
                "hook_rationale": f"High pacing and strong opening hook ({cand['hook_type'].replace('_', ' ')}).",
            })

    # If no window matched, return a single fallback clip
    if not selected:
        dur = min(sentences[-1]["end"], 30.0)
        selected.append({
            "title": sentences[0]["text"][:60],
            "start_time": 0.0,
            "end_time": dur,
            "virality_score": 82,
            "hook_type": "curiosity_gap",
            "hook_rationale": "High-retention opening segment.",
        })

    return selected


def _call_gemini_llm(
    transcript_prompt: str,
    num_clips: int = 3,
    *,
    model_override: Optional[str] = None,
    thinking_level: str = "MEDIUM",
) -> Optional[List[Dict[str, Any]]]:
    if num_clips <= 0:
        count_rule = (
            "Select EVERY genuine, standalone viral or entertaining highlight moment (calibrated score >= 75/100). "
            "Target 18-34s for optimal retention (or 10-18s for self-contained instant fails/jump scares), "
            "but ALWAYS include the full setup/context before the peak moment - extending up to 45s is completely fine if needed so a cold viewer understands the whole joke or situation. "
            "If this window is mostly routine gameplay muttering, driving, waiting screens, BRB, silence, or mid-conversation filler with no clear setup + payoff, return an empty clips array []."
        )
    else:
        clip_word = "clip" if num_clips == 1 else "clips"
        count_rule = (
            f"Select up to {num_clips} high-impact, standalone {clip_word}. "
            "Target 18-34s (or 10-18s for self-contained instant fails), and freely extend up to 45s whenever extra setup is needed for full context."
        )

    system_prompt = (
        "You are a sharp short-form viral editor for TikTok, YouTube Shorts, and Instagram Reels. "
        f"{count_rule}\n"
        "CALIBRATED SCORE ANCHORS (be honest - never inflate dead filler, but do capture every strong entertaining moment):\n"
        "- 0-49: dead air, loading/pause/menu screen, routine driving/looting/muttering ('open the truck', 'go left', 'wait hold on').\n"
        "- 50-69: mildly amusing chatter, sub/donation/TTS readouts, or mid-conversation talk requiring prior stream context.\n"
        "- 70-74: borderline moment with weak setup or flat payoff.\n"
        "- 75-87: strong standalone viral/entertaining clip (clear setup/context + funny/cool/chaotic moment + crisp payoff).\n"
        "- 88-100: top-1% viral moment (absurd NPC AI, sudden ambush/jump scare, insane ragdoll/glitch fail, unhinged reaction, or hilarious twist).\n"
        "STRICT RULES:\n"
        "1) CONTEXT FIRST, THEN TIGHT RETENTION: Never cut straight to a scream or peak reaction without its setup! Include the complete premise (the plan, bet, question, dialogue, or action that leads into the climax). Aim for 18-34s (10-18s for purely visual instant fails), and extending up to 45s to preserve essential setup context is ALWAYS better than a confusing clip.\n"
        "2) TEMPORAL LAG: When an audience chat spike is noted, the setup & event happened 10-35s BEFORE chat exploded. Start on the full setup before the event, and cut cleanly 1-2s after peak reaction resolves.\n"
        "3) FALSE-POSITIVE & SAFETY BLACKLIST: Reject sub/donation/TTS reads (unless a hilarious twist), in-game car radio music singalongs (copyright), pause/map/loading screens, nudity/strip-club scenes, and graphic gunfights in the first 7s with no comedy/hook.\n"
        "4) CLEAN BOUNDARIES: Start on the exact start timestamp of the setup's opening sentence and end on the exact end timestamp of the closing sentence right after the payoff lands."
    )
    response_schema = {
        "type": "OBJECT",
        "properties": {
            "clips": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "moment_type": {"type": "STRING"},
                        "opening_hook": {"type": "STRING"},
                        "payoff_beat": {"type": "STRING"},
                        "hook_rationale": {"type": "STRING"},
                        "title": {"type": "STRING"},
                        "hook_type": {"type": "STRING"},
                        "start_time": {"type": "NUMBER"},
                        "end_time": {"type": "NUMBER"},
                        "virality_score": {"type": "INTEGER"},
                    },
                    "required": [
                        "moment_type",
                        "opening_hook",
                        "payoff_beat",
                        "hook_rationale",
                        "title",
                        "hook_type",
                        "start_time",
                        "end_time",
                        "virality_score",
                    ],
                },
            }
        },
        "required": ["clips"],
    }

    # 1. Primary: Vertex AI (Gemini 4 Hydrogen by default, or Gemini 3.8 Flash for multi-hour windows)
    try:
        from src.vertex_llm import generate_vertex_json

        vertex_data = generate_vertex_json(
            transcript_prompt,
            model=model_override,
            system_instruction=system_prompt,
            response_schema=response_schema,
            temperature=0.25,
            thinking_level=thinking_level,
            tag="Virality",
        )
        if isinstance(vertex_data, dict) and isinstance(vertex_data.get("clips"), list):
            if num_clips <= 0 or vertex_data["clips"]:
                return vertex_data["clips"]
    except Exception as e:
        logger.warning("Vertex AI virality call failed: %s", e)

    # 2. Secondary: Google AI Studio API key fallback
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=transcript_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=0.25,
            ),
        )
        data = json.loads(response.text)
        return data.get("clips", [])
    except Exception as e:
        logger.warning("Gemini LLM call failed: %s", e)
        return None


def _call_groq_llm(transcript_prompt: str, num_clips: int = 3) -> Optional[List[Dict[str, Any]]]:
    api_key = os.getenv("GROQ_KEY")
    if not api_key:
        return None

    models = [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
    ]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    clip_word = "clip" if num_clips == 1 else "clips"
    system_instruction = (
        "You are a ruthlessly selective short-form viral editor for TikTok, YouTube Shorts, and Instagram Reels. "
        f"Select up to {num_clips} high-impact, standalone {clip_word} (target 18-34s, or 10-18s for self-contained instant fails, extending up to 45s whenever needed to include full setup/context). "
        "NEVER cut straight to a peak reaction without its setup! Reject generic gameplay chatter, sub/donation reads, car-radio music, or slow rambling. Start on the setup's opening sentence and end cleanly 1-2s after the payoff resolves. "
        "Always respond with valid JSON containing a 'clips' array with keys: "
        "moment_type, opening_hook, payoff_beat, hook_rationale, title, hook_type, start_time, end_time, virality_score."
    )

    for model in models:
        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": transcript_prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.4,
            }
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=25,
            )
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                clips = parsed.get("clips", [])
                if clips and isinstance(clips, list):
                    logger.info("Successfully selected viral clips using Groq (%s)", model)
                    return clips
            else:
                logger.warning("Groq model %s returned status %d", model, resp.status_code)
        except Exception as e:
            logger.warning("Groq call failed for %s: %s", model, e)

    return None


def _call_openrouter_llm(transcript_prompt: str, num_clips: int = 3) -> Optional[List[Dict[str, Any]]]:
    api_key = os.getenv("OPENROUTER_KEY")
    if not api_key:
        return None

    models = [
        "google/gemini-2.5-flash",
        "meta-llama/llama-3.3-70b-instruct",
        "anthropic/claude-3.5-haiku",
    ]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    clip_word = "clip" if num_clips == 1 else "clips"
    system_instruction = (
        "You are a ruthlessly selective short-form viral editor for TikTok, YouTube Shorts, and Instagram Reels. "
        f"Select up to {num_clips} high-impact, standalone {clip_word} (target 18-34s, or 10-18s for self-contained instant fails, extending up to 45s whenever needed to include full setup/context). "
        "NEVER cut straight to a peak reaction without its setup! Reject generic gameplay chatter, sub/donation reads, car-radio music, or slow rambling. Start on the setup's opening sentence and end cleanly 1-2s after the payoff resolves. "
        "Always respond with valid JSON containing a 'clips' array with keys: "
        "moment_type, opening_hook, payoff_beat, hook_rationale, title, hook_type, start_time, end_time, virality_score."
    )

    for model in models:
        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": transcript_prompt},
                ],
                "response_format": {"type": "json_object"},
                "max_tokens": 1500,
                "temperature": 0.4,
            }
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                clips = parsed.get("clips", [])
                if clips and isinstance(clips, list):
                    logger.info("Successfully selected viral clips using OpenRouter (%s)", model)
                    return clips
            else:
                logger.warning("OpenRouter model %s returned status %d", model, resp.status_code)
        except Exception as e:
            logger.warning("OpenRouter call failed for %s: %s", model, e)

    return None


def select_viral_clips(
    words: List[Dict[str, Any]],
    user_focus: Optional[str] = None,
    source_fingerprint: Optional[str] = None,
    num_clips: int = 3,
    video_path: Optional[str] = None,
    total_duration: Optional[float] = None,
    hype_peaks: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Stage-1 viral discovery: selects top viral candidate moments using audience hype
    signals (YouTube Live Chat Replay / Most-Replayed heatmap) + strict transcript scoring,
    targeting tight 15-34s retention arcs.
    """
    if not words:
        return []

    auto_mode = int(num_clips or 0) <= 0
    max_auto_clips = 20
    target_clips = max_auto_clips if auto_mode else max(1, min(10, int(num_clips)))

    # Check disk cache (v3 suffix reflects 75+ context-first selection)
    cache_file = None
    if source_fingerprint:
        clean_focus = re.sub(r"\W+", "_", (user_focus or "all").strip().lower())
        suffix = "_auto_v3" if auto_mode else f"_n{target_clips}_v3"
        cache_file = VIRALITY_CACHE_DIR / f"{source_fingerprint}_{clean_focus}{suffix}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                    if cached:
                        logger.info("Loaded viral clip selection from cache: %s", cache_file.name)
                        refined = []
                        for item in cached[:target_clips]:
                            c = dict(item)
                            snapped = snap_to_natural_boundaries(
                                float(c.get("start_time", 0.0)),
                                float(c.get("end_time", 25.0)),
                                words,
                                total_duration=total_duration,
                                video_path=video_path,
                                min_dur=8.0,
                                max_dur=48.0,
                            )
                            c["start_time"] = snapped["start"]
                            c["end_time"] = snapped["end"]
                            c["duration"] = round(snapped["end"] - snapped["start"], 2)
                            refined.append(c)
                        return refined
            except Exception as e:
                logger.warning("Failed to read virality cache: %s", e)

    sentences = _group_into_sentences(words)
    if not sentences:
        return []

    span_s = float(sentences[-1]["end"]) - float(sentences[0]["start"])
    is_long_vod = span_s > 1200.0 or len(sentences) > 320

    raw_clips: Optional[List[Dict[str, Any]]] = None
    if is_long_vod:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        t_min = float(sentences[0]["start"])
        t_max = float(sentences[-1]["end"])
        window_tasks: List[tuple[List[Dict[str, Any]], str]] = []

        # 1) Prioritize audience-verified hype peaks with temporal-lag lookback:
        # Chat explosions lag 5-25s AFTER the actual setup/event, so look back 48s before chat spikes
        # and only 14s after. For YouTube rewatch heatmaps, viewers scrub to the start/climax directly.
        if hype_peaks:
            for peak in hype_peaks[:30]:
                pt = float(peak.get("time_s", 0.0))
                src = str(peak.get("source") or "")
                if src == "live_chat":
                    lo, hi = pt - 48.0, pt + 14.0
                else:
                    lo, hi = pt - 22.0, pt + 36.0
                w_sents = [s for s in sentences if lo <= float(s["start"]) <= hi]
                if len(w_sents) >= 4:
                    note = str(peak.get("note") or f"Audience hype peak at {pt:.0f}s")
                    if src == "live_chat":
                        note += f" [peak at {pt:.0f}s; actual setup/event happened ~5-25s earlier]"
                    window_tasks.append((w_sents, note))

        # 2) Also scan broad transcript windows (capped to <=32 evenly spaced 12-min windows on huge VODs)
        if len(window_tasks) < 12:
            window_len_s = 720.0
            step_s = 660.0
            broad_windows: List[List[Dict[str, Any]]] = []
            cur = t_min
            while cur < t_max:
                w_sents = [s for s in sentences if cur <= float(s["start"]) <= cur + window_len_s]
                if len(w_sents) >= 8:
                    broad_windows.append(w_sents)
                if cur + window_len_s >= t_max:
                    break
                cur += step_s

            # Evenly subsample if a 24h stream has >36 windows so we stay fast & focused
            if len(broad_windows) > 36:
                stride = len(broad_windows) / 36.0
                broad_windows = [broad_windows[int(i * stride)] for i in range(36)]
            for bw in broad_windows:
                window_tasks.append((bw, ""))

        logger.info(
            "[Virality] Long VOD (%.1f min): scanning %d focused window(s) (%d audience-peak windows)...",
            span_s / 60.0,
            len(window_tasks),
            len(hype_peaks or []),
        )
        per_win_target = 0 if auto_mode else max(1, min(3, target_clips))

        def _scan_window(task_item: tuple[List[Dict[str, Any]], str]) -> List[Dict[str, Any]]:
            win_sents, signal_note = task_item
            txt = "\n".join(f"[{s['start']:.2f}s - {s['end']:.2f}s] {s['text']}" for s in win_sents)
            signal_hdr = f"AUDIENCE HYPE SIGNAL: {signal_note}\n\n" if signal_note else ""
            w_prompt = (
                f"{signal_hdr}TRANSCRIPT WITH EXACT SENTENCE TIMESTAMPS:\n{txt}\n\n"
                + (
                    "Identify EVERY genuine standalone viral or entertaining highlight moment (calibrated score >= 75/100; target 18-34s or 10-18s for self-contained instant fails, extending up to 45s whenever needed to include the full setup/context) in this window. "
                    "Return [] if this window is routine gameplay chatter, sub/donation reads, waiting screens, or lacks a clear setup + payoff. "
                    if auto_mode
                    else f"Identify up to {per_win_target} standalone viral clip segments (target 18-34s, extending up to 45s to preserve full setup/context) in this window. "
                )
                + "NEVER cut straight to the peak reaction without its setup - pick exact sentence start/end timestamps covering the complete premise through the payoff."
            )
            if user_focus:
                w_prompt += (
                    f"\nFocus specifically on moments related to: '{user_focus}'. "
                    "NOTE: ClippedAI automatically overlays any campaign watermark/logo and required hashtags during final rendering - "
                    "NEVER reject or penalize raw source footage for missing a watermark, logo, or hashtag."
                )
            res = _call_gemini_llm(
                w_prompt,
                num_clips=per_win_target,
                model_override="gemini-3.8-flash",
                thinking_level="MEDIUM",
            )
            if res is None:
                res = _call_groq_llm(w_prompt, num_clips=max(2, per_win_target or 3)) or []
            if signal_note and res:
                for r in res:
                    r["audience_signal"] = signal_note
            return res

        collected: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_scan_window, wt) for wt in window_tasks]
            for fut in as_completed(futs):
                try:
                    collected.extend(fut.result() or [])
                except Exception as exc:
                    logger.warning("[Virality] Window scan failed: %s", exc)
        raw_clips = collected

    if raw_clips is None:
        formatted_lines = [
            f"[{s['start']:.2f}s - {s['end']:.2f}s] {s['text']}"
            for s in sentences
        ]
        transcript_text = "\n".join(formatted_lines)

        if auto_mode:
            prompt = (
                f"TRANSCRIPT WITH EXACT SENTENCE TIMESTAMPS:\n{transcript_text}\n\n"
                "Identify EVERY genuine standalone viral or entertaining highlight moment (calibrated score >= 75/100; target 18-34s or 10-18s for self-contained instant fails, extending up to 45s whenever needed to include the full setup/context). "
                "NEVER cut straight to a peak reaction without its setup! Do not pad with weak moments, sub/donation reads, or generic chatter. Choose exact sentence start/end timestamps covering the complete premise through the payoff."
            )
        else:
            clip_word = "segment" if target_clips == 1 else "segments"
            prompt = (
                f"TRANSCRIPT WITH EXACT SENTENCE TIMESTAMPS:\n{transcript_text}\n\n"
                f"Identify {target_clips} standalone viral clip {clip_word} (target 18-34s or 10-18s for self-contained instant fails, extending up to 45s whenever needed to preserve full setup/context). "
                "NEVER cut straight to a peak reaction without its setup! Choose exact sentence start/end timestamps covering the complete premise through the payoff."
            )
        if user_focus:
            prompt += (
                f"\nFocus specifically on moments related to: '{user_focus}'. "
                "NOTE: ClippedAI automatically overlays any campaign watermark/logo and required hashtags during final rendering - "
                "NEVER reject or penalize raw source footage for missing a watermark, logo, or hashtag."
            )

        raw_clips = _call_gemini_llm(prompt, num_clips=0 if auto_mode else target_clips)
        if not raw_clips:
            raw_clips = _call_groq_llm(prompt, num_clips=6 if auto_mode else target_clips)
        if not raw_clips:
            raw_clips = _call_openrouter_llm(prompt, num_clips=6 if auto_mode else target_clips)
        if not raw_clips:
            logger.info("Using heuristic viral selection engine...")
            raw_clips = _heuristic_clip_selection(words, target_count=6 if auto_mode else target_clips, user_focus=user_focus)

    # Snap boundaries strictly to natural sentence boundaries (12-38s max) + deduplicate overlapping windows
    validated_clips: List[Dict[str, Any]] = []
    min_auto_score = 75
    for raw in raw_clips:
        start_s = float(raw.get("start_time", 0.0))
        end_s = float(raw.get("end_time", start_s + 24.0))
        raw_score = int(raw.get("virality_score", 84))
        if 1 <= raw_score <= 10:
            raw_score *= 10
        raw_score = max(1, min(100, raw_score))
        # Audience-verified chat/heatmap spikes get a small calibration boost
        if raw.get("audience_signal"):
            raw_score = min(100, raw_score + 4)
        if auto_mode and raw_score < min_auto_score:
            continue

        snapped = snap_to_natural_boundaries(
            start_s,
            end_s,
            words,
            total_duration=total_duration,
            video_path=video_path,
            min_dur=8.0,
            max_dur=48.0,
        )
        dur = snapped["end"] - snapped["start"]
        if dur < 7.0:
            continue

        validated_clips.append({
            "title": raw.get("title", "Viral Moment"),
            "start_time": snapped["start"],
            "end_time": snapped["end"],
            "duration": round(dur, 2),
            "virality_score": raw_score,
            "hook_type": raw.get("hook_type", "curiosity_gap"),
            "hook_rationale": raw.get("hook_rationale", "High emotional momentum and strong viewer hook."),
            "audience_signal": raw.get("audience_signal"),
        })

    # Sort by virality score descending and deduplicate overlapping clips (>40% overlap)
    validated_clips.sort(key=lambda x: x["virality_score"], reverse=True)
    deduped: List[Dict[str, Any]] = []
    for cand in validated_clips:
        c_s, c_e = cand["start_time"], cand["end_time"]
        c_dur = max(1.0, c_e - c_s)
        overlaps = any(
            max(0.0, min(c_e, kept["end_time"]) - max(c_s, kept["start_time"])) / min(c_dur, max(1.0, kept["end_time"] - kept["start_time"])) > 0.4
            for kept in deduped
        )
        if not overlaps:
            deduped.append(cand)
            if len(deduped) >= target_clips:
                break

    selected = deduped

    # Save to disk cache (preserving count-scoped cache_file computed above)
    if cache_file and selected:
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(selected, f, indent=2)
        except OSError:
            pass

    return selected


def _compute_sentence_audio_tags(video_path: str, sentences: List[Dict[str, Any]]) -> List[str]:
    """Computes per-sentence audio RMS energy (dB) from the slice MP4 to flag screams/laughs/peaks."""
    if not video_path or not os.path.exists(video_path) or not sentences:
        return ["" for _ in sentences]
    try:
        raw_pcm = subprocess.check_output(
            [
                "ffmpeg", "-v", "error",
                "-i", video_path,
                "-vn", "-ac", "1", "-ar", "8000",
                "-f", "s16le", "pipe:1",
            ],
            timeout=10,
        )
        samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size < 1600:
            return ["" for _ in sentences]

        # Global reference dB over 200ms frames
        win = 1600
        n_w = samples.size // win
        if n_w < 2:
            return ["" for _ in sentences]
        rms_all = np.sqrt(np.mean(samples[: n_w * win].reshape(n_w, win) ** 2, axis=1)) + 1e-7
        db_all = 20.0 * np.log10(rms_all)
        med_db = float(np.median(db_all))

        tags: List[str] = []
        for s in sentences:
            i0 = max(0, int(float(s["start"]) * 8000))
            i1 = min(samples.size, max(i0 + 400, int(float(s["end"]) * 8000)))
            seg = samples[i0:i1]
            seg_db = float(20.0 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-7))
            delta = seg_db - med_db
            if delta >= 6.0 and seg_db >= -20.0:
                tags.append(f" | {seg_db:.0f}dB PEAK/SCREAM")
            elif delta >= 3.0 and seg_db >= -24.0:
                tags.append(f" | {seg_db:.0f}dB HIGH")
            elif seg_db <= -36.0:
                tags.append(f" | {seg_db:.0f}dB QUIET")
            else:
                tags.append("")
        return tags
    except Exception:
        return ["" for _ in sentences]


def _build_slice_contact_sheet(video_path: str, duration_s: float) -> Optional[bytes]:
    """Samples 4 evenly spaced keyframes from a clip slice and stitches a compact JPEG contact sheet."""
    try:
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        frames = []
        dur = max(2.0, float(duration_s))
        for frac in (0.15, 0.38, 0.62, 0.85):
            cap.set(cv2.CAP_PROP_POS_MSEC, dur * frac * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                tw = 320
                th = max(120, int(round(h * (tw / max(1, w)))))
                frames.append(cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA))
        cap.release()
        if not frames:
            return None
        min_h = min(f.shape[0] for f in frames)
        norm = [f[:min_h, :] for f in frames]
        sheet = cv2.hconcat(norm)
        ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def refine_and_judge_clip_slice(
    video_path: str,
    slice_words: List[Dict[str, Any]],
    candidate: Dict[str, Any],
    slice_duration: float,
    user_focus: Optional[str] = None,
    allow_reject: bool = True,
) -> Dict[str, Any]:
    """
    Stage-2 Multimodal Viral Judge + Surgical Editor Cut.
    Uses clean AssemblyAI word timestamps + real audio loudness peaks + 4-frame contact sheet
    to reject boring/unusable candidates and trim winning clips strictly to 14-35s (sweet spot 18-28s).
    """
    sentences = _group_into_sentences(slice_words)
    if not sentences:
        return {
            "keep": not allow_reject,
            "start": 0.0,
            "end": min(slice_duration, 28.0),
            "virality_score": int(candidate.get("virality_score", 70)),
            "title": candidate.get("title", "Highlight"),
            "hook_type": candidate.get("hook_type", "highlight"),
            "hook_rationale": candidate.get("hook_rationale", ""),
            "reject_reason": "No clear speech in slice",
        }

    audio_tags = _compute_sentence_audio_tags(video_path, sentences)
    annotated = "\n".join(
        f"[{s['start']:.2f}s - {s['end']:.2f}s{tag}] {s['text']}"
        for s, tag in zip(sentences, audio_tags)
    )
    contact_sheet = _build_slice_contact_sheet(video_path, slice_duration)
    audience_note = candidate.get("audience_signal") or ""

    system_prompt = (
        "You are a ruthless short-form viral video judge and precision editor for TikTok, Shorts, and Reels. "
        "You are inspecting a candidate clip slice with its exact AssemblyAI transcript, real audio energy peaks (dB), "
        "and a 4-frame visual contact sheet (sampled at 15%, 38%, 62%, 85% of the slice).\n"
        "CALIBRATED SCORE ANCHORS:\n"
        "- 0-49: boring routine gameplay narration, static straight-line driving, pause/map/loading/menu screen, or dead air.\n"
        "- 50-69: sub/donation/TTS readouts, copyrighted car-radio singalong, incoherent screaming with no story, or needs outside context.\n"
        "- 70-74: borderline moment with weak setup or flat payoff.\n"
        "- 75-87: strong standalone viral/entertaining clip with complete setup context + clear payoff.\n"
        "- 88-100: top-1% viral chaos, absurd NPC AI, jump scare, insane ragdoll/glitch, or hilarious reaction.\n"
        "VISUAL CONTACT-SHEET CHECKLIST (inspect all 4 frames):\n"
        "- Set keep=false if frames show pause/map/loading/menu/BRB screens, nudity/strip-club content, or static boring gameplay with no visible action or reaction.\n"
        "- Avoid opening the first 7s on graphic unfunny gunfights (hurts YouTube monetization).\n"
        "CONTEXT-FIRST RETENTION CUT (if keep=true):\n"
        "- NEVER cut straight to the peak scream/crash without the setup that makes it funny or shocking! A cold viewer MUST understand the full context.\n"
        "- Target 18-34s (or 10-18s only when a visual fail/jump scare truly needs minimal setup), and freely extend up to 45s whenever extra seconds are needed to preserve the complete setup.\n"
        "- Trim only unrelated earlier chatter or dead air before the setup begins, and end cleanly 1-2s after the payoff/reaction settles."
    )
    prompt = (
        f"CANDIDATE TITLE: {candidate.get('title', 'Highlight')}\n"
        f"SLICE DURATION: {slice_duration:.2f}s\n"
        + (f"AUDIENCE SIGNAL: {audience_note}\n" if audience_note else "")
        + (
            f"USER FOCUS: {user_focus}\n"
            "POST-PROCESSING NOTE: ClippedAI automatically overlays any configured campaign watermark/logo and required hashtags during export. "
            "NEVER reject or lower virality_score for raw footage missing a watermark, logo, or hashtag.\n"
            if user_focus
            else ""
        )
        + f"\nEXACT ASSEMBLYAI TRANSCRIPT WITH AUDIO ENERGY:\n{annotated}\n\n"
        "First inspect the visual contact sheet and identify moment_type, opening_hook, payoff_beat, and visual_check. "
        "Then decide keep (true/false), assign an honest calibrated virality_score (0-100), and pick start_time/end_time "
        "on complete sentence boundaries that capture the FULL setup context through the payoff (target 18-34s, or 10-18s for self-contained quick fails, extending up to 45s if needed for full setup)."
    )
    schema = {
        "type": "OBJECT",
        "properties": {
            "moment_type": {"type": "STRING"},
            "visual_check": {"type": "STRING"},
            "opening_hook": {"type": "STRING"},
            "payoff_beat": {"type": "STRING"},
            "hook_rationale": {"type": "STRING"},
            "reject_reason": {"type": "STRING"},
            "keep": {"type": "BOOLEAN"},
            "virality_score": {"type": "INTEGER"},
            "start_time": {"type": "NUMBER"},
            "end_time": {"type": "NUMBER"},
            "title": {"type": "STRING"},
            "hook_type": {"type": "STRING"},
        },
        "required": [
            "moment_type",
            "visual_check",
            "opening_hook",
            "payoff_beat",
            "hook_rationale",
            "keep",
            "virality_score",
            "start_time",
            "end_time",
            "title",
            "hook_type",
        ],
    }

    verdict: Optional[Dict[str, Any]] = None
    try:
        from src.vertex_llm import generate_vertex_json

        verdict = generate_vertex_json(
            prompt,
            system_instruction=system_prompt,
            response_schema=schema,
            temperature=0.2,
            thinking_level="MEDIUM",
            image_bytes=contact_sheet,
            tag="Stage2Judge",
        )
    except Exception as exc:
        logger.warning("[Stage2Judge] Vertex call failed: %s", exc)

    if verdict is None:
        # Fallback to direct snap around the middle of the slice
        fallback_start = max(0.0, min(8.0, slice_duration * 0.15))
        fallback_end = min(slice_duration, fallback_start + 26.0)
        snapped = snap_to_natural_boundaries(
            fallback_start,
            fallback_end,
            slice_words,
            total_duration=slice_duration,
            video_path=video_path,
            min_dur=12.0,
            max_dur=36.0,
        )
        return {
            "keep": True,
            "start": snapped["start"],
            "end": snapped["end"],
            "virality_score": int(candidate.get("virality_score", 80)),
            "title": candidate.get("title", "Highlight"),
            "hook_type": candidate.get("hook_type", "highlight"),
            "hook_rationale": candidate.get("hook_rationale", ""),
            "reject_reason": "",
        }

    score = max(1, min(100, int(verdict.get("virality_score") or candidate.get("virality_score", 75))))
    keep = bool(verdict.get("keep", True)) and (score >= 75 or not allow_reject)
    raw_s = max(0.0, min(slice_duration - 5.0, float(verdict.get("start_time") or 0.0)))
    raw_e = max(raw_s + 7.0, min(slice_duration, float(verdict.get("end_time") or min(slice_duration, raw_s + 24.0))))

    snapped = snap_to_natural_boundaries(
        raw_s,
        raw_e,
        slice_words,
        total_duration=slice_duration,
        video_path=video_path,
        min_dur=8.0,
        max_dur=48.0,
    )
    return {
        "keep": keep,
        "start": snapped["start"],
        "end": snapped["end"],
        "virality_score": score,
        "title": str(verdict.get("title") or candidate.get("title") or "Viral Moment").strip(),
        "hook_type": str(verdict.get("hook_type") or candidate.get("hook_type") or "highlight").strip(),
        "hook_rationale": str(verdict.get("hook_rationale") or candidate.get("hook_rationale") or "").strip(),
        "reject_reason": str(verdict.get("reject_reason") or "").strip(),
    }
