import os
import time
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from config import get_logger, get_assemblyai_key, STORAGE_DIR
from src.downloader import extract_audio

logger = get_logger(__name__)

ASSEMBLYAI_UPLOAD_URL = "https://api.assemblyai.com/v2/upload"
ASSEMBLYAI_TRANSCRIPT_URL = "https://api.assemblyai.com/v2/transcript"
TRANSCRIPTS_CACHE_DIR = STORAGE_DIR / "transcripts"
TRANSCRIPTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _compute_file_sha256(file_path: str) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def transcribe_video(
    video_path: str,
    use_cache: bool = True,
    source_fingerprint: Optional[str] = None,
    on_progress: Optional[callable] = None,
) -> Dict[str, Any]:
    """
    Transcribes video speech using AssemblyAI Universal-2 with speaker diarization.
    Returns word-level timestamps and speaker IDs. Caches results deterministically.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # 1. Fast check: source_fingerprint cache
    if use_cache and source_fingerprint:
        fingerprint_cache = TRANSCRIPTS_CACHE_DIR / f"{source_fingerprint}.json"
        if fingerprint_cache.exists():
            logger.info("Loaded transcript from fingerprint cache: %s", fingerprint_cache.name)
            with open(fingerprint_cache, "r", encoding="utf-8") as f:
                data = json.load(f)
                if on_progress:
                    on_progress("transcription_complete", "Transcription loaded from cache.")
                return data

    # Extract lightweight audio to minimize upload bandwidth
    if on_progress:
        on_progress("extracting_audio", "Extracting speech audio track...")

    audio_path = extract_audio(video_path, cache_key=source_fingerprint)
    file_hash = _compute_file_sha256(audio_path)
    cache_file = TRANSCRIPTS_CACHE_DIR / f"{file_hash}.json"

    if use_cache and cache_file.exists():
        logger.info("Loaded transcript from cache: %s", cache_file.name)
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            if source_fingerprint:
                # also create the fingerprint symlink/file for even faster future hits
                try:
                    with open(TRANSCRIPTS_CACHE_DIR / f"{source_fingerprint}.json", "w", encoding="utf-8") as ff:
                        json.dump(data, ff)
                except OSError:
                    pass
            if on_progress:
                on_progress("transcription_complete", "Transcription loaded from cache.")
            return data

    api_key = get_assemblyai_key()
    headers = {"authorization": api_key}

    if on_progress:
        on_progress("uploading_audio", "Uploading audio to speech engine...")

    logger.info("Uploading audio payload (%s) to AssemblyAI...", audio_path)
    with open(audio_path, "rb") as f:
        upload_res = requests.post(
            ASSEMBLYAI_UPLOAD_URL,
            headers=headers,
            data=f,
            timeout=300,
        )

    if upload_res.status_code != 200:
        raise RuntimeError(f"AssemblyAI upload failed: {upload_res.status_code} - {upload_res.text}")

    upload_url = upload_res.json()["upload_url"]

    # Submit transcription request
    payload = {
        "audio_url": upload_url,
        "speech_models": ["universal-2"],
        "speaker_labels": True,
        "punctuate": True,
        "format_text": True,
    }

    if on_progress:
        on_progress("transcribing", "Transcribing speech with speaker diarization...")

    logger.info("Initiating transcription job...")
    start_res = requests.post(
        ASSEMBLYAI_TRANSCRIPT_URL,
        headers=headers,
        json=payload,
        timeout=30,
    )

    if start_res.status_code != 200:
        raise RuntimeError(f"AssemblyAI start failed: {start_res.status_code} - {start_res.text}")

    transcript_id = start_res.json()["id"]
    poll_url = f"{ASSEMBLYAI_TRANSCRIPT_URL}/{transcript_id}"

    # Poll for completion with exponential backoff
    poll_interval = 1.5
    max_poll_interval = 6.0
    max_attempts = 120  # ~8-10 minutes maximum

    for attempt in range(max_attempts):
        time.sleep(poll_interval)
        poll_res = requests.get(poll_url, headers=headers, timeout=30)
        
        if poll_res.status_code != 200:
            logger.warning("Poll returned status %d, retrying...", poll_res.status_code)
            continue

        res_data = poll_res.json()
        status = res_data.get("status")

        if status == "completed":
            raw_words = res_data.get("words", [])
            utterances = res_data.get("utterances", [])
            full_text = res_data.get("text", "")

            # Format words uniformly: start and end in milliseconds
            words: List[Dict[str, Any]] = []
            for w in raw_words:
                words.append({
                    "text": w["text"],
                    "start": int(w["start"]),
                    "end": int(w["end"]),
                    "confidence": round(float(w.get("confidence", 1.0)), 2),
                    "speaker": w.get("speaker", "A"),
                })

            result = {
                "transcript_id": transcript_id,
                "text": full_text,
                "words": words,
                "utterances": utterances,
                "word_count": len(words),
            }

            # Cache the result
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)

            if source_fingerprint:
                try:
                    with open(TRANSCRIPTS_CACHE_DIR / f"{source_fingerprint}.json", "w", encoding="utf-8") as ff:
                        json.dump(result, ff, indent=2)
                except OSError:
                    pass

            logger.info(
                "Transcription completed: %d words, cached to %s",
                len(words),
                cache_file.name,
            )

            if on_progress:
                on_progress("transcription_complete", f"Transcribed {len(words)} words successfully.")

            return result

        if status == "error":
            error_msg = res_data.get("error", "Unknown AssemblyAI error")
            raise RuntimeError(f"AssemblyAI transcription failed: {error_msg}")

        # Gradual backoff
        poll_interval = min(poll_interval * 1.3, max_poll_interval)

    raise TimeoutError(f"Transcription timed out after {max_attempts} polling attempts")


def transcribe_slice_assemblyai(
    video_path: str,
    speaker_labels: bool = False,
) -> List[Dict[str, Any]]:
    """
    Fast pre-recorded AssemblyAI Universal-2 transcription for a short downloaded clip slice.
    Produces frame-accurate millisecond word timestamps locked strictly to the MP4 slice's t=0,
    with full punctuation and zero keyframe drift. Falls back to Groq Whisper if AssemblyAI fails.
    """
    if not video_path or not os.path.exists(video_path):
        return []

    audio_path: Optional[str] = None
    try:
        api_key = get_assemblyai_key()
        headers = {"authorization": api_key}
        audio_path = extract_audio(video_path, cache_key=None)

        with open(audio_path, "rb") as f:
            upload_res = requests.post(
                ASSEMBLYAI_UPLOAD_URL,
                headers=headers,
                data=f,
                timeout=90,
            )
        if upload_res.status_code != 200:
            raise RuntimeError(f"AssemblyAI slice upload failed: {upload_res.status_code}")

        upload_url = upload_res.json()["upload_url"]
        payload = {
            "audio_url": upload_url,
            "speech_models": ["universal-2"],
            "speaker_labels": speaker_labels,
            "punctuate": True,
            "format_text": True,
        }
        start_res = requests.post(
            ASSEMBLYAI_TRANSCRIPT_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )
        if start_res.status_code != 200:
            raise RuntimeError(f"AssemblyAI slice start failed: {start_res.status_code}")

        transcript_id = start_res.json()["id"]
        poll_url = f"{ASSEMBLYAI_TRANSCRIPT_URL}/{transcript_id}"

        for _ in range(90):
            time.sleep(1.0)
            poll_res = requests.get(poll_url, headers=headers, timeout=20)
            if poll_res.status_code != 200:
                continue
            res_data = poll_res.json()
            status = res_data.get("status")
            if status == "completed":
                words: List[Dict[str, Any]] = []
                for w in res_data.get("words") or []:
                    words.append({
                        "text": w["text"],
                        "start": int(w["start"]),
                        "end": int(w["end"]),
                        "confidence": round(float(w.get("confidence", 1.0)), 2),
                        "speaker": w.get("speaker", "A"),
                    })
                logger.info(
                    "AssemblyAI slice transcription completed: %d words (%s)",
                    len(words),
                    Path(video_path).name,
                )
                return words
            if status == "error":
                raise RuntimeError(f"AssemblyAI slice error: {res_data.get('error')}")
        raise TimeoutError("AssemblyAI slice transcription timed out")
    except Exception as exc:
        logger.warning("AssemblyAI slice transcription failed (%s), falling back to Groq Whisper", exc)
        try:
            from src.live_watch import transcribe_short_clip_fast
            return transcribe_short_clip_fast(Path(video_path))
        except Exception as fallback_exc:
            logger.warning("Groq Whisper slice fallback also failed: %s", fallback_exc)
            return []
    finally:
        if audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except OSError:
                pass


def transcribe_exact_clip_audio(
    video_path: str,
    start_s: float,
    end_s: float,
) -> List[Dict[str, Any]]:
    """
    Extracts the exact `[start_s, end_s]` audio cut as uncompressed 16kHz mono PCM WAV
    using the identical hybrid seek + `aresample=async=1:first_pts=0` timeline as FFmpeg
    rendering (0ms encoder priming delay, zero long-file .ogg Opus drift) and transcribes
    word-level timestamps via AssemblyAI Universal-2 (falling back to Groq Whisper only if
    AssemblyAI is unavailable or fails). Returns words shifted to source timeline (`+ start_s * 1000`).
    """
    if not video_path or not os.path.exists(video_path):
        return []

    import subprocess
    import tempfile
    from config import get_groq_key
    from src.video_processing import build_hybrid_seek_input_args

    dur = max(0.5, float(end_s) - float(start_s))
    base_ms = float(start_s) * 1000.0

    with tempfile.TemporaryDirectory() as td:
        # Uncompressed 16kHz mono PCM WAV (0ms encoder priming delay, ~1.9MB/min)
        # using the identical hybrid seek + aresample=async=1:first_pts=0 timeline as rendering.
        wav_path = Path(td) / "clip_exact.wav"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            *build_hybrid_seek_input_args(video_path, float(start_s), dur),
            "-vn",
            "-af", "aresample=async=1:first_pts=0",
            "-ac", "1", "-ar", "16000",
            "-acodec", "pcm_s16le",
            str(wav_path),
        ]
        try:
            subprocess.run(cmd, check=True, timeout=20)
        except Exception as exc:
            logger.warning("Exact-cut WAV extraction failed (%s), keeping existing transcript", exc)
            return []

        # 1. Primary: AssemblyAI Universal-2 on exact PCM WAV (cleanest punctuation & zero silence-stuffing)
        try:
            aai_key = get_assemblyai_key()
        except Exception:
            aai_key = ""

        if aai_key:
            try:
                headers = {"authorization": aai_key}
                with open(wav_path, "rb") as fh:
                    up_res = requests.post(
                        ASSEMBLYAI_UPLOAD_URL,
                        headers=headers,
                        data=fh,
                        timeout=45,
                    )
                if up_res.status_code != 200:
                    raise RuntimeError(f"AssemblyAI upload returned {up_res.status_code}")
                upload_url = up_res.json()["upload_url"]

                start_res = requests.post(
                    ASSEMBLYAI_TRANSCRIPT_URL,
                    headers=headers,
                    json={
                        "audio_url": upload_url,
                        "speech_models": ["universal-2"],
                        "punctuate": True,
                        "format_text": True,
                    },
                    timeout=30,
                )
                if start_res.status_code != 200:
                    raise RuntimeError(f"AssemblyAI start returned {start_res.status_code}")
                transcript_id = start_res.json()["id"]
                poll_url = f"{ASSEMBLYAI_TRANSCRIPT_URL}/{transcript_id}"

                for _ in range(90):
                    time.sleep(0.5)
                    poll_res = requests.get(poll_url, headers=headers, timeout=20)
                    if poll_res.status_code != 200:
                        continue
                    res_data = poll_res.json()
                    status = res_data.get("status")
                    if status == "completed":
                        words: List[Dict[str, Any]] = []
                        for w in res_data.get("words") or []:
                            txt = str(w.get("text") or "").strip()
                            if not txt:
                                continue
                            ws = base_ms + float(w.get("start", 0.0))
                            we = base_ms + float(w.get("end", w.get("start", 0.0)))
                            words.append({
                                "text": txt,
                                "start": int(round(ws)),
                                "end": int(round(max(ws + 40.0, we))),
                                "confidence": round(float(w.get("confidence", 1.0)), 2),
                                "speaker": w.get("speaker") or "A",
                            })
                        if words:
                            logger.info(
                                "Exact-cut AssemblyAI sync: %d words locked to [%.2fs-%.2fs]",
                                len(words),
                                start_s,
                                end_s,
                            )
                        return words
                    if status == "error":
                        raise RuntimeError(f"AssemblyAI error: {res_data.get('error')}")
                raise TimeoutError("AssemblyAI exact-cut transcription timed out")
            except Exception as exc:
                logger.warning("Exact-cut AssemblyAI sync failed (%s), falling back to Groq Whisper", exc)

        # 2. Fallback: Groq Whisper (`whisper-large-v3-turbo`) if AssemblyAI is unavailable or failed
        groq_key = get_groq_key()
        if not groq_key:
            return []
        try:
            with open(wav_path, "rb") as fh:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    data={
                        "model": "whisper-large-v3-turbo",
                        "response_format": "verbose_json",
                        "timestamp_granularities[]": "word",
                        "temperature": "0",
                    },
                    files={"file": (wav_path.name, fh, "audio/wav")},
                    timeout=30,
                )
            if resp.status_code != 200:
                logger.warning("Exact clip Whisper fallback returned %d: %s", resp.status_code, resp.text[:160])
                return []
            payload = resp.json()
            words = []
            for w in payload.get("words") or []:
                txt = str(w.get("word") or w.get("text") or "").strip()
                if not txt:
                    continue
                ws = base_ms + float(w.get("start", 0.0)) * 1000.0
                we = base_ms + float(w.get("end", w.get("start", 0.0))) * 1000.0
                words.append({
                    "text": txt,
                    "start": int(round(ws)),
                    "end": int(round(max(ws + 40.0, we))),
                    "speaker": "A",
                })
            if words:
                logger.info("Exact-cut Whisper fallback sync: %d words locked to [%.2fs-%.2fs]", len(words), start_s, end_s)
            return words
        except Exception as exc:
            logger.warning("Exact-cut Whisper fallback skipped (%s), keeping existing transcript", exc)
            return []


def transcribe(video_path: str, _video_url: str = "", remote_cache=None) -> List[Dict[str, Any]]:
    """Compatibility wrapper matching Documents/clippedai transcribe signature returning words directly."""
    result = transcribe_video(video_path, use_cache=True)
    return result.get("words", [])
