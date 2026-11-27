"""
AssemblyAI v3 Universal-Streaming Real-Time Transcription client for Live Watch.

Pipes live stream audio (16kHz 16-bit mono PCM via FFmpeg) directly into
`wss://streaming.assemblyai.com/v3/ws?sample_rate=16000&format_turns=true`
so ClippedAI can detect verbal hooks, shock reactions, and topic matches in real time
while a stream is live.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional
from urllib.parse import urlencode

import websockets

from config import get_assemblyai_key, get_logger

logger = get_logger(__name__)

_SPEECH_HOOK_RE = re.compile(
    r"\b(?:no way|what the|are you serious|clip that|clip it|oh my god|bro what|hell no|"
    r"wait wait|hold on|what just happened|i'm dead|we're cooked|that's insane|that's crazy|"
    r"unbelievable|no shot|holy shit|wtf|ain't no way|let's go|yo yo yo)\b",
    re.IGNORECASE,
)


def score_live_speech_turn(text: str, user_focus: Optional[str] = None) -> float:
    """
    Returns a 0..100 verbal-hype score for a finalized live transcript turn.
    Rewards shock/reaction hooks, exclamation density, and user focus keyword hits.
    """
    clean = (text or "").strip()
    if len(clean) < 4:
        return 0.0

    score = 0.0
    hook_hits = _SPEECH_HOOK_RE.findall(clean)
    if hook_hits:
        score += min(68.0, 42.0 + (len(hook_hits) - 1) * 16.0)

    excl = clean.count("!")
    qmark = clean.count("?")
    if excl >= 1:
        score += min(24.0, excl * 12.0)
    if qmark >= 2:
        score += 12.0

    # Repeated urgent words (e.g. "WAIT WAIT WAIT", "NO NO NO", "BRO BRO")
    words = [re.sub(r"\W+", "", w.lower()) for w in clean.split()]
    words = [w for w in words if len(w) >= 2]
    if len(words) >= 3:
        for i in range(len(words) - 1):
            if words[i] == words[i + 1] and words[i] in (
                "no", "wait", "bro", "yo", "what", "stop", "oh", "run", "go", "whoa", "nah",
            ):
                score += 22.0
                break

    if user_focus:
        focus_tokens = [
            t for t in re.split(r"\W+", user_focus.lower()) if len(t) >= 4
        ]
        low = clean.lower()
        if any(tok in low for tok in focus_tokens):
            score += 40.0

    return round(min(100.0, score), 1)


class AssemblyAIRealtimeTranscriber:
    """
    Streams live 16kHz PCM audio from a live stream URL into AssemblyAI v3
    Universal-Streaming WebSocket in a background thread and delivers finalized
    speech turns + verbal hype scores to Live Watch in real time.
    """

    def __init__(
        self,
        stream_url: str,
        http_headers: Optional[Dict[str, str]] = None,
        user_focus: Optional[str] = None,
        on_turn: Optional[Callable[[str, float], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ):
        self.stream_url = stream_url
        self.http_headers = http_headers or {}
        self.user_focus = user_focus
        self.on_turn = on_turn
        self.on_status = on_status

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self._turns: Deque[Dict[str, Any]] = deque(maxlen=80)
        self._lock = threading.Lock()
        self.connected = False
        self.latest_transcript = ""

    def start(self) -> None:
        try:
            get_assemblyai_key()
        except Exception as exc:
            logger.info("[AssemblyAI-RT] Skipping real-time STT (no API key): %s", exc)
            return

        self._thread = threading.Thread(
            target=self._run_thread,
            daemon=True,
            name="assemblyai-rt-stt",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._ffmpeg_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.connected = False

    def get_recent_transcript(self, seconds: float = 60.0) -> str:
        cutoff = time.time() - seconds
        with self._lock:
            parts = [t["text"] for t in self._turns if t["ts"] >= cutoff]
        return " ".join(parts).strip()

    def update_stream(self, stream_url: str, http_headers: Optional[Dict[str, str]] = None) -> None:
        """Refreshes the live HLS URL/headers and restarts any stalled audio pipe."""
        if not stream_url:
            return
        self.stream_url = stream_url
        if http_headers is not None:
            self.http_headers = dict(http_headers)
        proc = self._ffmpeg_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def _spawn_audio_pipe(self) -> subprocess.Popen:
        cmd: List[str] = [
            "ffmpeg",
            "-v", "error",
            "-rw_timeout", "15000000",
            "-reconnect", "1",
            "-reconnect_streamed", "1",
            "-reconnect_delay_max", "5",
        ]
        if self.http_headers:
            hdr_str = "".join(f"{k}: {v}\r\n" for k, v in self.http_headers.items())
            cmd.extend(["-headers", hdr_str])
        cmd.extend([
            "-i", self.stream_url,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-f", "s16le",
            "pipe:1",
        ])
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=6400,
        )

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._stream_loop())
        except Exception as exc:
            logger.warning("[AssemblyAI-RT] Loop exited: %s", exc)
        finally:
            try:
                loop.close()
            except Exception:
                pass

    async def _stream_loop(self) -> None:
        api_key = get_assemblyai_key()
        params = urlencode({"sample_rate": 16000, "format_turns": "true"})
        ws_url = f"wss://streaming.assemblyai.com/v3/ws?{params}"
        headers = {"Authorization": api_key}

        while not self._stop_event.is_set():
            proc: Optional[subprocess.Popen] = None
            try:
                proc = self._spawn_audio_pipe()
                self._ffmpeg_proc = proc

                async with websockets.connect(
                    ws_url,
                    additional_headers=headers,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=2**20,
                ) as ws:
                    self.connected = True
                    if self.on_status:
                        self.on_status("AssemblyAI Real-Time STT connected (live speech hooks active)")

                    async def _send_audio() -> None:
                        loop = asyncio.get_running_loop()
                        chunk_bytes = 3200  # 100ms of 16kHz 16-bit mono PCM
                        assert proc is not None and proc.stdout is not None
                        while not self._stop_event.is_set():
                            try:
                                data = await asyncio.wait_for(
                                    loop.run_in_executor(None, proc.stdout.read, chunk_bytes),
                                    timeout=25.0,
                                )
                            except asyncio.TimeoutError:
                                logger.warning("[AssemblyAI-RT] Audio pipe stalled for 25s; reconnecting...")
                                if proc.poll() is None:
                                    try:
                                        proc.kill()
                                    except Exception:
                                        pass
                                break
                            if not data:
                                break
                            await ws.send(data)
                        try:
                            await ws.send(json.dumps({"type": "Terminate"}))
                        except Exception:
                            pass

                    async def _recv_turns() -> None:
                        async for raw in ws:
                            if self._stop_event.is_set():
                                break
                            try:
                                msg = json.loads(raw)
                            except Exception:
                                continue
                            mtype = msg.get("type")
                            if mtype == "Turn":
                                text = str(msg.get("transcript") or "").strip()
                                if not text:
                                    continue
                                is_final = bool(msg.get("end_of_turn"))
                                with self._lock:
                                    self.latest_transcript = text[-140:]
                                    if is_final:
                                        self._turns.append({"ts": time.time(), "text": text})
                                if is_final:
                                    hype = score_live_speech_turn(text, self.user_focus)
                                    if self.on_turn:
                                        self.on_turn(text, hype)

                    send_task = asyncio.create_task(_send_audio())
                    recv_task = asyncio.create_task(_recv_turns())
                    done, pending = await asyncio.wait(
                        {send_task, recv_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for t in pending:
                        t.cancel()
                    for t in done:
                        t.exception() if not t.cancelled() else None
            except Exception as exc:
                self.connected = False
                if not self._stop_event.is_set():
                    logger.warning("[AssemblyAI-RT] Reconnecting after error: %s", exc)
                    await asyncio.sleep(5.0)
            finally:
                self.connected = False
                if proc and proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
