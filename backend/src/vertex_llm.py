"""
Centralized Vertex AI (Gemini 4 Hydrogen) client & JSON helper for ClippedAI.

Uses Google's unified `google-genai` SDK with Vertex AI Application Default Credentials
when `USE_VERTEX_AI=true` and `GCP_PROJECT_ID` are set in `backend/.env`.
All callers automatically fall back to Groq / AI Studio / heuristics if Vertex AI is
disabled or temporarily unavailable.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Dict, Optional, Tuple

from config import get_logger

logger = get_logger(__name__)

_CLIENT_LOCK = threading.Lock()
_CACHED_KEY: Optional[Tuple[str, str]] = None
_CACHED_CLIENT: Any = None


def is_vertex_enabled() -> bool:
    flag = os.getenv("USE_VERTEX_AI", "").strip().lower()
    project = os.getenv("GCP_PROJECT_ID", "").strip()
    return flag in ("1", "true", "yes", "on") and bool(project)


def get_vertex_config() -> Tuple[str, str, str]:
    project = os.getenv("GCP_PROJECT_ID", "").strip()
    location = os.getenv("GCP_LOCATION", "global").strip() or "global"
    model = os.getenv("VERTEX_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    return project, location, model


def _get_vertex_client():
    global _CACHED_KEY, _CACHED_CLIENT
    project, location, _ = get_vertex_config()
    if not project:
        return None
    cache_key = (project, location)
    with _CLIENT_LOCK:
        if _CACHED_CLIENT is not None and _CACHED_KEY == cache_key:
            return _CACHED_CLIENT
        from google import genai
        from google.genai import types

        _CACHED_CLIENT = genai.Client(
            vertexai=True,
            project=project,
            location=location,
            http_options=types.HttpOptions(timeout=90_000),
        )
        _CACHED_KEY = cache_key
        return _CACHED_CLIENT


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def generate_vertex_json(
    prompt: str,
    *,
    model: Optional[str] = None,
    system_instruction: Optional[str] = None,
    response_schema: Optional[Dict[str, Any]] = None,
    temperature: float = 0.4,
    thinking_level: str = "LOW",
    image_bytes: Optional[bytes] = None,
    image_mime_type: str = "image/jpeg",
    tag: str = "Vertex",
) -> Optional[Dict[str, Any]]:
    """
    Calls Vertex AI (`gemini-4-hydrogen` by default, or an explicit lighter model override)
    and returns a parsed JSON dict, or None if Vertex AI is disabled or the call fails.
    """
    if not is_vertex_enabled():
        return None

    try:
        from google.genai import types

        client = _get_vertex_client()
        if client is None:
            return None

        _, _, default_model = get_vertex_config()
        resolved_model = (model or "").strip() or default_model

        contents: Any = prompt
        if image_bytes:
            contents = [
                prompt,
                types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type),
            ]

        cfg_kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "response_mime_type": "application/json",
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if response_schema:
            cfg_kwargs["response_schema"] = response_schema
        if thinking_level:
            try:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=thinking_level.upper()
                )
            except Exception:
                pass

        t0 = time.time()
        resp = client.models.generate_content(
            model=resolved_model,
            contents=contents,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        elapsed = time.time() - t0

        parsed = _extract_json_object(getattr(resp, "text", "") or "")
        if parsed is not None:
            logger.info("[%s] Vertex AI (%s, thinking=%s) succeeded in %.2fs", tag, resolved_model, thinking_level, elapsed)
            return parsed

        logger.warning("[%s] Vertex AI (%s) returned non-JSON response", tag, resolved_model)
        return None
    except Exception as exc:
        logger.warning("[%s] Vertex AI call failed: %s", tag, exc)
        return None
