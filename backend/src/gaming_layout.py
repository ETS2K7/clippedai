"""
Shot-Aware Hybrid Gaming / Facecam Split framing engine for ClippedAI.

Handles BOTH:
  - Raw livestreams (Twitch / YouTube Live) where the facecam stays fixed in one spot.
  - Edited YouTube gaming videos where the editor hides the facecam during cutscenes
    or zooms the facecam larger during reactions.

Per-shot adaptive layouts (1080x1920 vertical):
  - GAMING_SPLIT:  Exact pixel-snapped facecam on top (100% full facecam height,
                   zero vertical cropping) + clean gameplay window underneath.
  - FULL_GAMEPLAY: Full-screen 9:16 gameplay when the editor hides the facecam
                   (prevents empty sky/gameplay showing in the top panel).
  - SINGLE_FACE:   Centered 9:16 portrait crop on the streamer when the editor
                   zooms the facecam in large or goes full-screen reaction.

Facecam detection (2-stage hybrid):
  1. Stationary face anchor (S3FD on CPU / Haar fallback) -> filter frames strictly
     to the primary PiP cluster -> Temporal Median Edge Snap (local, free, 1-2px accurate).
  2. Gemini 2.5 Flash Vision fallback (with geometry validation + edge micro-refinement)
     for borderless / green-screen webcams.
  3. Offline proportional fallback if no API key is available.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np

from config import OUT_HEIGHT, OUT_WIDTH, get_gemini_key, get_logger
from src.video_processing import (
    build_hybrid_seek_input_args,
    get_encode_semaphore,
    get_hw_decode_args,
    get_video_encode_args,
    run_ffmpeg_with_hw_fallback,
)

logger = get_logger(__name__)

# Vertical split geometry bounds for 1080x1920 output
GAMING_TOP_H_MIN = 480
GAMING_TOP_H_MAX = 980   # Preserves full height up to ~51% of 1920px canvas
GAMING_TOP_H = 640
GAMING_BOTTOM_H = OUT_HEIGHT - GAMING_TOP_H
GAMING_SEAM_Y = GAMING_TOP_H

_S3FD_SINGLETON: Optional[Any] = None
_S3FD_LOAD_TRIED = False
_S3FD_LOCK = threading.Lock()


@dataclass
class FacecamDetectionResult:
    x1: int
    y1: int
    x2: int
    y2: int
    frame_w: int
    frame_h: int
    method: str
    confidence: float
    chat_side: str = "none"

    @property
    def width(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)

    def to_normalized(self) -> List[float]:
        return [
            round(self.x1 / max(1, self.frame_w), 4),
            round(self.y1 / max(1, self.frame_h), 4),
            round(self.x2 / max(1, self.frame_w), 4),
            round(self.y2 / max(1, self.frame_h), 4),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
            "frame_w": self.frame_w,
            "frame_h": self.frame_h,
            "normalized": self.to_normalized(),
            "method": self.method,
            "confidence": round(self.confidence, 3),
            "chat_side": self.chat_side,
        }


# ---------------------------------------------------------------------------
# Frame Sampling & Face Detection
# ---------------------------------------------------------------------------

def sample_video_frames(video_path: str, max_samples: int = 16) -> List[np.ndarray]:
    """Samples evenly spaced BGR frames across a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for facecam detection: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: List[np.ndarray] = []

    if total_frames > 1:
        count = min(max_samples, total_frames)
        start_f = int(total_frames * 0.03)
        end_f = max(start_f + 1, int(total_frames * 0.97))
        indices = np.linspace(start_f, end_f - 1, num=count, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append(frame)
    else:
        while len(frames) < max_samples:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frames.append(frame)

    cap.release()
    if not frames:
        raise RuntimeError(f"Video yielded no readable frames: {video_path}")
    return frames


def _get_s3fd_detector(tracker: Optional[Any] = None) -> Optional[Any]:
    """Returns S3FD face detector (CPU on Apple Silicon to avoid MPS NMS overflow)."""
    global _S3FD_SINGLETON, _S3FD_LOAD_TRIED
    if tracker is not None and getattr(tracker, "DET", None) is not None:
        return tracker.DET
    with _S3FD_LOCK:
        if _S3FD_SINGLETON is not None:
            return _S3FD_SINGLETON
        if _S3FD_LOAD_TRIED:
            return None
        _S3FD_LOAD_TRIED = True
        try:
            import sys
            import torch
            from config import BACKEND_DIR

            talknet_dir = BACKEND_DIR / "fast-asd" / "talknet"
            weights = talknet_dir / "model" / "faceDetector" / "s3fd" / "sfd_face.pth"
            if not weights.exists():
                return None
            if str(talknet_dir) not in sys.path:
                sys.path.insert(0, str(talknet_dir))
            prev_cwd = os.getcwd()
            try:
                os.chdir(str(talknet_dir))
                from model.faceDetector.s3fd import S3FD  # noqa: PLC0415

                device = (
                    "cuda"
                    if torch.cuda.is_available()
                    else (
                        "mps"
                        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                        else "cpu"
                    )
                )
                _S3FD_SINGLETON = S3FD(device=device)
                logger.info("[GamingSplit] Loaded local S3FD face detector on %s", device)
                return _S3FD_SINGLETON
            finally:
                os.chdir(prev_cwd)
        except Exception as exc:
            logger.warning("[GamingSplit] Could not load S3FD (%s); using OpenCV Haar", exc)
            return None


def _detect_faces_s3fd(
    frame_bgr: np.ndarray,
    det: Any,
    scale: float = 0.38,
) -> List[Tuple[float, float, float, float, float]]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with _S3FD_LOCK:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            bboxes = det.detect_faces(rgb, conf_th=0.60, scales=[scale])
    results = []
    for box in bboxes:
        x1, y1, x2, y2, score = float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(box[4])
        if (x2 - x1) >= 20 and (y2 - y1) >= 20:
            results.append((x1, y1, x2, y2, score))
    return results


def _detect_faces_haar(frame_bgr: np.ndarray) -> List[Tuple[float, float, float, float, float]]:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(28, 28))
    return [(float(x), float(y), float(x + w), float(y + h), 0.75) for (x, y, w, h) in faces]


def _detect_faces_on_frame(
    frame_bgr: np.ndarray,
    s3fd_det: Optional[Any],
    scale: float = 0.38,
) -> List[Tuple[float, float, float, float, float]]:
    if s3fd_det is not None:
        try:
            return _detect_faces_s3fd(frame_bgr, s3fd_det, scale=scale)
        except Exception:
            return _detect_faces_haar(frame_bgr)
    return _detect_faces_haar(frame_bgr)


def _find_stationary_face_cluster(
    frames: List[np.ndarray],
    tracker: Optional[Any] = None,
) -> Optional[Tuple[float, float, float, float, float, List[int]]]:
    """
    Finds the most persistent, spatially stationary PiP face cluster across sampled frames.
    Returns (fx1, fy1, fx2, fy2, persistence_ratio, matching_frame_indices) or None.
    """
    h, w = frames[0].shape[:2]
    all_dets: List[Tuple[int, float, float, float, float, float]] = []
    s3fd_det = _get_s3fd_detector(tracker)

    for f_idx, frame in enumerate(frames):
        for (x1, y1, x2, y2, score) in _detect_faces_on_frame(frame, s3fd_det):
            all_dets.append((f_idx, x1, y1, x2, y2, score))

    if not all_dets:
        return None

    # Cluster by normalized (cx, cy) AND similar face width (so zoomed reactions form a separate cluster!)
    clusters: List[List[Tuple[int, float, float, float, float, float]]] = []
    for det in all_dets:
        _, x1, y1, x2, y2, _ = det
        cx, cy = ((x1 + x2) / 2.0) / w, ((y1 + y2) / 2.0) / h
        fw_norm = (x2 - x1) / float(w)
        placed = False
        for cl in clusters:
            c_cx = float(np.mean([((d[1] + d[3]) / 2.0) / w for d in cl]))
            c_cy = float(np.mean([((d[2] + d[4]) / 2.0) / h for d in cl]))
            c_fw = float(np.mean([(d[3] - d[1]) / float(w) for d in cl]))
            if abs(cx - c_cx) <= 0.065 and abs(cy - c_cy) <= 0.065 and 0.65 <= (fw_norm / max(1e-4, c_fw)) <= 1.55:
                cl.append(det)
                placed = True
                break
        if not placed:
            clusters.append([det])

    best_score = -1.0
    best_result = None
    n_frames = max(1, len(frames))

    for cl in clusters:
        frame_ids = sorted({d[0] for d in cl})
        persistence = len(frame_ids) / float(n_frames)
        cxs = np.array([((d[1] + d[3]) / 2.0) / w for d in cl])
        cys = np.array([((d[2] + d[4]) / 2.0) / h for d in cl])
        spatial_std = float(np.std(cxs) + np.std(cys))
        mean_cx = float(np.mean(cxs))
        mean_cy = float(np.mean(cys))

        is_peripheral = (mean_cx < 0.34 or mean_cx > 0.66 or mean_cy < 0.32 or mean_cy > 0.68)
        peripheral_bonus = 1.35 if is_peripheral else 1.0

        med_fw = float(np.median([d[3] - d[1] for d in cl])) / w
        size_factor = 1.0 if med_fw <= 0.14 else (0.55 if med_fw <= 0.22 else 0.25)

        rank_score = persistence * (1.0 / (1.0 + 14.0 * spatial_std)) * peripheral_bonus * size_factor
        if rank_score > best_score:
            best_score = rank_score
            fx1 = float(np.median([d[1] for d in cl]))
            fy1 = float(np.median([d[2] for d in cl]))
            fx2 = float(np.median([d[3] for d in cl]))
            fy2 = float(np.median([d[4] for d in cl]))
            best_result = (fx1, fy1, fx2, fy2, persistence, frame_ids)

    return best_result


# ---------------------------------------------------------------------------
# Temporal Median Edge Snap
# ---------------------------------------------------------------------------

def _compute_temporal_edge_maps(frames: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    gx_stack = []
    gy_stack = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gx_stack.append(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)))
        gy_stack.append(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)))

    if len(gx_stack) == 1:
        return gx_stack[0], gy_stack[0]
    return np.median(np.stack(gx_stack, axis=0), axis=0), np.median(np.stack(gy_stack, axis=0), axis=0)


def _pick_strong_border(
    profile: np.ndarray,
    start: int,
    end: int,
    prefer_nearest: Optional[str] = None,
) -> Tuple[int, float]:
    """
    Finds the strongest border index in `profile[start:end]`.
    When `prefer_nearest` is `"start"` (scanning outward right/down from face) or
    `"end"` (scanning outward left/up from face), prefers the closest strong local
    border (`>= 40%` of window peak, `>= 22.0` gradient, `>= 5x` baseline) so a
    brighter static game menu/HUD line farther away never overrides the real webcam edge.
    """
    start = max(0, start)
    end = min(len(profile), end)
    if end <= start + 2:
        return start, 0.0
    window = profile[start:end]
    peak_rel = int(np.argmax(window))
    peak_val = float(window[peak_rel])
    baseline = float(np.median(window)) + 1e-3
    peak_ratio = peak_val / baseline

    if prefer_nearest in ("start", "end") and peak_val >= 22.0 and peak_ratio >= 5.0:
        thresh = max(22.0, baseline * 5.0, peak_val * 0.40)
        n = len(window)
        strong_peaks: List[int] = []
        i = 0
        while i < n:
            if window[i] >= thresh:
                # Find the local peak within this contiguous cluster (within 8px)
                j = i
                best_k = i
                while j < n and (window[j] >= thresh * 0.7 or (j - i) < 4):
                    if window[j] > window[best_k]:
                        best_k = j
                    j += 1
                    if j < n and window[j] < thresh * 0.5:
                        break
                strong_peaks.append(best_k)
                i = max(j, best_k + 6)
            else:
                i += 1
        if strong_peaks:
            chosen = strong_peaks[0] if prefer_nearest == "start" else strong_peaks[-1]
            return start + chosen, float(window[chosen]) / baseline

    return start + peak_rel, peak_ratio


def _is_box_valid_for_face(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    face_box: Optional[Tuple[float, float, float, float]],
    frame_w: int,
    frame_h: int,
) -> bool:
    """
    Validates that a candidate facecam box has plausible dimensions AND genuinely
    contains & centers the detected streamer face (rejecting menu-bloated boxes
    where the face sits in a tiny corner, or hallucinated vision boxes that miss the face).
    """
    bw = x2 - x1
    bh = y2 - y1
    if bw < 24 or bh < 24:
        return False
    w_ratio = bw / float(max(1, frame_w))
    h_ratio = bh / float(max(1, frame_h))
    aspect = bw / float(max(1, bh))
    if not (0.09 <= w_ratio <= 0.48 and 0.12 <= h_ratio <= 0.58 and 0.55 <= aspect <= 2.35):
        return False
    if face_box is None:
        return True

    fx1, fy1, fx2, fy2 = face_box
    fw = max(16.0, fx2 - fx1)
    fh = max(16.0, fy2 - fy1)
    fcx = (fx1 + fx2) / 2.0
    fcy = (fy1 + fy2) / 2.0

    # At least 80% of the detected face area must lie inside the webcam box
    ix1, iy1 = max(float(x1), fx1), max(float(y1), fy1)
    ix2, iy2 = min(float(x2), fx2), min(float(y2), fy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter / max(1.0, fw * fh) < 0.80:
        return False

    rel_x = (fcx - x1) / float(bw)
    rel_y = (fcy - y1) / float(bh)
    if not (0.24 <= rel_x <= 0.76 and 0.22 <= rel_y <= 0.72):
        return False

    # Reject wildly oversized boxes (e.g. webcam + adjacent GTA 6 garage menu / minimap)
    if bw > fw * 5.2 or bh > fh * 3.4:
        return False
    return True


def _snap_webcam_edges(
    med_gx: np.ndarray,
    med_gy: np.ndarray,
    face_box: Tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
    is_multi_frame: bool,
) -> Optional[FacecamDetectionResult]:
    """
    Scans outward from the locked streamer face box on temporal median edge maps
    (computed strictly over frames where the primary PiP webcam is visible) using
    continuous straight-line statistics (`0.5 * p25 + 0.5 * median`, NOT `mean`) so
    isolated bright icons/headphones/green-screen outlines never create false borders,
    and prefers the nearest strong webcam border over distant static game menus.
    """
    fx1, fy1, fx2, fy2 = face_box
    fw = max(16.0, fx2 - fx1)
    fh = max(16.0, fy2 - fy1)
    face_cx = (fx1 + fx2) / 2.0

    def _straight_profile(strip: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p25 = np.percentile(strip, 25, axis=axis)
        med = np.median(strip, axis=axis)
        return 0.5 * p25 + 0.5 * med, p25, med

    # 1. Estimate top/bottom horizontal borders over a centered band around the face
    init_x1 = max(0, int(fx1 - 0.5 * fw))
    init_x2 = min(frame_w, int(fx2 + 0.5 * fw))
    horiz_init, horiz_p25, horiz_med = _straight_profile(med_gy[:, init_x1:init_x2], axis=1)

    top_search_start = max(0, int(fy1 - 1.55 * fh))
    top_search_end = max(top_search_start + 1, int(fy1 - 0.06 * fh))
    cand_y1, top_ratio = _pick_strong_border(
        horiz_init, top_search_start, top_search_end, prefer_nearest="end"
    )
    top_edge_p25 = float(horiz_p25[cand_y1]) if 0 <= cand_y1 < len(horiz_p25) else 0.0
    top_edge_med = float(horiz_med[cand_y1]) if 0 <= cand_y1 < len(horiz_med) else 0.0
    top_is_flush = fy1 < frame_h * 0.14 and (
        cand_y1 < frame_h * 0.008
        or (cand_y1 < frame_h * 0.03 and top_ratio < 8.0)
        or top_ratio < 4.5
        or top_edge_p25 < 10.0
    )
    if top_is_flush:
        cam_y1 = 0
        top_conf = 1.0
    else:
        cam_y1 = cand_y1
        top_conf = min(1.0, top_ratio / 5.0) if (top_edge_p25 >= 10.0 and top_edge_med >= 20.0) else 0.2

    bot_search_start = min(frame_h - 2, int(fy2 + 0.08 * fh))
    bot_search_end = min(frame_h, int(fy2 + 1.85 * fh))
    cand_y2, bot_ratio = _pick_strong_border(
        horiz_init, bot_search_start, bot_search_end, prefer_nearest="start"
    )
    bot_edge_p25 = float(horiz_p25[cand_y2]) if 0 <= cand_y2 < len(horiz_p25) else 0.0
    bot_edge_med = float(horiz_med[cand_y2]) if 0 <= cand_y2 < len(horiz_med) else 0.0
    bot_is_flush = (frame_h - fy2) < frame_h * 0.14 and (
        frame_h - cand_y2 < frame_h * 0.008
        or (frame_h - cand_y2 < frame_h * 0.03 and bot_ratio < 8.0)
        or bot_ratio < 4.5
        or bot_edge_p25 < 10.0
    )
    if bot_is_flush:
        cam_y2 = frame_h
        bot_conf = 1.0
    else:
        cam_y2 = cand_y2
        # Dark bottom edges (like CaseOh's dark hoodie on dark game) can have modest p25
        bot_conf = min(1.0, bot_ratio / 5.0) if (bot_edge_med >= 10.0 and bot_edge_p25 >= 4.0) else 0.25

    cam_h = cam_y2 - cam_y1
    if cam_h <= 24:
        return None

    # 2. Scan left/right vertical borders over the FULL detected webcam height [cam_y1..cam_y2]
    vert_profile, vert_p25, vert_med = _straight_profile(med_gx[cam_y1:cam_y2, :], axis=0)

    def _horiz_border_continues(x_start: int, x_end: int, ref_x1: int, ref_x2: int) -> bool:
        if x_end - x_start < 12 or ref_x2 - ref_x1 < 12:
            return False
        hits = 0
        checks = 0
        for row in (cam_y1, cam_y2):
            if 2 <= row < frame_h - 2:
                checks += 1
                band = med_gy[row - 2 : row + 3, :]
                ref_strength = float(np.median(band[:, ref_x1:ref_x2])) + 1e-3
                seg_strength = float(np.median(band[:, x_start:x_end]))
                if seg_strength >= 0.45 * ref_strength:
                    hits += 1
        return checks > 0 and hits == checks

    left_search_start = max(0, int(face_cx - 1.35 * cam_h))
    left_search_end = max(left_search_start + 1, int(fx1 - 0.12 * fw))
    cand_x1, left_ratio = _pick_strong_border(
        vert_profile, left_search_start, left_search_end, prefer_nearest="end"
    )
    left_edge_p25 = float(vert_p25[cand_x1]) if 0 <= cand_x1 < len(vert_p25) else 0.0
    left_edge_med = float(vert_med[cand_x1]) if 0 <= cand_x1 < len(vert_med) else 0.0
    left_is_flush = fx1 < frame_w * 0.16 and (
        cand_x1 < frame_w * 0.008
        or (cand_x1 < frame_w * 0.03 and left_ratio < 8.0)
        or left_ratio < 4.5
        or left_edge_p25 < 10.0
        or _horiz_border_continues(0, cand_x1, cand_x1, int(fx2))
    )
    if left_is_flush:
        cam_x1 = 0
        left_conf = 1.0
    else:
        cam_x1 = cand_x1
        left_conf = min(1.0, left_ratio / 5.0) if (left_edge_p25 >= 10.0 and left_edge_med >= 20.0) else 0.2

    if cam_x1 == 0:
        right_search_start = min(frame_w - 2, max(int(fx2 + 0.12 * fw), int(cam_h * 0.55)))
        right_search_end = min(frame_w, int(min(cam_h * 2.15, fx2 + 2.8 * fw)))
    else:
        right_search_start = min(frame_w - 2, max(int(fx2 + 0.12 * fw), int(cam_x1 + cam_h * 0.55)))
        right_search_end = min(frame_w, int(min(cam_x1 + cam_h * 2.15, fx2 + 2.8 * fw)))

    cand_x2, right_ratio = _pick_strong_border(
        vert_profile, right_search_start, right_search_end, prefer_nearest="start"
    )
    right_edge_p25 = float(vert_p25[cand_x2]) if 0 <= cand_x2 < len(vert_p25) else 0.0
    right_edge_med = float(vert_med[cand_x2]) if 0 <= cand_x2 < len(vert_med) else 0.0
    right_is_flush = (frame_w - fx2) < frame_w * 0.16 and (
        frame_w - cand_x2 < frame_w * 0.008
        or (frame_w - cand_x2 < frame_w * 0.03 and right_ratio < 8.0)
        or right_ratio < 4.5
        or right_edge_p25 < 10.0
        or _horiz_border_continues(cand_x2, frame_w, int(fx1), cand_x2)
    )
    if right_is_flush:
        cam_x2 = frame_w
        right_conf = 1.0
    else:
        cam_x2 = cand_x2
        right_conf = min(1.0, right_ratio / 5.0) if (right_edge_p25 >= 10.0 and right_edge_med >= 20.0) else 0.2

    cam_w = cam_x2 - cam_x1
    if cam_w <= 24:
        return None

    # Re-verify top/bottom borders across full [cam_x1..cam_x2] and check if flush with top edge
    horiz_full, horiz_full_p25, horiz_full_med = _straight_profile(med_gy[:, cam_x1:cam_x2], axis=1)
    if cam_y1 > 0:
        cand_y1, top_ratio = _pick_strong_border(horiz_full, max(0, cam_y1 - 8), min(frame_h, cam_y1 + 9))
        vert_cont_top = False
        if fy1 < frame_h * 0.16 and cand_y1 >= 12:
            edge_col = cam_x2 if cam_x2 < frame_w - 2 else cam_x1
            if 2 <= edge_col < frame_w - 2:
                vband = med_gx[:, edge_col - 2 : edge_col + 3]
                ref_v = float(np.median(vband[cand_y1 : int(fy2), :])) + 1e-3
                top_v = float(np.median(vband[0:cand_y1, :]))
                vert_cont_top = top_v >= 0.45 * ref_v
        if vert_cont_top:
            cam_y1 = 0
            top_conf = 1.0
        else:
            cam_y1 = cand_y1
            t_p25 = float(horiz_full_p25[cam_y1]) if 0 <= cam_y1 < len(horiz_full_p25) else 0.0
            t_med = float(horiz_full_med[cam_y1]) if 0 <= cam_y1 < len(horiz_full_med) else 0.0
            top_conf = min(1.0, top_ratio / 5.0) if (t_p25 >= 10.0 and t_med >= 20.0) else 0.2
    if cam_y2 < frame_h:
        cand_y2, bot_ratio = _pick_strong_border(horiz_full, max(0, cam_y2 - 8), min(frame_h, cam_y2 + 9))
        cam_y2 = cand_y2
        b_p25 = float(horiz_full_p25[cam_y2]) if 0 <= cam_y2 < len(horiz_full_p25) else 0.0
        b_med = float(horiz_full_med[cam_y2]) if 0 <= cam_y2 < len(horiz_full_med) else 0.0
        bot_conf = min(1.0, bot_ratio / 5.0) if (b_med >= 10.0 and b_p25 >= 4.0) else 0.25

    if not _is_box_valid_for_face(cam_x1, cam_y1, cam_x2, cam_y2, face_box, frame_w, frame_h):
        return None

    inset_x = max(4, int(round(cam_w * 0.018)))
    inset_y = max(3, int(round(cam_h * 0.015)))
    x1 = cam_x1 + (inset_x if cam_x1 > 4 else 0)
    y1 = cam_y1 + (inset_y if cam_y1 > 4 else 0)
    x2 = cam_x2 - (inset_x if cam_x2 < frame_w - 4 else 0)
    y2 = cam_y2 - (inset_y if cam_y2 < frame_h - 4 else 0)

    min_conf = min(left_conf, right_conf, top_conf, bot_conf)
    avg_conf = (left_conf + right_conf + top_conf + bot_conf) / 4.0
    overall_conf = 0.6 * min_conf + 0.4 * avg_conf
    threshold = 0.60 if is_multi_frame else 0.72
    if overall_conf < threshold:
        return None

    return FacecamDetectionResult(
        x1=int(x1),
        y1=int(y1),
        x2=int(x2),
        y2=int(y2),
        frame_w=frame_w,
        frame_h=frame_h,
        method="temporal_edge_snap" if is_multi_frame else "edge_snap",
        confidence=overall_conf,
    )


# ---------------------------------------------------------------------------
# Stage 2: Vertex AI (Gemini 4 Hydrogen) / Gemini Vision Fallback + Edge Refinement
# ---------------------------------------------------------------------------

def _detect_facecam_gemini(
    frame_bgr: np.ndarray,
    med_gx: Optional[np.ndarray] = None,
    med_gy: Optional[np.ndarray] = None,
    face_box: Optional[Tuple[float, float, float, float]] = None,
) -> Optional[FacecamDetectionResult]:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, 640.0 / float(max(1, w)))
    resized = (
        cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else frame_bgr
    )
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return None
    jpeg_bytes = buf.tobytes()

    face_hint = ""
    if face_box is not None:
        fx1, fy1, fx2, fy2 = face_box
        f_ymin = int(round((fy1 / float(max(1, h))) * 1000))
        f_xmin = int(round((fx1 / float(max(1, w))) * 1000))
        f_ymax = int(round((fy2 / float(max(1, h))) * 1000))
        f_xmax = int(round((fx2 / float(max(1, w))) * 1000))
        face_hint = (
            f"A face was detected around [ymin={f_ymin}, xmin={f_xmin}, ymax={f_ymax}, xmax={f_xmax}] "
            "(0-1000 scale). Your facecam box MUST tightly contain and center that streamer's webcam! "
        )

    prompt = (
        "Locate the live streamer's facecam / webcam rectangle in this gaming stream frame. "
        f"{face_hint}"
        "Tightly frame ONLY the webcam video feed itself - exclude any minimaps, car menus, color swatches, "
        "viewer counts, subscriber counters, donation bars, or gameplay outside the webcam box. "
        "If the streamer uses a green-screen / transparent cutout with NO rectangular webcam border around them, "
        'set "green_screen": true. '
        "Also note if a live chat overlay is visible on the far left or far right edge. "
        'Return ONLY valid JSON with integer coordinates on a 0-1000 scale: '
        '{"facecam": [ymin, xmin, ymax, xmax], "green_screen": false, "chat_side": "left" | "right" | "none"}. '
        'If there is no streamer facecam, return {"facecam": null, "green_screen": false, "chat_side": "none"}.'
    )

    parsed: Optional[Dict[str, Any]] = None

    # 1. Primary: Vertex AI (Gemini 3.8 Flash, thinking_level=LOW)
    try:
        from src.vertex_llm import generate_vertex_json

        parsed = generate_vertex_json(
            prompt,
            model="gemini-3.8-flash",
            temperature=0.0,
            thinking_level="LOW",
            image_bytes=jpeg_bytes,
            image_mime_type="image/jpeg",
            tag="FacecamVision",
        )
    except Exception as exc:
        logger.warning("Vertex AI vision facecam check failed: %s", exc)

    # 2. Fallback: Google AI Studio API key
    if parsed is None:
        api_key = get_gemini_key()
        if not api_key:
            return None
        b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }

        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(url, json=payload)
                if not resp.is_success:
                    logger.warning("Gemini vision facecam check failed (%s)", resp.status_code)
                    return None
                text = (
                    resp.json()
                    .get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
        except Exception as exc:
            logger.warning("Gemini vision facecam request failed: %s", exc)
            return None

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    if not isinstance(parsed, dict):
        return None

    chat_side = parsed.get("chat_side", "none")
    if chat_side not in ("left", "right", "none"):
        chat_side = "none"

    # For green-screen streamers with a locked face, use clean face-centered framing (zero minimap bleed!)
    if bool(parsed.get("green_screen")) and face_box is not None:
        prop = _proportional_face_fallback(face_box, w, h)
        prop.chat_side = chat_side
        logger.info(
            "[GamingSplit] Green-screen streamer detected -> face-centered crop (%d,%d)-(%d,%d)",
            prop.x1, prop.y1, prop.x2, prop.y2,
        )
        return prop

    box = parsed.get("facecam")
    if not isinstance(box, list) or len(box) != 4:
        return None

    ymin, xmin, ymax, xmax = [float(v) for v in box]
    x1 = max(0, min(w - 1, int(round((xmin / 1000.0) * w))))
    y1 = max(0, min(h - 1, int(round((ymin / 1000.0) * h))))
    x2 = max(x1 + 20, min(w, int(round((xmax / 1000.0) * w))))
    y2 = max(y1 + 20, min(h, int(round((ymax / 1000.0) * h))))

    if not _is_box_valid_for_face(x1, y1, x2, y2, face_box, w, h):
        logger.warning(
            "[GamingSplit] Rejecting implausible/off-face Gemini box (%d,%d)-(%d,%d) for face=%s",
            x1, y1, x2, y2, tuple(round(v) for v in face_box) if face_box else None,
        )
        return None

    box_w, box_h = x2 - x1, y2 - y1
    safe_trim_x = max(6, int(round(box_w * 0.032)))
    safe_trim_y = max(4, int(round(box_h * 0.02)))
    if med_gx is not None and med_gy is not None:
        pad = max(16, int(w * 0.032))
        if x1 > 8:
            rx1, r = _pick_strong_border(np.median(med_gx[y1:y2, :], axis=0), x1 - pad, x1 + pad)
            if r >= 2.2:
                x1 = rx1 + max(4, int(round(box_w * 0.012)))
            else:
                x1 = min(x2 - 20, x1 + safe_trim_x)
        if x2 < w - 8:
            rx2, r = _pick_strong_border(np.median(med_gx[y1:y2, :], axis=0), x2 - pad, x2 + pad)
            if r >= 2.2:
                x2 = rx2 - max(4, int(round(box_w * 0.012)))
            else:
                x2 = max(x1 + 20, x2 - safe_trim_x)
        if y1 > 8:
            ry1, r = _pick_strong_border(np.median(med_gy[:, x1:x2], axis=1), y1 - pad, y1 + pad)
            if r >= 2.2:
                y1 = ry1 + max(3, int(round(box_h * 0.01)))
            else:
                y1 = min(y2 - 20, y1 + safe_trim_y)
        if y2 < h - 8:
            ry2, r = _pick_strong_border(np.median(med_gy[:, x1:x2], axis=1), y2 - pad, y2 + pad)
            if r >= 2.2:
                y2 = ry2 - max(3, int(round(box_h * 0.01)))
            else:
                y2 = max(y1 + 20, y2 - safe_trim_y)
    else:
        if x1 > 8:
            x1 = min(x2 - 20, x1 + safe_trim_x)
        if x2 < w - 8:
            x2 = max(x1 + 20, x2 - safe_trim_x)
        if y1 > 8:
            y1 = min(y2 - 20, y1 + safe_trim_y)
        if y2 < h - 8:
            y2 = max(y1 + 20, y2 - safe_trim_y)

    if not _is_box_valid_for_face(x1, y1, x2, y2, face_box, w, h):
        return None

    return FacecamDetectionResult(
        x1=int(x1),
        y1=int(y1),
        x2=int(x2),
        y2=int(y2),
        frame_w=w,
        frame_h=h,
        method="gemini_vision_refined" if med_gx is not None else "gemini_vision",
        confidence=0.82,
        chat_side=chat_side,
    )


def _proportional_face_fallback(
    face_box: Tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> FacecamDetectionResult:
    """
    Clean head-and-shoulders framing centered on the streamer's face (ideal for
    green-screen / chroma-keyed streamers like OhnePixel & CohhCarnage where no
    rectangular webcam box exists, preventing adjacent minimaps/HUDs from bleeding in).
    """
    fx1, fy1, fx2, fy2 = face_box
    fw = max(24.0, fx2 - fx1)
    fh = max(24.0, fy2 - fy1)
    cx = (fx1 + fx2) / 2.0
    cy = (fy1 + fy2) / 2.0 + 0.14 * fh

    target_ar = OUT_WIDTH / float(GAMING_TOP_H)
    box_w = min(frame_w * 0.32, max(fw * 2.55, frame_w * 0.14))
    box_h = box_w / target_ar
    min_h = fh * 1.95
    if box_h < min_h:
        box_h = min(frame_h * 0.40, min_h)
        box_w = min(frame_w * 0.34, box_h * target_ar)
    if box_h > frame_h * 0.40:
        box_h = frame_h * 0.40
        box_w = box_h * target_ar

    x1 = int(round(max(0.0, min(frame_w - box_w, cx - box_w / 2.0))))
    y1 = int(round(max(0.0, min(frame_h - box_h, cy - box_h / 2.0))))
    x2 = int(round(min(frame_w, x1 + box_w)))
    y2 = int(round(min(frame_h, y1 + box_h)))

    return FacecamDetectionResult(
        x1=x1, y1=y1, x2=x2, y2=y2,
        frame_w=frame_w, frame_h=frame_h,
        method="face_proportional", confidence=0.65,
    )


# ---------------------------------------------------------------------------
# Primary Facecam Detection (Filtered strictly to Primary PiP Frames)
# ---------------------------------------------------------------------------

def _trim_internal_webcam_bleed(
    res: FacecamDetectionResult,
    med_gx: Optional[np.ndarray],
    med_gy: Optional[np.ndarray],
    face_box: Optional[Tuple[float, float, float, float]] = None,
) -> FacecamDetectionResult:
    """
    Universal post-pass: inspects inward from each gameplay-touching edge of the
    detected facecam box (up to 45% inward when `face_box` bounds the safe inner
    limit, otherwise 14%) using per-row/per-col median & 25th-percentile Sobel
    gradients. Because only a true full-span webcam border remains strong across
    >=75% of the edge length, this cleanly slices off even large menu/gameplay
    over-crops right down to the exact webcam pixel.
    """
    if med_gx is None or med_gy is None:
        return res

    x1, y1, x2, y2 = res.x1, res.y1, res.x2, res.y2
    fw, fh = res.frame_w, res.frame_h
    bw, bh = x2 - x1, y2 - y1
    if bw < 40 or bh < 40:
        return res

    margin_x = max(8, int(round(bw * (0.45 if face_box is not None else 0.14))))
    margin_y = max(8, int(round(bh * (0.45 if face_box is not None else 0.14))))
    pad_px = max(3, int(round(min(bw, bh) * 0.008)))

    if face_box is not None:
        fx1, fy1, fx2, fy2 = face_box
        face_w = max(16.0, fx2 - fx1)
        face_h = max(16.0, fy2 - fy1)
        safe_x1_max = int(fx1 - 0.12 * face_w)
        safe_x2_min = int(fx2 + 0.12 * face_w)
        safe_y1_max = int(fy1 - 0.08 * face_h)
        safe_y2_min = int(fy2 + 0.08 * face_h)
    else:
        safe_x1_max = x2 - 24
        safe_x2_min = x1 + 24
        safe_y1_max = y2 - 24
        safe_y2_min = y1 + 24

    # Left gameplay-touching edge
    left_end = min(x1 + margin_x, safe_x1_max)
    if x1 > 4 and left_end - x1 >= 8:
        strip = med_gx[y1:y2, x1:left_end]
        med_p = np.median(strip, axis=0)
        p25_p = np.percentile(strip, 25, axis=0)
        base = float(np.median(med_p)) + 1.0
        idx = int(np.argmax(p25_p))
        if float(med_p[idx]) >= 35.0 and float(p25_p[idx]) >= 18.0 and (float(med_p[idx]) / base) >= 5.0:
            x1 = min(safe_x1_max, x1 + idx + pad_px)

    # Right gameplay-touching edge
    right_start = max(x2 - margin_x, safe_x2_min)
    if x2 < fw - 4 and x2 - right_start >= 8:
        strip = med_gx[y1:y2, right_start:x2]
        med_p = np.median(strip, axis=0)
        p25_p = np.percentile(strip, 25, axis=0)
        base = float(np.median(med_p)) + 1.0
        idx = int(np.argmax(p25_p))
        if float(med_p[idx]) >= 35.0 and float(p25_p[idx]) >= 18.0 and (float(med_p[idx]) / base) >= 5.0:
            x2 = max(safe_x2_min, right_start + idx - pad_px)

    # Top gameplay-touching edge
    top_end = min(y1 + margin_y, safe_y1_max)
    if y1 > 4 and top_end - y1 >= 8:
        strip = med_gy[y1:top_end, x1:x2]
        med_p = np.median(strip, axis=1)
        p25_p = np.percentile(strip, 25, axis=1)
        base = float(np.median(med_p)) + 1.0
        idx = int(np.argmax(p25_p))
        if float(med_p[idx]) >= 35.0 and float(p25_p[idx]) >= 18.0 and (float(med_p[idx]) / base) >= 5.0:
            y1 = min(safe_y1_max, y1 + idx + pad_px)

    # Bottom gameplay-touching edge
    bot_start = max(y2 - margin_y, safe_y2_min)
    if y2 < fh - 4 and y2 - bot_start >= 8:
        strip = med_gy[bot_start:y2, x1:x2]
        med_p = np.median(strip, axis=1)
        p25_p = np.percentile(strip, 25, axis=1)
        base = float(np.median(med_p)) + 1.0
        idx = int(np.argmax(p25_p))
        if float(med_p[idx]) >= 35.0 and float(p25_p[idx]) >= 18.0 and (float(med_p[idx]) / base) >= 5.0:
            y2 = max(safe_y2_min, bot_start + idx - pad_px)

    if (x1, y1, x2, y2) != (res.x1, res.y1, res.x2, res.y2) and _is_box_valid_for_face(
        x1, y1, x2, y2, face_box, fw, fh
    ):
        logger.info(
            "[GamingSplit] Trimmed gameplay edge bleed: (%d,%d)-(%d,%d) -> (%d,%d)-(%d,%d)",
            res.x1, res.y1, res.x2, res.y2, x1, y1, x2, y2,
        )
        return FacecamDetectionResult(
            x1=int(x1),
            y1=int(y1),
            x2=int(x2),
            y2=int(y2),
            frame_w=fw,
            frame_h=fh,
            method=res.method,
            confidence=res.confidence,
            chat_side=res.chat_side,
        )
    return res


def detect_facecam_in_frames(
    frames: List[np.ndarray],
    tracker: Optional[Any] = None,
    use_gemini_fallback: bool = True,
    custom_box: Optional[List[float]] = None,
    verify_custom_box: bool = False,
) -> FacecamDetectionResult:
    """Runs the 2-stage hybrid facecam detector on sampled BGR frames."""
    h, w = frames[0].shape[:2]

    cluster: Optional[Tuple[float, float, float, float, float, List[int]]] = None
    if custom_box and len(custom_box) == 4:
        nx1, ny1, nx2, ny2 = [max(0.0, min(1.0, float(v))) for v in custom_box]
        x1, y1 = int(round(nx1 * w)), int(round(ny1 * h))
        x2, y2 = max(x1 + 32, int(round(nx2 * w))), max(y1 + 32, int(round(ny2 * h)))
        x2, y2 = min(w, x2), min(h, y2)
        if not verify_custom_box:
            return FacecamDetectionResult(
                x1=x1, y1=y1, x2=x2, y2=y2,
                frame_w=w, frame_h=h, method="custom", confidence=1.0,
            )
        # Live-stream lock self-check: confirm the streamer's face is STILL properly centered
        # inside the cached box (catches moved cams or a Clip-1 menu-corrupted lock!).
        cluster = _find_stationary_face_cluster(frames, tracker=tracker)
        if cluster is None:
            # Cutscene / face momentarily hidden: keep the cached live-stream box
            return FacecamDetectionResult(
                x1=x1, y1=y1, x2=x2, y2=y2,
                frame_w=w, frame_h=h, method="custom", confidence=0.95,
            )
        fx1, fy1, fx2, fy2, _, matching_ids = cluster
        face_box = (fx1, fy1, fx2, fy2)
        primary_frames = [frames[i] for i in matching_ids]
        med_gx, med_gy = _compute_temporal_edge_maps(primary_frames)
        # Always run the instant (<3ms) edge snap on the current clip's frames: if it finds a
        # high-confidence rectangular webcam border that is tighter or shifted vs the cached lock
        # (e.g. Clip 1 locked an oversized menu box), prefer the fresh exact edge-snapped box!
        fresh_snap = _snap_webcam_edges(
            med_gx,
            med_gy,
            face_box,
            frame_w=w,
            frame_h=h,
            is_multi_frame=len(primary_frames) >= 3,
        )
        if fresh_snap is not None and fresh_snap.confidence >= 0.85:
            fresh_snap = _trim_internal_webcam_bleed(fresh_snap, med_gx, med_gy, face_box=face_box)
            cached_area = max(1, (x2 - x1) * (y2 - y1))
            fresh_area = max(1, fresh_snap.width * fresh_snap.height)
            if fresh_area < cached_area * 0.88 or not _is_box_valid_for_face(x1, y1, x2, y2, face_box, w, h):
                logger.info(
                    "[GamingSplit] Tightened cached live facecam (%d,%d)-(%d,%d) -> (%d,%d)-(%d,%d)",
                    x1, y1, x2, y2, fresh_snap.x1, fresh_snap.y1, fresh_snap.x2, fresh_snap.y2,
                )
                return fresh_snap
        if _is_box_valid_for_face(x1, y1, x2, y2, face_box, w, h):
            cached_res = FacecamDetectionResult(
                x1=x1, y1=y1, x2=x2, y2=y2,
                frame_w=w, frame_h=h, method="custom", confidence=0.95,
            )
            return _trim_internal_webcam_bleed(cached_res, med_gx, med_gy, face_box=face_box)
        logger.warning(
            "[GamingSplit] Cached live facecam (%d,%d)-(%d,%d) no longer fits face (%d,%d)-(%d,%d); re-detecting!",
            x1, y1, x2, y2, int(fx1), int(fy1), int(fx2), int(fy2),
        )

    if cluster is None:
        cluster = _find_stationary_face_cluster(frames, tracker=tracker)

    # CRITICAL FOR EDITED VIDEOS: compute temporal median edges ONLY across frames
    # where the primary PiP face is actually present (ignoring hidden/zoomed cuts!)
    if cluster is not None:
        fx1, fy1, fx2, fy2, _, matching_ids = cluster
        face_box = (fx1, fy1, fx2, fy2)
        primary_frames = [frames[i] for i in matching_ids]
        med_gx, med_gy = _compute_temporal_edge_maps(primary_frames)

        snapped = _snap_webcam_edges(
            med_gx,
            med_gy,
            face_box,
            frame_w=w,
            frame_h=h,
            is_multi_frame=len(primary_frames) >= 3,
        )
        if snapped is not None:
            snapped = _trim_internal_webcam_bleed(snapped, med_gx, med_gy, face_box=face_box)
            logger.info(
                "[GamingSplit] Edge-snapped facecam: (%d,%d)-(%d,%d) [%dx%d] conf=%.2f (from %d/%d frames)",
                snapped.x1, snapped.y1, snapped.x2, snapped.y2,
                snapped.width, snapped.height, snapped.confidence,
                len(primary_frames), len(frames),
            )
            return snapped

        if use_gemini_fallback:
            rep_frame = primary_frames[len(primary_frames) // 2]
            gem = _detect_facecam_gemini(rep_frame, med_gx=med_gx, med_gy=med_gy, face_box=face_box)
            if gem is not None:
                gem = _trim_internal_webcam_bleed(gem, med_gx, med_gy, face_box=face_box)
                logger.info(
                    "[GamingSplit] Gemini-detected facecam: (%d,%d)-(%d,%d) [%dx%d] chat=%s",
                    gem.x1, gem.y1, gem.x2, gem.y2, gem.width, gem.height, gem.chat_side,
                )
                return gem

        prop = _trim_internal_webcam_bleed(
            _proportional_face_fallback(face_box, w, h), med_gx, med_gy, face_box=face_box
        )
        logger.info(
            "[GamingSplit] Proportional fallback facecam: (%d,%d)-(%d,%d)",
            prop.x1, prop.y1, prop.x2, prop.y2,
        )
        return prop

    # No face found at all: try Gemini on middle frame
    med_gx, med_gy = _compute_temporal_edge_maps(frames)
    if use_gemini_fallback:
        gem = _detect_facecam_gemini(frames[len(frames) // 2], med_gx=med_gx, med_gy=med_gy)
        if gem is not None:
            return gem

    logger.warning("[GamingSplit] No facecam detected; using default left-mid fallback.")
    return FacecamDetectionResult(
        x1=0, y1=int(h * 0.40), x2=int(w * 0.24), y2=int(h * 0.68),
        frame_w=w, frame_h=h, method="default_fallback", confidence=0.2,
    )


def detect_facecam_from_video(
    video_path: str,
    tracker: Optional[Any] = None,
    use_gemini_fallback: bool = True,
    custom_box: Optional[List[float]] = None,
    sample_count: int = 12,
) -> FacecamDetectionResult:
    frames = sample_video_frames(video_path, max_samples=sample_count)
    return detect_facecam_in_frames(
        frames,
        tracker=tracker,
        use_gemini_fallback=use_gemini_fallback,
        custom_box=custom_box,
    )


# ---------------------------------------------------------------------------
# Shot-Aware Layout Timeline Analysis (Handles Hidden & Zoomed Facecams!)
# ---------------------------------------------------------------------------

def _measure_border_presence(frame_bgr: np.ndarray, facecam: FacecamDetectionResult) -> float:
    """
    Fast (~0.3ms) check of whether the rectangular PiP border is visibly present
    at facecam's interior edges on a given frame. Returns mean edge strength along
    the non-screen-edge borders (high when PiP cam is active, near-zero when hidden or zoomed).
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape[:2]
    scores: List[float] = []

    # Check interior vertical border(s)
    for col in (facecam.x1, facecam.x2):
        if 6 < col < w - 6:
            y_a, y_b = max(0, facecam.y1 + 6), min(h, facecam.y2 - 6)
            if y_b - y_a > 20:
                diff = np.abs(gray[y_a:y_b, col + 3] - gray[y_a:y_b, col - 3])
                scores.append(float(np.mean(diff)))

    # Check interior horizontal border(s)
    for row in (facecam.y1, facecam.y2):
        if 6 < row < h - 6:
            x_a, x_b = max(0, facecam.x1 + 6), min(w, facecam.x2 - 6)
            if x_b - x_a > 20:
                diff = np.abs(gray[row + 3, x_a:x_b] - gray[row - 3, x_a:x_b])
                scores.append(float(np.mean(diff)))

    return float(np.mean(scores)) if scores else 0.0


def sample_clip_frames_direct(
    video_path: str,
    start_s: float,
    end_s: float,
    frame_w: int,
    frame_h: int,
    target_fps: float = 4.0,
) -> Tuple[List[np.ndarray], List[float], float]:
    """
    Decodes a clip window directly from the source video at `target_fps` via an
    in-memory FFmpeg rawvideo pipe (~1.1s for 30s of 1080p60 AV1 on Apple Silicon),
    avoiding any intermediate MP4 re-encode or OpenCV full-60fps decoding.
    """
    dur = max(0.5, float(end_s) - float(start_s))
    # Cap at ~160 frames for very long clips so RAM stays bounded
    eff_fps = min(target_fps, 160.0 / dur) if dur > 40.0 else target_fps
    cmd = [
        "ffmpeg", "-v", "error",
        *build_hybrid_seek_input_args(video_path, float(start_s), dur),
        "-vf", f"fps={eff_fps:.4f}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = int(frame_w) * int(frame_h) * 3
    n_frames = len(raw) // max(1, frame_bytes)
    if n_frames <= 0:
        raise RuntimeError(f"Direct frame pipe yielded 0 frames for {video_path} [{start_s}s-{end_s}s]")
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(
        (n_frames, int(frame_h), int(frame_w), 3)
    )
    frames = [arr[i].copy() for i in range(n_frames)]
    sample_times = [i / max(1e-3, eff_fps) for i in range(n_frames)]
    return frames, sample_times, dur


def _analyze_shot_timeline_records(
    sampled_records: List[Dict[str, Any]],
    duration_s: float,
    facecam: FacecamDetectionResult,
    tracker: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    if not sampled_records:
        return [{"start_s": 0.0, "end_s": max(1.0, duration_s), "mode": "GAMING_SPLIT"}], duration_s

    # Calibrate what a "present" PiP border looks like from the top 30% strongest border frames
    b_scores = np.array([r["border_score"] for r in sampled_records])
    ref_border = float(np.percentile(b_scores, 80))

    # If the primary PiP border stays strong across almost all frames (typical raw livestream),
    # take the ultra-fast 1-segment path immediately!
    drop_threshold = max(7.0, ref_border * 0.42)
    dropped = [r for r in sampled_records if r["border_score"] < drop_threshold]
    if ref_border < 8.0 or len(dropped) == 0:
        for rec in sampled_records:
            rec.pop("frame", None)
        return [{"start_s": 0.0, "end_s": duration_s, "mode": "GAMING_SPLIT"}], duration_s

    # Pass 2: Classify dropped-border frames using fast downscaled S3FD + frame-similarity reuse
    s3fd_det = _get_s3fd_detector(tracker)
    w, h = facecam.frame_w, facecam.frame_h
    expected_cam_area = facecam.width * facecam.height
    prev_thumb: Optional[np.ndarray] = None
    prev_result: Optional[Tuple[str, Optional[float], Optional[float]]] = None

    for rec in sampled_records:
        if rec["border_score"] >= drop_threshold:
            rec["mode"] = "GAMING_SPLIT"
            rec["focus_cx"] = None
            prev_thumb = None
            prev_result = None
            continue

        # Fast shot-continuity check: if the frame barely changed from the previous dropped frame,
        # reuse its layout classification instead of re-running S3FD on near-identical frames.
        small_thumb = cv2.resize(rec["frame"], (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_thumb is not None and prev_result is not None:
            mean_diff = float(np.mean(np.abs(small_thumb - prev_thumb)))
            if mean_diff < 12.0:
                rec["mode"], rec["focus_cx"], focus_cy = prev_result
                if focus_cy is not None:
                    rec["focus_cy"] = focus_cy
                continue

        faces = _detect_faces_on_frame(rec["frame"], s3fd_det, scale=0.30)
        # Check if a face sits INSIDE the original PiP box (border just happened to match background color!)
        in_pip = False
        zoomed_face = None
        for (x1, y1, x2, y2, _) in faces:
            fcx, fcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            fw, fh = x2 - x1, y2 - y1
            if (
                facecam.x1 <= fcx <= facecam.x2
                and facecam.y1 <= fcy <= facecam.y2
                and fw * fh <= expected_cam_area * 0.65
            ):
                in_pip = True
                break
            # Large / zoomed streamer face (noticeably wider than normal PiP face)
            if fw >= w * 0.075:
                if zoomed_face is None or (fw * fh) > ((zoomed_face[2] - zoomed_face[0]) * (zoomed_face[3] - zoomed_face[1])):
                    zoomed_face = (x1, y1, x2, y2)

        if in_pip:
            rec["mode"] = "GAMING_SPLIT"
            rec["focus_cx"] = None
            prev_result = ("GAMING_SPLIT", None, None)
        elif zoomed_face is not None:
            fcx = (zoomed_face[0] + zoomed_face[2]) / 2.0
            fcy = (zoomed_face[1] + zoomed_face[3]) / 2.0
            rec["mode"] = "SINGLE_FACE"
            rec["focus_cx"] = fcx
            rec["focus_cy"] = fcy
            prev_result = ("SINGLE_FACE", fcx, fcy)
        else:
            rec["mode"] = "FULL_GAMEPLAY"
            rec["focus_cx"] = None
            prev_result = ("FULL_GAMEPLAY", None, None)
        prev_thumb = small_thumb

    # Free frame buffers
    for rec in sampled_records:
        rec.pop("frame", None)

    # Collapse into contiguous shot segments and absorb tiny 1-sample blips (< 0.4s)
    raw_segs: List[Dict[str, Any]] = []
    for i, rec in enumerate(sampled_records):
        seg_start = rec["time_s"] if i > 0 else 0.0
        seg_end = sampled_records[i + 1]["time_s"] if i + 1 < len(sampled_records) else duration_s
        if raw_segs and raw_segs[-1]["mode"] == rec["mode"]:
            raw_segs[-1]["end_s"] = seg_end
            if rec.get("focus_cx") is not None:
                raw_segs[-1].setdefault("cxs", []).append(rec["focus_cx"])
        else:
            raw_segs.append({
                "start_s": seg_start,
                "end_s": seg_end,
                "mode": rec["mode"],
                "cxs": [rec["focus_cx"]] if rec.get("focus_cx") is not None else [],
            })

    # Absorb isolated micro-glitches (< 0.35s) into surrounding mode
    cleaned: List[Dict[str, Any]] = []
    for seg in raw_segs:
        if (
            cleaned
            and (seg["end_s"] - seg["start_s"]) < 0.35
            and seg["mode"] != cleaned[-1]["mode"]
        ):
            cleaned[-1]["end_s"] = seg["end_s"]
        else:
            if cleaned and cleaned[-1]["mode"] == seg["mode"]:
                cleaned[-1]["end_s"] = seg["end_s"]
                cleaned[-1]["cxs"].extend(seg["cxs"])
            else:
                cleaned.append(seg)

    for seg in cleaned:
        if seg["cxs"]:
            seg["focus_cx"] = float(np.median(seg["cxs"]))
        else:
            seg["focus_cx"] = w / 2.0
        seg.pop("cxs", None)

    # Ensure exact coverage [0.0 .. duration_s]
    if cleaned:
        cleaned[0]["start_s"] = 0.0
        cleaned[-1]["end_s"] = duration_s

    logger.info(
        "[GamingSplit] Timeline segmented into %d shot(s): %s",
        len(cleaned),
        [(round(s["start_s"], 2), round(s["end_s"], 2), s["mode"]) for s in cleaned],
    )
    return cleaned, duration_s


def _analyze_shot_timeline_from_frames(
    frames: List[np.ndarray],
    sample_times: List[float],
    duration_s: float,
    facecam: FacecamDetectionResult,
    tracker: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    sampled_records = [
        {
            "frame_idx": i,
            "time_s": sample_times[i],
            "border_score": _measure_border_presence(frame, facecam),
            "frame": frame,
        }
        for i, frame in enumerate(frames)
    ]
    return _analyze_shot_timeline_records(sampled_records, duration_s, facecam, tracker=tracker)


def _analyze_shot_timeline(
    clip_file: str,
    facecam: FacecamDetectionResult,
    tracker: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Scans the clip at ~4 samples/sec to detect whether the facecam stays fixed
    (raw livestream -> 1 single segment) or dynamically hides / zooms (edited YouTube
    gaming video -> per-shot segments switching cleanly between GAMING_SPLIT,
    FULL_GAMEPLAY, and SINGLE_FACE).
    """
    cap = cv2.VideoCapture(clip_file)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open clip for timeline analysis: {clip_file}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_frames / max(1.0, fps) if total_frames > 0 else 0.0

    # Sample ~4 frames per second (capped at 160 samples)
    step = max(1, int(round(fps / 4.0)))
    sample_indices = list(range(0, max(1, total_frames), step))
    if len(sample_indices) > 160:
        sample_indices = np.linspace(0, total_frames - 1, num=160, dtype=int).tolist()

    # Pass 1: Fast sequential grab + retrieve (avoids 160 random H.264 keyframe seeks!)
    target_set = set(int(i) for i in sample_indices)
    max_target = max(target_set) if target_set else 0
    sampled_records: List[Dict[str, Any]] = []
    cur_idx = 0
    while cur_idx <= max_target:
        if not cap.grab():
            break
        if cur_idx in target_set:
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                b_score = _measure_border_presence(frame, facecam)
                sampled_records.append({
                    "frame_idx": cur_idx,
                    "time_s": cur_idx / max(1.0, fps),
                    "border_score": b_score,
                    "frame": frame,
                })
        cur_idx += 1
    cap.release()

    return _analyze_shot_timeline_records(sampled_records, duration_s, facecam, tracker=tracker)


# ---------------------------------------------------------------------------
# Geometry & High-Quality FFmpeg Rendering
# ---------------------------------------------------------------------------

def compute_split_heights(facecam: FacecamDetectionResult) -> Tuple[int, int]:
    """
    Computes even (top_h, bottom_h) for the 1080x1920 canvas from the facecam's
    exact aspect ratio so 100% of the facecam height is preserved without cropping.
    """
    ideal_top_h = int(round(OUT_WIDTH * (facecam.height / float(max(1, facecam.width)))))
    top_h = max(GAMING_TOP_H_MIN, min(GAMING_TOP_H_MAX, ideal_top_h))
    top_h -= top_h % 2
    bottom_h = OUT_HEIGHT - top_h
    return top_h, bottom_h


def compute_gameplay_crop(
    frame_w: int,
    frame_h: int,
    facecam: FacecamDetectionResult,
    bottom_h: int = GAMING_BOTTOM_H,
) -> Tuple[int, int, int, int]:
    """
    Computes an aspect-ratio-safe (x, y, crop_w, crop_h) window for the bottom
    gameplay panel, keeping the center action framed while preventing the facecam
    or chat overlay from peeking into the gameplay area.
    """
    target_ar = OUT_WIDTH / float(max(1, bottom_h))
    crop_h = frame_h
    crop_w = min(frame_w, int(round(crop_h * target_ar)))
    if crop_w % 2 != 0:
        crop_w = max(2, crop_w - 1)

    center_x = frame_w / 2.0
    if facecam.chat_side == "right":
        center_x -= frame_w * 0.03
    elif facecam.chat_side == "left":
        center_x += frame_w * 0.03

    cam_cx = (facecam.x1 + facecam.x2) / 2.0
    if cam_cx < frame_w * 0.35 and facecam.x2 <= frame_w - crop_w:
        min_x1 = facecam.x2 + 4
        x1 = max(min_x1, int(round(center_x - crop_w / 2.0)))
        x1 = min(frame_w - crop_w, x1)
    elif cam_cx > frame_w * 0.65 and facecam.x1 >= crop_w:
        max_x1 = facecam.x1 - crop_w - 4
        x1 = min(max_x1, int(round(center_x - crop_w / 2.0)))
        x1 = max(0, x1)
    else:
        x1 = int(round(max(0.0, min(frame_w - crop_w, center_x - crop_w / 2.0))))
    return x1, 0, crop_w, crop_h


def _build_segment_filter(
    in_label: str,
    out_label: str,
    seg: Dict[str, Any],
    facecam: FacecamDetectionResult,
    top_h: int,
    bottom_h: int,
    gameplay_rect: Tuple[int, int, int, int],
) -> str:
    mode = seg["mode"]
    fw, fh = facecam.frame_w, facecam.frame_h

    if mode == "GAMING_SPLIT":
        cx, cy = facecam.x1, facecam.y1
        cw = max(16, facecam.width - (facecam.width % 2))
        ch = max(16, facecam.height - (facecam.height % 2))
        gx, gy, gw, gh = gameplay_rect
        return (
            f"[{in_label}]split=2[{out_label}_a][{out_label}_b];"
            f"[{out_label}_a]crop={cw}:{ch}:{cx}:{cy},"
            f"scale={OUT_WIDTH}:{top_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={OUT_WIDTH}:{top_h}:(iw-ow)/2:(ih-oh)/2,"
            f"unsharp=5:5:0.35:3:3:0.0[{out_label}_top];"
            f"[{out_label}_b]crop={gw}:{gh}:{gx}:{gy},"
            f"scale={OUT_WIDTH}:{bottom_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={OUT_WIDTH}:{bottom_h},"
            f"unsharp=3:3:0.25:3:3:0.0[{out_label}_bot];"
            f"[{out_label}_top][{out_label}_bot]vstack=inputs=2,"
            f"drawbox=x=0:y={top_h - 2}:w={OUT_WIDTH}:h=4:color=black@0.85:t=fill,setsar=1[{out_label}]"
        )

    # Full-height 9:16 portrait crop (either centered gameplay or centered on zoomed reaction face)
    crop_w = min(fw, int(round(fh * (OUT_WIDTH / float(OUT_HEIGHT)))))
    crop_w -= crop_w % 2
    target_cx = float(seg.get("focus_cx", fw / 2.0)) if mode == "SINGLE_FACE" else (fw / 2.0)
    x1 = int(round(max(0.0, min(fw - crop_w, target_cx - crop_w / 2.0))))
    return (
        f"[{in_label}]crop={crop_w}:{fh}:{x1}:0,"
        f"scale={OUT_WIDTH}:{OUT_HEIGHT}:flags=lanczos,setsar=1[{out_label}]"
    )


def analyze_gaming_split_clip(
    clip_file: str,
    idx: int,
    tracker: Optional[Any] = None,
    use_gemini_fallback: bool = True,
    custom_box: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Detects the streamer's facecam and analyzes shot-level visibility/zoom
    transitions without rendering yet. Allows subtitle generation to run before
    a single-pass hardware-accelerated FFmpeg render.
    """
    logger.info(
        "==================== GAMING SPLIT FRAMING (Clip %d) ====================",
        idx,
    )
    facecam = detect_facecam_from_video(
        clip_file,
        tracker=tracker,
        use_gemini_fallback=use_gemini_fallback,
        custom_box=custom_box,
    )
    top_h, bottom_h = compute_split_heights(facecam)
    gameplay_rect = compute_gameplay_crop(
        facecam.frame_w, facecam.frame_h, facecam, bottom_h=bottom_h
    )
    segments, duration_s = _analyze_shot_timeline(clip_file, facecam, tracker=tracker)

    chunk_meta = [
        {
            "start_ms": seg["start_s"] * 1000.0,
            "end_ms": seg["end_s"] * 1000.0,
            "flag": seg["mode"],
            "seam_y": top_h,
        }
        for seg in segments
    ]
    return {
        "facecam": facecam,
        "top_h": top_h,
        "bottom_h": bottom_h,
        "gameplay_rect": gameplay_rect,
        "segments": segments,
        "duration_s": duration_s,
        "chunk_meta": chunk_meta,
    }


def _compose_gaming_split_preview_bgr(
    frame: np.ndarray,
    plan: Dict[str, Any],
    timestamp_s: float = 2.0,
) -> np.ndarray:
    """Composes a single clean 1080x1920 BGR preview frame in ~3ms from an in-memory source frame."""
    facecam: FacecamDetectionResult = plan["facecam"]
    top_h: int = plan["top_h"]
    bottom_h: int = plan["bottom_h"]
    gx, gy, gw, gh = plan["gameplay_rect"]
    segments: List[Dict[str, Any]] = plan["segments"]

    seg = segments[0]
    for s in segments:
        if s["start_s"] <= timestamp_s <= s["end_s"]:
            seg = s
            break

    h, w = frame.shape[:2]
    if seg["mode"] == "GAMING_SPLIT":
        cx, cy = max(0, facecam.x1), max(0, facecam.y1)
        cw = min(w - cx, max(16, facecam.width - (facecam.width % 2)))
        ch = min(h - cy, max(16, facecam.height - (facecam.height % 2)))
        cam_crop = frame[cy:cy + ch, cx:cx + cw]
        scale = max(OUT_WIDTH / float(max(1, cw)), top_h / float(max(1, ch)))
        nw, nh = max(OUT_WIDTH, int(round(cw * scale))), max(top_h, int(round(ch * scale)))
        cam_resized = cv2.resize(cam_crop, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        ox, oy = (nw - OUT_WIDTH) // 2, (nh - top_h) // 2
        top_canvas = cam_resized[oy:oy + top_h, ox:ox + OUT_WIDTH]

        game_crop = frame[gy:gy + gh, gx:gx + gw]
        g_scale = max(OUT_WIDTH / float(max(1, gw)), bottom_h / float(max(1, gh)))
        gnw, gnh = max(OUT_WIDTH, int(round(gw * g_scale))), max(bottom_h, int(round(gh * g_scale)))
        game_resized = cv2.resize(game_crop, (gnw, gnh), interpolation=cv2.INTER_LANCZOS4)
        gox, goy = (gnw - OUT_WIDTH) // 2, (gnh - bottom_h) // 2
        bot_canvas = game_resized[goy:goy + bottom_h, gox:gox + OUT_WIDTH]

        canvas = np.vstack([top_canvas, bot_canvas])
        cv2.rectangle(canvas, (0, max(0, top_h - 2)), (OUT_WIDTH, min(OUT_HEIGHT, top_h + 2)), (0, 0, 0), -1)
        return canvas

    crop_w = min(w, int(round(h * (OUT_WIDTH / float(OUT_HEIGHT)))))
    crop_w -= crop_w % 2
    target_cx = float(seg.get("focus_cx", w / 2.0)) if seg["mode"] == "SINGLE_FACE" else (w / 2.0)
    x1 = int(round(max(0.0, min(w - crop_w, target_cx - crop_w / 2.0))))
    cropped = frame[:, x1:x1 + crop_w]
    return cv2.resize(cropped, (OUT_WIDTH, OUT_HEIGHT), interpolation=cv2.INTER_LANCZOS4)


def analyze_gaming_split_direct(
    video_path: str,
    start_s: float,
    end_s: float,
    frame_w: int,
    frame_h: int,
    idx: int,
    tracker: Optional[Any] = None,
    use_gemini_fallback: bool = True,
    custom_box: Optional[List[float]] = None,
    verify_custom_box: bool = False,
) -> Dict[str, Any]:
    """
    Zero-intermediate GamingSplit analysis: pipes ~4fps frames directly from the
    source video (~1.1s on M4), detects facecam on Apple Silicon GPU (MPS),
    segments shots in RAM, and builds a clean subtitle-free preview thumbnail frame.
    """
    logger.info(
        "==================== GAMING SPLIT DIRECT ANALYSIS (Clip %d) ====================",
        idx,
    )
    frames, sample_times, duration_s = sample_clip_frames_direct(
        video_path=video_path,
        start_s=start_s,
        end_s=end_s,
        frame_w=frame_w,
        frame_h=frame_h,
        target_fps=4.0,
    )

    # Pick up to 12 evenly spaced frames for primary facecam edge-snap detection
    n = len(frames)
    if n > 12:
        start_i = int(n * 0.03)
        end_i = max(start_i + 1, int(n * 0.97))
        det_indices = np.linspace(start_i, end_i - 1, num=12, dtype=int)
        det_frames = [frames[int(i)] for i in det_indices]
    else:
        det_frames = frames

    facecam = detect_facecam_in_frames(
        det_frames,
        tracker=tracker,
        use_gemini_fallback=use_gemini_fallback,
        custom_box=custom_box,
        verify_custom_box=verify_custom_box,
    )
    top_h, bottom_h = compute_split_heights(facecam)
    gameplay_rect = compute_gameplay_crop(
        facecam.frame_w, facecam.frame_h, facecam, bottom_h=bottom_h
    )

    # Save 1 clean frame near t=2.0s before timeline analysis frees the frame list
    preview_t = min(2.0, duration_s / 2.0)
    best_i = min(range(len(sample_times)), key=lambda i: abs(sample_times[i] - preview_t))
    preview_src_frame = frames[best_i].copy()

    segments, duration_s = _analyze_shot_timeline_from_frames(
        frames, sample_times, duration_s, facecam, tracker=tracker
    )
    # Release raw frame buffers immediately
    frames.clear()

    chunk_meta = [
        {
            "start_ms": seg["start_s"] * 1000.0,
            "end_ms": seg["end_s"] * 1000.0,
            "flag": seg["mode"],
            "seam_y": top_h,
        }
        for seg in segments
    ]
    plan = {
        "facecam": facecam,
        "top_h": top_h,
        "bottom_h": bottom_h,
        "gameplay_rect": gameplay_rect,
        "segments": segments,
        "duration_s": duration_s,
        "chunk_meta": chunk_meta,
    }
    plan["preview_frame"] = _compose_gaming_split_preview_bgr(
        preview_src_frame, plan, timestamp_s=preview_t
    )
    return plan


def render_gaming_split_preview_frame(
    clip_file: str,
    plan: Dict[str, Any],
    timestamp_s: float = 2.0,
) -> Optional[np.ndarray]:
    """Renders a clean, subtitle-free 1080x1920 BGR preview frame in ~5ms for thumbnail generation."""
    cap = cv2.VideoCapture(clip_file)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0.0, timestamp_s) * fps))
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    return _compose_gaming_split_preview_bgr(frame, plan, timestamp_s=timestamp_s)


def render_gaming_split_plan(
    clip_file: str,
    idx: int,
    plan: Dict[str, Any],
    out_path: str,
    sub_file: Optional[str] = None,
    fonts_dir: str = "",
    include_audio: bool = False,
    use_gpu: bool = False,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    watermark_path: Optional[str] = None,
) -> str:
    """
    Renders a pre-analyzed GamingSplit plan in a single hardware-accelerated FFmpeg pass.
    When `start_s` and `end_s` are provided, reads directly from the source video via
    fast hybrid seeking (skipping intermediate extraction and eliminating double encode).
    """
    facecam: FacecamDetectionResult = plan["facecam"]
    top_h: int = plan["top_h"]
    bottom_h: int = plan["bottom_h"]
    gameplay_rect: Tuple[int, int, int, int] = plan["gameplay_rect"]
    segments: List[Dict[str, Any]] = plan["segments"]

    has_wm = bool(watermark_path and os.path.isfile(watermark_path))
    direct_source = start_s is not None and end_s is not None
    video_out_label = "v_raw" if sub_file else ("v_pre_wm" if has_wm else "v")

    prefix_parts: List[str] = []
    if direct_source:
        # Normalize PTS to exact 0.000s so multi-segment trim= and ASS subtitles stay frame-accurate
        prefix_parts.append("[0:v]setpts=PTS-STARTPTS[v_in]")
        src_label = "v_in"
    else:
        src_label = "0:v"

    if len(segments) == 1:
        seg_graph = _build_segment_filter(
            src_label, video_out_label, segments[0], facecam, top_h, bottom_h, gameplay_rect
        )
        filter_complex = ";".join(prefix_parts + [seg_graph])
    else:
        parts: List[str] = list(prefix_parts)
        n = len(segments)
        split_outs = "".join(f"[src{i}]" for i in range(n))
        parts.append(f"[{src_label}]split={n}{split_outs}")
        concat_ins = []
        for i, seg in enumerate(segments):
            s_t = max(0.0, seg["start_s"])
            e_t = max(s_t + 0.04, seg["end_s"])
            trim_lbl = f"tr{i}"
            seg_lbl = f"seg{i}"
            parts.append(
                f"[src{i}]trim=start={s_t:.3f}:end={e_t:.3f},setpts=PTS-STARTPTS[{trim_lbl}]"
            )
            parts.append(
                _build_segment_filter(
                    trim_lbl, seg_lbl, seg, facecam, top_h, bottom_h, gameplay_rect
                )
            )
            concat_ins.append(f"[{seg_lbl}]")
        parts.append(f"{''.join(concat_ins)}concat=n={n}:v=1:a=0[{video_out_label}]")
        filter_complex = ";".join(parts)

    if sub_file:
        safe_sub = sub_file.replace("\\", "/").replace(":", "\\:")
        if fonts_dir:
            safe_fonts = fonts_dir.replace("\\", "/").replace(":", "\\:")
            ass_expr = f"ass={safe_sub}:fontsdir={safe_fonts}"
        else:
            ass_expr = f"ass={safe_sub}"
        after_sub_label = "v_pre_wm" if has_wm else "v"
        filter_complex = f"{filter_complex};[v_raw]{ass_expr}[{after_sub_label}]"

    if has_wm:
        # Mobile-safe right-aligned placement flush above the facecam/gameplay divider line
        # (`x = W-w-60`, `y = top_h-h-2`): gives ~12px clean margin from the right bezel on
        # 19.5:9 iPhones (aligned with the Like/... icons) and stays unclipped on 20:9 Android.
        filter_complex = (
            f"{filter_complex};[1:v]format=rgba,scale=280:120:force_original_aspect_ratio=decrease[wm];"
            f"[v_pre_wm][wm]overlay=W-w-60:{top_h}-h-2:format=auto[v]"
        )

    logger.info(
        "[GamingSplit] Layout locked: top=%dx%d (full facecam height), bottom=%dx%d, segments=%d, direct=%s",
        OUT_WIDTH, top_h, OUT_WIDTH, bottom_h, len(segments), direct_source,
    )

    if direct_source:
        dur = max(0.5, float(end_s) - float(start_s))
        cmd = [
            "ffmpeg", "-y",
            *build_hybrid_seek_input_args(clip_file, float(start_s), dur),
            *(["-i", watermark_path] if has_wm else []),
            "-filter_complex", filter_complex,
            "-map", "[v]",
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            *get_hw_decode_args(),
            "-i", clip_file,
            *(["-i", watermark_path] if has_wm else []),
            "-filter_complex", filter_complex,
            "-map", "[v]",
        ]

    if include_audio:
        if direct_source:
            cmd.extend([
                "-map", "0:a:0?",
                "-af", "aresample=async=1:first_pts=0",
                "-c:a", "aac",
                "-b:a", "192k",
            ])
        else:
            cmd.extend(["-map", "0:a:0?", "-c:a", "copy"])
    else:
        cmd.append("-an")

    quality = "final" if include_audio else "intermediate"
    cmd.extend(get_video_encode_args(use_gpu=use_gpu, quality=quality))
    if include_audio:
        # Strict constant frame rate for buttery-smooth 60fps/30fps mobile & YouTube playback
        cmd.extend(["-fps_mode", "cfr"])
    if direct_source:
        cmd.extend(["-t", f"{dur:.3f}", "-avoid_negative_ts", "make_zero"])
    if include_audio:
        cmd.extend(["-movflags", "+faststart", "-shortest"])
    cmd.append(out_path)

    with get_encode_semaphore():
        run_ffmpeg_with_hw_fallback(cmd, f"gaming split render clip {idx}")
    return out_path


def render_gaming_split_clip(
    clip_file: str,
    idx: int,
    work_dir: str = "",
    tracker: Optional[Any] = None,
    use_gemini_fallback: bool = True,
    custom_box: Optional[List[float]] = None,
    use_gpu: bool = False,
) -> Tuple[str, List[Dict[str, Any]], FacecamDetectionResult]:
    """
    Detects the streamer's facecam, analyzes shot-level facecam visibility/zoom
    transitions, and renders a crisp 1080x1920 vertical clip preserving 100% of
    the facecam height on GAMING_SPLIT shots while switching cleanly to
    FULL_GAMEPLAY or SINGLE_FACE whenever an edited video hides or zooms the cam.
    """
    plan = analyze_gaming_split_clip(
        clip_file=clip_file,
        idx=idx,
        tracker=tracker,
        use_gemini_fallback=use_gemini_fallback,
        custom_box=custom_box,
    )
    out_path = (
        f"{work_dir}/temp_tracked_clip_{idx}.mp4"
        if work_dir
        else f"temp_tracked_clip_{idx}.mp4"
    )
    render_gaming_split_plan(
        clip_file=clip_file,
        idx=idx,
        plan=plan,
        out_path=out_path,
        include_audio=False,
        use_gpu=use_gpu,
    )
    return out_path, plan["chunk_meta"], plan["facecam"]
