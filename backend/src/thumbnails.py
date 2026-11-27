from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import DEFAULT_FONT_PATH, FONTS_DIR, OUT_HEIGHT, OUT_WIDTH, get_logger

logger = get_logger(__name__)

# Matches ClippedAI's Yellow Cinema caption style (Arial Bold Italic, #FBD634)
THUMB_FONT_PATH = FONTS_DIR / "Arial_Bold_Italic.ttf"
YELLOW_CINEMA_FILL = (251, 214, 52, 255)  # #FBD634


def extract_hook_frame(video_path: str, timestamp_s: float = 2.0) -> Optional[np.ndarray]:
    """Extracts a high-quality video frame at the given timestamp for thumbnail generation."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    target_frame = int(timestamp_s * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    ret, frame = cap.read()
    if not ret or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()

    cap.release()
    return frame if ret else None


def _load_thumbnail_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        THUMB_FONT_PATH,
        Path("/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"),
        DEFAULT_FONT_PATH,
    ):
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_natural_lines(text: str, max_chars: int = 16, max_lines: int = 2) -> list[str]:
    """Wraps hook text into 1-2 tight natural-casing lines without awkward orphans."""
    words = (text or "").strip().split()
    if not words:
        return []
    lines: list[str] = []
    cur: list[str] = []
    for w in words:
        cand = " ".join(cur + [w])
        if cur and len(cand) > max_chars and len(lines) < max_lines - 1:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return lines[:max_lines]


def generate_hook_thumbnail(
    video_path: str,
    output_image_path: str,
    hook_text: str,
    virality_score: int = 90,
    timestamp_s: float = 2.0,
    aspect_ratio: str = "9:16",
    preloaded_frame: Optional[np.ndarray] = None,
    seam_y: Optional[int] = None,
) -> str:
    """
    Generates a high-CTR thumbnail matching ClippedAI's exact Yellow Cinema caption
    style (Arial Bold Italic, #FBD634, thin black outline, soft blurred drop shadow)
    and exact placement (34px below the split line on gaming_split; bottom safe zone
    on full-screen 9:16 and original clips).
    """
    frame = preloaded_frame if preloaded_frame is not None else extract_hook_frame(video_path, timestamp_s)
    if frame is None:
        raise RuntimeError(f"Could not extract frame from video: {video_path}")

    if aspect_ratio == "original":
        target_h, target_w = frame.shape[0], frame.shape[1]
    else:
        target_w, target_h = OUT_WIDTH, OUT_HEIGHT
        if frame.shape[0] != OUT_HEIGHT or frame.shape[1] != OUT_WIDTH:
            frame = cv2.resize(frame, (OUT_WIDTH, OUT_HEIGHT), interpolation=cv2.INTER_LANCZOS4)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb_frame).convert("RGBA")

    scale_ratio = (target_h / 1920.0) if aspect_ratio == "original" else 1.0
    # 76px PIL Arial Bold Italic keeps 4-7 word 2-line hooks crisp on mobile Shorts/Reels grids
    font_size = max(34, int(round(76 * scale_ratio)))
    font = _load_thumbnail_font(font_size)

    max_chars = 26 if (aspect_ratio == "original" and target_w > target_h) else 20
    lines = _wrap_natural_lines(hook_text, max_chars=max_chars, max_lines=2)

    measure_draw = ImageDraw.Draw(img)
    max_text_width = int(target_w * 0.88)
    if lines:
        widest = max(
            measure_draw.textbbox((0, 0), ln, font=font, stroke_width=2)[2]
            - measure_draw.textbbox((0, 0), ln, font=font, stroke_width=2)[0]
            for ln in lines
        )
        if widest > max_text_width:
            font_size = max(32, int(font_size * (max_text_width / float(widest))))
            font = _load_thumbnail_font(font_size)

    stroke_w = max(1, int(round(2.2 * scale_ratio)))
    shadow_dx = max(2, int(round(4 * scale_ratio)))
    shadow_dy = max(2, int(round(6 * scale_ratio)))
    shadow_blur = max(3.0, 6.5 * scale_ratio)
    line_gap = int(round(font_size * 1.18))

    # Measure total vertical block height using actual glyph bounds
    line_metrics = []
    for ln in lines:
        bb = measure_draw.textbbox((0, 0), ln, font=font, stroke_width=stroke_w)
        line_metrics.append((ln, bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]))

    total_block_h = (
        sum(m[4] for m in line_metrics) + max(0, len(line_metrics) - 1) * int(font_size * 0.22)
        if line_metrics
        else font_size
    )

    # Exact same vertical positioning as ClippedAI captions
    if aspect_ratio == "gaming_split" and seam_y is not None:
        start_y = min(target_h - total_block_h - 120, int(seam_y) + 24)
    elif aspect_ratio == "original":
        start_y = target_h - int(target_h * 0.08) - total_block_h
    else:
        # Bottom safe zone (matches MarginV = 442 on 1080x1920)
        start_y = target_h - 442 - total_block_h

    # Layer 0: Soft Gaussian-blurred dark drop shadow
    shadow_layer = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    # Layer 1: Crisp yellow text with thin black outline
    fg_layer = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_layer)

    cur_y = start_y
    for ln, bx0, by0, tw, th in line_metrics:
        pos_x = (target_w - tw) // 2 - bx0
        pos_y = cur_y - by0
        shadow_draw.text(
            (pos_x + shadow_dx, pos_y + shadow_dy),
            ln,
            font=font,
            fill=(0, 0, 0, 190),
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 190),
        )
        fg_draw.text(
            (pos_x, pos_y),
            ln,
            font=font,
            fill=YELLOW_CINEMA_FILL,
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 255),
        )
        cur_y += line_gap

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=shadow_blur))
    img = Image.alpha_composite(img, shadow_layer)
    img = Image.alpha_composite(img, fg_layer)

    Path(output_image_path).parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(output_image_path, "JPEG", quality=92)
    logger.info("Generated hook thumbnail: %s", output_image_path)
    return output_image_path
