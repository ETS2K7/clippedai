import os
import shutil
import time
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Any, Optional, Callable, List

from config import get_logger, STORAGE_DIR, FONTS_DIR
from src.campaigns import check_campaign_compliance
from src.downloader import (
    get_video_info,
    download_youtube,
    download_youtube_section,
    extract_youtube_hype_peaks,
    extract_youtube_id,
    fetch_youtube_auto_words,
    get_source_fingerprint,
    probe_youtube_metadata,
)
from src.transcriber import transcribe_video, transcribe_slice_assemblyai, transcribe_exact_clip_audio
from src.virality import select_viral_clips, refine_and_judge_clip_slice
from fast_asd_local import LocalFastASDTracker
from src.video_processing import (
    extract_segment,
    track_speaker_and_frame,
    merge_and_cleanup,
    render_original_clip_direct,
)
from src.gaming_layout import (
    analyze_gaming_split_direct,
    render_gaming_split_plan,
)
from src.subtitles import generate_subtitles
from src.thumbnails import generate_hook_thumbnail
from src.export_pack import build_creator_seo_pack, generate_srt_subtitles

logger = get_logger(__name__)


def run_pipeline(
    video_source: str,
    task_id: str,
    aspect_ratio: str = "9:16",
    clip_video: bool = True,
    num_clips: int = 3,
    caption_style: str = "hormozi",
    user_focus: Optional[str] = None,
    burn_subtitles: bool = True,
    facecam_box: Optional[List[float]] = None,
    campaign: Optional[Dict[str, Any]] = None,
    visual_rule_check: bool = True,
    on_progress: Optional[Callable[[str, str, int], None]] = None,
) -> Dict[str, Any]:
    """
    Executes the complete video-to-viral-clips pipeline.
    Streams real-time progress percentages and status messages via callback.

    Supports:
      - aspect_ratio: "9:16" (vertical speaker tracking), "gaming_split" (facecam top + gameplay bottom),
                      or "original" (preserves widescreen/source format)
      - clip_video: True (extract top viral clips) or False (process complete video without clipping)
    """
    task_dir = STORAGE_DIR / f"task_{task_id}"
    task_dir.mkdir(parents=True, exist_ok=True)

    def report(stage: str, message: str, percent: int):
        logger.info("[%s] (%d%%) %s", stage, percent, message)
        if on_progress:
            on_progress(stage, message, percent)

    start_time = time.time()
    report("ingesting", "Ingesting source video...", 5)

    source_fingerprint = get_source_fingerprint(video_source)
    focus_parts = [p.strip() for p in (user_focus or "", (campaign or {}).get("focus_prompt") or "") if p and p.strip()]
    effective_focus = " | ".join(dict.fromkeys(focus_parts)) or None

    long_vod_mode = False
    video_path: Optional[str] = None
    vid_width = 1920
    vid_height = 1080
    total_dur = 0.0
    words: List[Dict[str, Any]] = []
    hype_peaks: List[Dict[str, Any]] = []

    # 1. Probe YouTube metadata, audience hype peaks (Live Chat Replay / Heatmap), & Fast Long-VOD Path (>45 min)
    if extract_youtube_id(video_source) and clip_video:
        try:
            report("ingesting", "Probing YouTube stream metadata, chat/heatmap hype & transcript...", 8)
            yt_probe = probe_youtube_metadata(video_source)
            try:
                hype_peaks = extract_youtube_hype_peaks(video_source, yt_probe, work_dir=task_dir)
                if hype_peaks:
                    report("ingesting", f"Found {len(hype_peaks)} audience hype peak(s) from chat/heatmap", 14)
            except Exception as peak_exc:
                logger.warning("Audience hype peak extraction skipped: %s", peak_exc)
            probed_dur = float(yt_probe.get("duration") or 0.0)
            if probed_dur > 2700.0:
                yt_words = fetch_youtube_auto_words(yt_probe)
                if len(yt_words) >= 60:
                    long_vod_mode = True
                    source_title = str(yt_probe.get("title") or f"YouTube Video {source_fingerprint}")
                    total_dur = probed_dur
                    words = yt_words
                    report("ingesting", f"Loaded {total_dur/3600:.1f}h transcript in seconds ('{source_title}')", 25)
        except Exception as probe_exc:
            logger.warning("Fast long-VOD probe skipped (%s), falling back to standard download", probe_exc)

    if not long_vod_mode:
        if extract_youtube_id(video_source):
            yt_meta = download_youtube(video_source, output_dir=task_dir / "source")
            video_path = yt_meta["video_path"]
            source_title = yt_meta["title"]
        else:
            video_path = video_source
            source_title = Path(video_source).stem

        video_info = get_video_info(video_path)
        vid_width = video_info.get("width", 1920)
        vid_height = video_info.get("height", 1080)
        total_dur = video_info["duration"]
        report("ingesting", f"Ingested '{source_title}' ({total_dur}s, {vid_width}x{vid_height})", 15)

        # 2. Transcribe with speaker diarization
        report("transcribing", "Transcribing speech and extracting word timestamps...", 25)
        transcript_result = transcribe_video(
            video_path,
            use_cache=True,
            source_fingerprint=source_fingerprint,
            on_progress=lambda stage, msg: report("transcribing", msg, 35),
        )
        words = transcript_result.get("words", [])
        if not words:
            raise RuntimeError("Transcription produced no words. Audio may be silent or corrupted.")

    if not clip_video:
        report("analyzing", "Full video mode: preserving entire video without clipping...", 50)
        clips = [{
            "index": 1,
            "title": f"{source_title[:40]} (Full Video)",
            "start_time": 0.0,
            "end_time": float(total_dur),
            "duration": float(total_dur),
            "virality_score": 100,
            "hook_type": "full_video",
            "hook_rationale": "Full video presentation with synchronized kinetic subtitles.",
        }]
    else:
        target_count = 0 if int(num_clips or 0) <= 0 else max(1, min(10, int(num_clips)))
        mode_desc = "all viral moments" if target_count == 0 else f"top {target_count} high-retention hook(s)"
        report("analyzing", f"Scanning transcript for {mode_desc}...", 45)
        clips = select_viral_clips(
            words,
            user_focus=effective_focus,
            source_fingerprint=source_fingerprint,
            num_clips=target_count,
            video_path=video_path,
            total_duration=total_dur,
            hype_peaks=hype_peaks,
        )
        if not clips:
            raise RuntimeError("No suitable viral moments were identified.")
        report("analyzing", f"Selected {len(clips)} viral clip(s) with high retention scores.", 55)

    # 3. Process clips in parallel (hardware-accelerated VideoToolbox on Apple Silicon)
    clips_dir = task_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    processed_clips: List[Dict[str, Any]] = []

    total_clips = max(1, len(clips))
    progress_lock = threading.Lock()
    progress_state = {"percent": 55, "completed": 0, "steps_done": 0}
    total_steps = total_clips * 4  # extract, track/analyze, render, finish

    def report_step(stage: str, message: str, step_inc: int = 0):
        with progress_lock:
            progress_state["steps_done"] += step_inc
            computed = 55 + int(41.0 * progress_state["steps_done"] / max(1, total_steps))
            progress_state["percent"] = max(progress_state["percent"], min(96, computed))
            pct = progress_state["percent"]
        report(stage, message, pct)

    local_tracker = LocalFastASDTracker.get_instance() if aspect_ratio == "9:16" else None
    fonts_dir_str = str(FONTS_DIR) if FONTS_DIR.exists() else ""
    work_dir = str(clips_dir)

    def _process_single_clip(idx: int, clip: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        clip_prefix = f"clip_{idx}"
        clip_start = clip["start_time"]
        clip_end = clip["end_time"]
        clip_dur = clip["duration"]
        clip_src_path = video_path
        clip_words = words
        clip_w = vid_width
        clip_h = vid_height

        report_step(
            "processing_clip",
            f"Processing clip {idx}/{len(clips)}: '{clip['title']}'",
        )

        # In Long VOD Fast Mode: download +/-10s slice, transcribe with AssemblyAI Universal-2
        # for 100% locked word timestamps, then run Stage-2 Multimodal Judge + Surgical 14-35s Cut.
        if long_vod_mode:
            sec_start = max(0.0, clip_start - 18.0)
            sec_end = min(total_dur, clip_end + 8.0)
            sec_file = task_dir / "source" / f"section_{idx}.mp4"
            clip_src_path = download_youtube_section(video_source, sec_start, sec_end, sec_file)
            sec_info = get_video_info(clip_src_path)
            clip_w = sec_info.get("width", 1920)
            clip_h = sec_info.get("height", 1080)
            sec_dur = sec_info.get("duration", max(1.0, sec_end - sec_start))

            report_step(
                "transcribing",
                f"Transcribing clip {idx} slice with AssemblyAI Universal-2...",
            )
            sec_words = transcribe_slice_assemblyai(
                clip_src_path,
                speaker_labels=(aspect_ratio == "9:16"),
            )
            if not sec_words:
                logger.warning("Slice %d produced no speech words after AssemblyAI/Whisper; skipping.", idx)
                report_step("processing_clip", f"Skipped clip {idx}: no clear speech detected.", step_inc=4)
                return None

            clip_words = sec_words
            verdict = refine_and_judge_clip_slice(
                video_path=clip_src_path,
                slice_words=clip_words,
                candidate=clip,
                slice_duration=sec_dur,
                user_focus=effective_focus,
                allow_reject=(len(clips) > 2),
            )
            if not verdict.get("keep", True):
                reason = verdict.get("reject_reason") or f"low refined score ({verdict.get('virality_score')})"
                logger.info("[Stage2Judge] Dropped weak candidate clip %d: %s", idx, reason)
                report_step("processing_clip", f"Filtered out weak candidate #{idx}: {reason}", step_inc=4)
                return None

            clip_start = verdict["start"]
            clip_end = verdict["end"]
            clip_dur = round(max(1.0, clip_end - clip_start), 2)
            clip = {
                **clip,
                "title": verdict["title"],
                "virality_score": verdict["virality_score"],
                "hook_type": verdict["hook_type"],
                "hook_rationale": verdict["hook_rationale"],
                "start_time": clip_start,
                "end_time": clip_end,
                "duration": clip_dur,
            }

        # Re-lock caption timestamps directly onto the exact `[clip_start, clip_end]` audio cut
        # (eliminates long-file .ogg Opus drift & AssemblyAI 150-300ms early onset bias)
        if burn_subtitles and clip_src_path and clip_dur <= 90.0:
            exact_words = transcribe_exact_clip_audio(clip_src_path, clip_start, clip_end)
            if len(exact_words) >= 3:
                clip_words = exact_words

        ass_path = str(clips_dir / f"{clip_prefix}_subtitles.ass")
        srt_path = str(clips_dir / f"{clip_prefix}_subtitles.srt")
        thumb_path = str(clips_dir / f"{clip_prefix}_thumb.jpg")
        final_video_path = str(clips_dir / f"clip_{idx}.mp4")
        generate_srt_subtitles(clip_words, clip_start, clip_end, srt_path)

        # Build niche-aware SEO pack + short mobile-CTR thumbnail hook upfront
        snippet_words = [
            w["text"] for w in clip_words
            if w.get("start", 0) >= clip_start * 1000 and w.get("end", 0) <= clip_end * 1000
        ]
        transcript_snippet = " ".join(snippet_words[:140])
        camp_ctx = (campaign or {}).get("title") or ""
        camp_req_tags = (campaign or {}).get("required_hashtags") or []
        camp_wm_path = (campaign or {}).get("watermark_path")
        if camp_wm_path and not os.path.isfile(str(camp_wm_path)):
            camp_wm_path = None

        if campaign and visual_rule_check and clip_src_path:
            compliance = check_campaign_compliance(
                video_path=clip_src_path,
                start_s=clip_start,
                end_s=clip_end,
                transcript_text=transcript_snippet,
                campaign=campaign,
            )
            if not compliance.get("compliant", True):
                logger.warning(
                    "[VOD CampaignCheck] Clip %d flagged non-compliant (%s): %s",
                    idx,
                    campaign.get("title"),
                    compliance.get("reason"),
                )
        else:
            compliance = None

        seo_pack = build_creator_seo_pack(
            clip_title=clip["title"],
            hook_type=clip["hook_type"],
            virality_score=clip["virality_score"],
            transcript_snippet=transcript_snippet,
            source_title=source_title,
            hook_rationale=clip.get("hook_rationale", ""),
            aspect_ratio=aspect_ratio,
            campaign_context=camp_ctx,
            required_hashtags=camp_req_tags,
        )
        thumb_hook = seo_pack.get("thumbnail_hook") or clip["title"]

        if aspect_ratio == "gaming_split":
            # Zero-intermediate single-pass Gaming Split:
            # 1) Direct ~4fps frame pipe + M4 GPU (MPS) facecam & shot timeline (~2s)
            # 2) Subtitle generation + clean in-memory thumbnail (~0.3s)
            # 3) Direct single-pass VideoToolbox render straight from source video (~7s)
            report_step(
                "tracking",
                f"Sampling clip {idx} & detecting streamer facecam ({clip_start}s - {clip_end}s)...",
            )
            plan = analyze_gaming_split_direct(
                video_path=clip_src_path,
                start_s=clip_start,
                end_s=clip_end,
                frame_w=clip_w,
                frame_h=clip_h,
                idx=idx,
                tracker=local_tracker,
                use_gemini_fallback=True,
                custom_box=facecam_box,
            )
            chunk_meta = plan["chunk_meta"]
            report_step("tracking", f"Locked gaming split layout for clip {idx}.", step_inc=2)

            generated_ass = generate_subtitles(
                words=clip_words,
                clip=clip,
                idx=idx,
                framing_meta=chunk_meta,
                aspect_ratio=aspect_ratio,
                video_width=clip_w,
                video_height=clip_h,
                work_dir=work_dir,
                audio_source_path=clip_src_path,
                hook_title=thumb_hook,
            )
            shutil.copy2(generated_ass, ass_path)
            sub_file = generated_ass if burn_subtitles else None

            preview_frame = plan.pop("preview_frame", None)
            generate_hook_thumbnail(
                clip_src_path,
                thumb_path,
                hook_text=thumb_hook,
                virality_score=clip["virality_score"],
                timestamp_s=min(2.0, clip_dur / 2.0),
                aspect_ratio=aspect_ratio,
                preloaded_frame=preview_frame,
                seam_y=plan["top_h"],
            )

            report_step(
                "rendering",
                f"Rendering gaming split{' & burning subtitles' if sub_file else ''} for clip {idx}...",
            )
            render_gaming_split_plan(
                clip_file=clip_src_path,
                idx=idx,
                plan=plan,
                out_path=final_video_path,
                sub_file=sub_file,
                fonts_dir=fonts_dir_str,
                include_audio=True,
                use_gpu=False,
                start_s=clip_start,
                end_s=clip_end,
                watermark_path=camp_wm_path,
            )

            if sub_file and sub_file != ass_path and os.path.exists(sub_file):
                try:
                    os.remove(sub_file)
                except OSError:
                    pass
            report_step("rendering", f"Finished rendering clip {idx}.", step_inc=1)
        elif aspect_ratio == "original":
            # Zero-intermediate single-pass direct render from source video
            chunk_meta = [{"start_ms": 0, "end_ms": clip_dur * 1000, "flag": "ORIGINAL"}]
            generated_ass = generate_subtitles(
                words=clip_words,
                clip=clip,
                idx=idx,
                framing_meta=chunk_meta,
                aspect_ratio=aspect_ratio,
                video_width=clip_w,
                video_height=clip_h,
                work_dir=work_dir,
                audio_source_path=clip_src_path,
                hook_title=thumb_hook,
            )
            shutil.copy2(generated_ass, ass_path)
            sub_file = generated_ass if burn_subtitles else None
            report_step("tracking", f"Prepared original framing for clip {idx}.", step_inc=2)

            report_step(
                "rendering",
                f"Rendering clip {idx} ({clip_start}s - {clip_end}s)...",
            )
            render_original_clip_direct(
                input_file=clip_src_path,
                start_s=clip_start,
                end_s=clip_end,
                out_file=final_video_path,
                idx=idx,
                sub_file=sub_file,
                fonts_dir=fonts_dir_str,
                use_gpu=False,
                watermark_path=camp_wm_path,
            )
            # Grab thumbnail from clean source video (before burning subtitles) to avoid overlapping captions
            generate_hook_thumbnail(
                clip_src_path,
                thumb_path,
                hook_text=thumb_hook,
                virality_score=clip["virality_score"],
                timestamp_s=clip_start + min(2.0, clip_dur / 2.0),
                aspect_ratio=aspect_ratio,
            )
            if sub_file and sub_file != ass_path and os.path.exists(sub_file):
                try:
                    os.remove(sub_file)
                except OSError:
                    pass
            report_step("rendering", f"Finished rendering clip {idx}.", step_inc=1)
        else:
            # 3a. Fast hybrid-seek hardware-accelerated segment extraction (required for Fast-ASD/TalkNet)
            report_step(
                "extracting",
                f"Extracting segment for clip {idx} ({clip_start}s - {clip_end}s)...",
            )
            ext_vid = extract_segment(clip_src_path, clip, idx, work_dir=work_dir, use_gpu=False)
            report_step("extracting", f"Extracted segment for clip {idx}.", step_inc=1)

            # 3b. Framing: 9:16 portrait active speaker tracking
            report_step(
                "tracking",
                f"Running Fast-ASD active speaker tracking & adaptive framing for clip {idx}...",
            )
            trk_vid, chunk_meta = track_speaker_and_frame(
                clip_file=ext_vid,
                idx=idx,
                clip=clip,
                words=clip_words,
                work_dir=work_dir,
                tracker=local_tracker,
                use_gpu=False,
            )
            report_step("tracking", f"Completed framing for clip {idx}.", step_inc=1)

            generated_ass = generate_subtitles(
                words=clip_words,
                clip=clip,
                idx=idx,
                framing_meta=chunk_meta,
                aspect_ratio=aspect_ratio,
                video_width=clip_w,
                video_height=clip_h,
                work_dir=work_dir,
                audio_source_path=clip_src_path,
                hook_title=thumb_hook,
            )
            shutil.copy2(generated_ass, ass_path)
            sub_file = generated_ass if burn_subtitles else None

            generate_hook_thumbnail(
                trk_vid,
                thumb_path,
                hook_text=thumb_hook,
                virality_score=clip["virality_score"],
                timestamp_s=min(2.0, clip_dur / 2.0),
                aspect_ratio=aspect_ratio,
            )

            report_step(
                "rendering",
                f"Merging audio and burning subtitles for clip {idx}...",
            )
            merge_and_cleanup(
                tracked_vid=trk_vid,
                extract_vid=ext_vid,
                sub_file=sub_file,
                idx=idx,
                work_dir=work_dir,
                use_gpu=False,
                fonts_dir=fonts_dir_str,
                watermark_path=camp_wm_path,
            )
            report_step("rendering", f"Finished rendering clip {idx}.", step_inc=1)

        with progress_lock:
            progress_state["completed"] += 1
            done_n = progress_state["completed"]
        report_step(
            "rendering",
            f"Completed clip {idx} ({done_n}/{len(clips)} done).",
            step_inc=1,
        )

        return {
            "id": f"{task_id}_{idx}",
            "index": idx,
            "title": clip["title"],
            "start_time": clip_start,
            "end_time": clip_end,
            "duration": clip_dur,
            "virality_score": clip["virality_score"],
            "hook_type": clip["hook_type"],
            "hook_rationale": clip["hook_rationale"],
            "video_path": final_video_path,
            "thumbnail_path": thumb_path,
            "ass_path": ass_path,
            "srt_path": srt_path,
            "seo_pack": seo_pack,
        }

    default_workers = 4 if aspect_ratio in ("gaming_split", "original") else 2
    max_workers = max(1, min(len(clips), int(os.environ.get("CLIPPEDAI_CLIP_WORKERS", str(default_workers)))))

    if max_workers == 1:
        for idx, clip in enumerate(clips, start=1):
            res = _process_single_clip(idx, clip)
            if res is not None:
                processed_clips.append(res)
    else:
        report(
            "processing_clip",
            f"Processing {len(clips)} clips in parallel ({max_workers} workers)...",
            55,
        )
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_process_single_clip, idx, clip): idx
                for idx, clip in enumerate(clips, start=1)
            }
            for fut in as_completed(futures):
                res = fut.result()
                if res is not None:
                    processed_clips.append(res)

    if not processed_clips:
        raise RuntimeError("All candidate clips were filtered out as low-retention or non-viral.")

    processed_clips.sort(key=lambda c: (-int(c.get("virality_score") or 0), c["index"]))
    for new_idx, c in enumerate(processed_clips, start=1):
        c["index"] = new_idx

    elapsed_time = round(time.time() - start_time, 1)
    report("exporting", f"Rendered {len(processed_clips)} clip(s) in {elapsed_time}s; saving to Library...", 98)

    return {
        "task_id": task_id,
        "source_title": source_title,
        "video_path": video_path,
        "aspect_ratio": aspect_ratio,
        "clip_video": clip_video,
        "total_duration": total_dur,
        "elapsed_seconds": elapsed_time,
        "clips": processed_clips,
    }
