"""Stage 5b: FFmpeg clip cutting, 9:16 reframing, ASS burn-in, sparse SFX mixing, and H.264 export."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import List, Literal, Optional, Sequence

import config
from src.analyzer import ClipPlan, SfxCue
from src.captions import generate_ass_subtitles
from src.ingest import preflight_check_ffmpeg, probe_video
from src.reframe import build_reframe_filter, compute_reframe_plan

logger = logging.getLogger(__name__)


def _resolve_valid_sfx(
    cues: Sequence[SfxCue],
    clip_start: float,
    clip_duration: float,
    sfx_dir: Path = config.SFX_DIR,
) -> List[tuple[Path, int, float]]:
    """Resolve up to MAX_SFX_CUES existing SFX WAVs as (path, delay_ms, volume)."""
    resolved: List[tuple[Path, int, float]] = []
    for cue in list(cues)[: config.MAX_SFX_CUES]:
        wav_path = sfx_dir / f"{cue.type}.wav"
        if not wav_path.exists():
            logger.warning(
                "SFX file missing (%s) — skipping '%s' cue at %.2fs without crashing.",
                wav_path,
                cue.type,
                cue.timestamp,
            )
            continue
        rel_sec = cue.timestamp - clip_start
        if rel_sec < 0.0 or rel_sec > clip_duration:
            logger.warning(
                "SFX cue '%s' at %.2fs is outside clip range — skipping.",
                cue.type,
                cue.timestamp,
            )
            continue
        delay_ms = max(0, int(round(rel_sec * 1000)))
        resolved.append((wav_path, delay_ms, min(max(cue.volume, 0.0), 1.0)))
    return resolved


def render_clip(
    source_video: Path,
    clip: ClipPlan,
    output_dir: Path,
    preset_name: str = "clean",
    no_face_fallback: Optional[Literal["blurred_bg", "center"]] = None,
    enable_tracking: bool = True,
) -> Path:
    """Cut, reframe to 1080x1920, burn captions + hook banner, mix sparse SFX, and export web-ready MP4."""
    preflight_check_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = probe_video(source_video)
    clip_start = max(0.0, clip.start)
    clip_end = min(meta.duration, clip.end)
    clip_duration = max(0.5, clip_end - clip_start)

    # 1. Generate ASS subtitles
    ass_path = output_dir / f"{clip.clip_id}.ass"
    generate_ass_subtitles(clip, ass_path, preset_name=preset_name)

    # 2. Compute 9:16 reframe plan (only for this clip range)
    reframe_plan = compute_reframe_plan(
        video_path=source_video,
        start=clip_start,
        end=clip_end,
        src_w=meta.width,
        src_h=meta.height,
        no_face_fallback=no_face_fallback,
        enable_tracking=enable_tracking,
    )
    video_filter, v_label = build_reframe_filter(reframe_plan, ass_path=ass_path)

    # 3. Resolve sparse SFX cues (graceful skip if missing)
    sfx_items = _resolve_valid_sfx(clip.sfx_cues, clip_start=clip_start, clip_duration=clip_duration)

    # Build FFmpeg command
    cmd: List[str] = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{clip_start:.3f}",
        "-t",
        f"{clip_duration:.3f}",
        "-i",
        str(source_video),
    ]

    for wav_path, _, _ in sfx_items:
        cmd.extend(["-i", str(wav_path)])

    filter_parts: List[str] = [video_filter]
    if sfx_items:
        mix_inputs = ["[0:a]"]
        for i, (_, delay_ms, volume) in enumerate(sfx_items, start=1):
            label = f"[sfx{i}]"
            filter_parts.append(
                f"[{i}:a]volume={volume:.2f},adelay={delay_ms}|{delay_ms}{label}"
            )
            mix_inputs.append(label)
        n_inputs = len(mix_inputs)
        # Keep primary speech dominant with normalize=0 so speech level doesn't drop.
        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={n_inputs}:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        audio_map = "[aout]"
    else:
        audio_map = "0:a"

    filter_complex = ";".join(filter_parts)
    output_mp4 = output_dir / f"{clip.clip_id}.mp4"

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            v_label,
            "-map",
            audio_map,
            "-c:v",
            "libx264",
            "-preset",
            config.VIDEO_PRESET,
            "-crf",
            str(config.VIDEO_CRF),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            config.AUDIO_BITRATE,
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4),
        ]
    )

    logger.info("Rendering %s (%.2fs - %.2fs, preset=%s)...", clip.clip_id, clip_start, clip_end, preset_name)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg render failed for {clip.clip_id}:\n{result.stderr[-1500:]}"
        )

    logger.info("Rendered final clip -> %s", output_mp4)
    return output_mp4
