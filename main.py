"""CLI entry point for the AI Video Clipping Engine.

Examples:
    # Full pipeline run (URL or local MP4)
    python main.py --input path/to/video.mp4 --max-clips 4 --preset clean

    # Re-render all edited clips without calling AI APIs
    python main.py --rerender outputs/<slug>/clips_plan.json

    # Re-render a single edited clip
    python main.py --rerender outputs/<slug>/clips_plan.json --clip-id clip_02
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

import config
from src.analyzer import analyze_transcript, load_clips_plan, save_clips_plan
from src.energy import detect_energy_spikes, extract_audio_wav
from src.ingest import ingest_video, is_url, preflight_check_ffmpeg, slugify
from src.renderer import render_clip
from src.transcribe import transcribe_audio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ai-clipper")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-clipper",
        description="Automated long-form to 9:16 vertical short-form video clipping pipeline.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--input",
        dest="input_source",
        help="Local MP4 path or YouTube URL to analyze and clip.",
    )
    mode.add_argument(
        "--rerender",
        dest="rerender_plan",
        help="Path to an edited clips_plan.json to re-render without calling AI APIs.",
    )

    parser.add_argument(
        "--clip-id",
        default=None,
        help="Optional clip_id (e.g., clip_02) when using --rerender.",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=config.DEFAULT_MAX_CLIPS,
        help=f"Maximum number of clips to select (default: {config.DEFAULT_MAX_CLIPS}).",
    )
    parser.add_argument(
        "--preset",
        default="clean",
        choices=sorted(config.CAPTION_PRESETS.keys()),
        help="Caption styling preset (default: clean).",
    )
    parser.add_argument(
        "--no-face-fallback",
        default=config.DEFAULT_NO_FACE_FALLBACK,
        choices=["blurred_bg", "center"],
        help=f"Fallback layout when no face is detected (default: {config.DEFAULT_NO_FACE_FALLBACK}).",
    )
    parser.add_argument(
        "--transcriber",
        default=config.DEFAULT_TRANSCRIBER,
        choices=["groq", "deepgram"],
        help="Cloud transcription provider (default: groq).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional ISO language hint (e.g., en, hi). Omit for auto-detect.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output base directory (default: outputs/).",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Disable face tracking and always use the fallback layout.",
    )
    return parser


def _run_full_pipeline(args: argparse.Namespace) -> int:
    preflight_check_ffmpeg()

    base_out = Path(args.output_dir) if args.output_dir else config.OUTPUTS_DIR
    # Preliminary workspace slug; updated once video is probed.
    temp_work_dir = base_out / "_work"
    meta = ingest_video(args.input_source, work_dir=temp_work_dir)

    video_out_dir = base_out / meta.slug
    video_out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 2: Extract mono 16 kHz audio, detect energy spikes, transcribe
    audio_wav = video_out_dir / "audio_16k.wav"
    extract_audio_wav(meta.path, audio_wav)
    spikes = detect_energy_spikes(audio_wav)
    transcript = transcribe_audio(
        audio_wav,
        provider=args.transcriber,
        language_hint=args.language,
    )

    # Stage 3: Gemini Flash viral scoring + sentence-boundary snapping
    plan = analyze_transcript(
        transcript=transcript,
        energy_spikes=spikes,
        source_video=str(meta.path),
        video_duration=meta.duration,
        max_clips=args.max_clips,
    )
    plan_path = save_clips_plan(plan, video_out_dir / "clips_plan.json")
    logger.info("Editable clip plan written to: %s", plan_path)

    # Stages 4 & 5: Reframe + render each selected clip
    rendered: List[Path] = []
    for clip in plan.clips:
        out_mp4 = render_clip(
            source_video=meta.path,
            clip=clip,
            output_dir=video_out_dir,
            preset_name=args.preset,
            no_face_fallback=args.no_face_fallback,
            enable_tracking=not args.no_tracking,
        )
        rendered.append(out_mp4)

    logger.info("Done! Rendered %d clip(s) into %s", len(rendered), video_out_dir)
    for p in rendered:
        logger.info("  -> %s", p)
    return 0


def _run_rerender(args: argparse.Namespace) -> int:
    preflight_check_ffmpeg()

    plan_path = Path(args.rerender_plan).expanduser().resolve()
    plan = load_clips_plan(plan_path)
    out_dir = plan_path.parent

    # Re-use local source video; re-download only if source_video is a URL.
    if is_url(plan.source_video):
        meta = ingest_video(plan.source_video, work_dir=out_dir / "_work")
        source_path = meta.path
    else:
        source_path = Path(plan.source_video).expanduser().resolve()
        if not source_path.exists():
            raise FileNotFoundError(
                f"Source video referenced in {plan_path} not found: {source_path}"
            )

    clips_to_render = plan.clips
    if args.clip_id:
        clips_to_render = [c for c in plan.clips if c.clip_id == args.clip_id]
        if not clips_to_render:
            available = ", ".join(c.clip_id for c in plan.clips)
            raise ValueError(
                f"clip_id '{args.clip_id}' not found in {plan_path}. Available: {available}"
            )

    logger.info(
        "Re-rendering %d clip(s) from %s (skipping all AI API calls)...",
        len(clips_to_render),
        plan_path.name,
    )
    rendered: List[Path] = []
    for clip in clips_to_render:
        out_mp4 = render_clip(
            source_video=source_path,
            clip=clip,
            output_dir=out_dir,
            preset_name=args.preset,
            no_face_fallback=args.no_face_fallback,
            enable_tracking=not args.no_tracking,
        )
        rendered.append(out_mp4)

    logger.info("Re-render complete! Generated %d clip(s):", len(rendered))
    for p in rendered:
        logger.info("  -> %s", p)
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.rerender_plan:
            return _run_rerender(args)
        return _run_full_pipeline(args)
    except Exception as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
