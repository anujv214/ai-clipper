"""Stage 1: Video ingestion via local MP4 or yt-dlp with ffprobe validation."""

from __future__ import annotations

import json
import logging
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Validated metadata extracted via ffprobe."""

    path: Path
    slug: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    source_input: str


def _os_ffmpeg_install_hint() -> str:
    system = platform.system().lower()
    if "darwin" in system:
        return "Install FFmpeg on macOS: brew install ffmpeg"
    if "windows" in system:
        return "Install FFmpeg on Windows: winget install Gyan.FFmpeg  (or choco install ffmpeg)"
    return "Install FFmpeg on Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y ffmpeg"


def preflight_check_ffmpeg() -> None:
    """Verify both ffmpeg and ffprobe are available on PATH."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        hint = _os_ffmpeg_install_hint()
        raise EnvironmentError(
            f"Missing required system tool(s): {', '.join(missing)}.\n{hint}"
        )


def is_url(source: str) -> bool:
    """Return True if the input string looks like an HTTP(S) URL."""
    return source.strip().lower().startswith(("http://", "https://"))


def slugify(text: str, max_len: int = 48) -> str:
    """Create a filesystem-safe slug from a filename or video title."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (cleaned[:max_len].rstrip("_")) or "video"


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, _, den = rate_str.partition("/")
        try:
            d = float(den)
            return float(num) / d if d else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def probe_video(video_path: Path, source_input: Optional[str] = None) -> VideoMetadata:
    """Run ffprobe to validate duration, resolution, fps, and presence of an audio track."""
    preflight_check_ffmpeg()

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for '{video_path}': {result.stderr.strip() or 'unknown error'}"
        )

    data = json.loads(result.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if video_stream is None:
        raise ValueError(f"No video stream found in '{video_path}'.")
    if audio_stream is None:
        raise ValueError(
            f"No audio track found in '{video_path}'. An audio track is required for transcription."
        )

    try:
        duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))

    if duration <= 0:
        raise ValueError(f"Invalid video duration ({duration}s) in '{video_path}'.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video resolution ({width}x{height}) in '{video_path}'.")

    return VideoMetadata(
        path=video_path.resolve(),
        slug=slugify(video_path.stem),
        duration=duration,
        width=width,
        height=height,
        fps=round(fps, 3) if fps else 30.0,
        has_audio=True,
        source_input=source_input or str(video_path),
    )


def download_youtube(url: str, dest_dir: Path) -> Path:
    """Download a video URL as best H.264/MP4 up to 1080p using yt-dlp."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise ImportError(
            "yt-dlp is required to download YouTube URLs. Install it with: pip install yt-dlp"
        ) from exc

    dest_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(dest_dir / "%(title).60s_%(id)s.%(ext)s")

    ydl_opts = {
        "format": (
            "bestvideo[height<=1080][ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/"
            "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
            "best[height<=1080][ext=mp4]/best[height<=1080]/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": out_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    logger.info("Downloading video from URL via yt-dlp: %s", url)
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            downloaded = Path(ydl.prepare_filename(info))
            if downloaded.suffix.lower() != ".mp4":
                mp4_candidate = downloaded.with_suffix(".mp4")
                if mp4_candidate.exists():
                    downloaded = mp4_candidate
            if not downloaded.exists():
                raise FileNotFoundError(
                    f"yt-dlp finished but output file was not found: {downloaded}"
                )
            logger.info("Downloaded video to %s", downloaded)
            return downloaded
    except Exception as exc:
        msg = str(exc).lower()
        if "confirm you" in msg or "not a bot" in msg or "sign in" in msg or "cookies" in msg:
            raise RuntimeError(
                "YouTube blocked automated download from this server/IP (sign-in/bot check required).\n"
                "Fix: Upload the video as a local .mp4 file instead (in Colab, check UPLOAD_MP4 in Cell 4 "
                "or upload via the Files panel) and pass the local .mp4 path as --input."
            ) from exc
        raise


def ingest_video(source: str, work_dir: Path) -> VideoMetadata:
    """Accept a local MP4 path or YouTube URL and return validated VideoMetadata."""
    preflight_check_ffmpeg()
    source = source.strip()

    if is_url(source):
        local_path = download_youtube(source, work_dir / "downloads")
    else:
        local_path = Path(source).expanduser()
        if not local_path.exists():
            raise FileNotFoundError(f"Local video file not found: {local_path}")

    meta = probe_video(local_path, source_input=source)
    logger.info(
        "Validated video '%s': %.1fs, %dx%d @ %.2f fps",
        meta.path.name,
        meta.duration,
        meta.width,
        meta.height,
        meta.fps,
    )
    return meta
