"""Central configuration, paths, presets, and environment loading for AI Video Clipping Engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = BASE_DIR / "assets"
FONTS_DIR: Path = ASSETS_DIR / "fonts"
SFX_DIR: Path = ASSETS_DIR / "sfx"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Ensure outputs directory exists at runtime (safe no-op if already present).
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Environment / Secrets Loading (.env + Colab Secrets)
# ---------------------------------------------------------------------------
def _load_dotenv_if_present() -> None:
    """Load variables from .env if python-dotenv is installed."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:
        # Lightweight fallback parser when python-dotenv isn't installed.
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def get_secret(name: str, default: str | None = None) -> str | None:
    """Resolve a secret from environment variables, falling back to Google Colab Secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        from google.colab import userdata  # type: ignore

        colab_val = userdata.get(name)
        if colab_val:
            os.environ[name] = colab_val
            return colab_val
    except Exception:
        pass
    return default


_load_dotenv_if_present()


# ---------------------------------------------------------------------------
# Model & Pipeline Defaults
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_TRANSCRIBER: Literal["groq", "deepgram"] = "groq"
DEFAULT_GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"
DEFAULT_DEEPGRAM_MODEL: str = "nova-2"

# Clip selection bounds
DEFAULT_MAX_CLIPS: int = 4
MIN_CLIP_DURATION: float = 20.0
MAX_CLIP_DURATION: float = 60.0
DEFAULT_BREATHING_PADDING: float = 0.22  # Within PRD 0.15–0.30s range

# Long transcript chunking
CHUNK_MAX_WORDS: int = 3500
CHUNK_OVERLAP_SECONDS: float = 30.0

# Audio & Energy spikes
AUDIO_SAMPLE_RATE: int = 16000
ENERGY_WINDOW_SECONDS: float = 0.5
ENERGY_SPIKE_PERCENTILE: float = 90.0  # Top 10% loudness peaks
ENERGY_BASELINE_WINDOW_SECONDS: float = 10.0

# Video / Reframing
OUTPUT_WIDTH: int = 1080
OUTPUT_HEIGHT: int = 1920
DEFAULT_NO_FACE_FALLBACK: Literal["blurred_bg", "center"] = "blurred_bg"
FACE_SMOOTHING_ALPHA: float = 0.18  # Lower = smoother crop window movement

# Rendering & SFX
VIDEO_CRF: int = 20
VIDEO_PRESET: str = "medium"
AUDIO_BITRATE: str = "192k"
DEFAULT_HOOK_DURATION: float = 3.5
MAX_SFX_CUES: int = 4
DEFAULT_SFX_VOLUME: float = 0.25
ALLOWED_SFX_TYPES = ("riser", "pop", "whoosh")

# Retry policy for cloud API calls
MAX_API_RETRIES: int = 3
API_RETRY_BASE_SECONDS: float = 2.0


# ---------------------------------------------------------------------------
# Caption Style Presets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CaptionPreset:
    """Visual styling parameters for ASS captions and hook banner."""

    name: str
    font_name: str = "Arial"
    font_size: int = 68
    primary_color: str = "&H00FFFFFF"  # ASS BBGGRR: crisp white
    highlight_color: str = "&H0000D7FF"  # ASS BBGGRR: warm gold/yellow
    outline_color: str = "&H00000000"  # ASS BBGGRR: black
    outline_width: float = 4.0
    shadow_depth: float = 2.0
    words_per_line: int = 4
    uppercase: bool = False
    # Safe zone margins for Reels / Shorts / TikTok (1080x1920 canvas)
    caption_margin_v: int = 380  # Above bottom UI controls
    hook_margin_v: int = 260  # Upper third, below top notch/search bar
    hook_font_size: int = 56
    hook_bg_color: str = "&H99111111"  # Semi-transparent dark pill
    hook_text_color: str = "&H00FFFFFF"


CAPTION_PRESETS: Dict[str, CaptionPreset] = {
    "clean": CaptionPreset(
        name="clean",
        font_name="DejaVu Sans",
        font_size=64,
        primary_color="&H00FFFFFF",
        highlight_color="&H0000D7FF",  # Gold accent
        outline_width=3.5,
        shadow_depth=1.5,
        words_per_line=4,
        uppercase=False,
    ),
    "bold": CaptionPreset(
        name="bold",
        font_name="DejaVu Sans",
        font_size=74,
        primary_color="&H00FFFFFF",
        highlight_color="&H0038E865",  # Vibrant green accent
        outline_width=5.0,
        shadow_depth=2.5,
        words_per_line=3,
        uppercase=True,
    ),
    "minimal": CaptionPreset(
        name="minimal",
        font_name="DejaVu Sans",
        font_size=58,
        primary_color="&H00F2F2F2",
        highlight_color="&H00FFD166",  # Soft cyan/amber
        outline_width=2.5,
        shadow_depth=1.0,
        words_per_line=5,
        uppercase=False,
    ),
}


def get_caption_preset(preset_name: str) -> CaptionPreset:
    """Return a caption preset by name, raising ValueError for unknown presets."""
    key = preset_name.strip().lower()
    if key not in CAPTION_PRESETS:
        valid = ", ".join(sorted(CAPTION_PRESETS))
        raise ValueError(f"Unknown preset '{preset_name}'. Valid presets: {valid}")
    return CAPTION_PRESETS[key]
