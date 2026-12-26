"""Stage 2b: Cloud audio transcription with word-level timestamps (Groq Whisper default, Deepgram optional)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, List, Literal, TypeVar

from pydantic import BaseModel, Field

import config

logger = logging.getLogger(__name__)

T = TypeVar("T")


class WordTimestamp(BaseModel):
    """Single transcribed word aligned to source video time."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class TranscriptResult(BaseModel):
    """Full transcript with language tag and word-level timestamps."""

    language: str = "en"
    text: str
    words: List[WordTimestamp]


def _retry_with_backoff(
    fn: Callable[[], T],
    max_retries: int = config.MAX_API_RETRIES,
    base_delay: float = config.API_RETRY_BASE_SECONDS,
    label: str = "API call",
) -> T:
    """Retry transient 429 / 5xx API failures with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_retryable = any(
                token in msg for token in ("429", "rate limit", "500", "502", "503", "504", "timeout", "temporarily")
            )
            if not is_retryable or attempt == max_retries:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.1fs...",
                label,
                attempt,
                max_retries,
                exc,
                delay,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def transcribe_with_groq(
    audio_path: Path,
    model: str = config.DEFAULT_GROQ_WHISPER_MODEL,
    language_hint: str | None = None,
) -> TranscriptResult:
    """Transcribe audio via Groq Whisper returning word-level timestamps."""
    api_key = config.get_secret("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Add it to .env or Google Colab Secrets."
        )

    try:
        from groq import Groq
    except ImportError as exc:
        raise ImportError("groq package is required. Install with: pip install groq") from exc

    client = Groq(api_key=api_key)

    # Prompt nudges Whisper to preserve Romanized Hinglish code-switching naturally.
    hinglish_prompt = (
        "Transcribe accurately preserving English and Romanized Hinglish words as spoken. "
        "Do not translate Hindi words into English."
    )

    def _call() -> object:
        with open(audio_path, "rb") as audio_file:
            kwargs: dict = {
                "file": (audio_path.name, audio_file.read()),
                "model": model,
                "response_format": "verbose_json",
                "timestamp_granularities": ["word"],
                "prompt": hinglish_prompt,
            }
            if language_hint:
                kwargs["language"] = language_hint
            return client.audio.transcriptions.create(**kwargs)

    logger.info("Transcribing '%s' with Groq (%s)...", audio_path.name, model)
    response = _retry_with_backoff(_call, label="Groq Whisper transcription")

    raw_words = getattr(response, "words", None) or []
    words: List[WordTimestamp] = []
    for item in raw_words:
        if isinstance(item, dict):
            w_text = str(item.get("word", "")).strip()
            start = float(item.get("start", 0.0))
            end = float(item.get("end", start))
        else:
            w_text = str(getattr(item, "word", "")).strip()
            start = float(getattr(item, "start", 0.0))
            end = float(getattr(item, "end", start))
        if w_text:
            words.append(WordTimestamp(word=w_text, start=round(start, 3), end=round(max(end, start), 3)))

    detected_lang = str(getattr(response, "language", None) or language_hint or "en").lower()
    if detected_lang.startswith("hi"):
        detected_lang = "hinglish"
    elif detected_lang not in ("en", "hinglish", "hi"):
        detected_lang = "en"

    text = str(getattr(response, "text", "") or " ".join(w.word for w in words)).strip()
    logger.info("Groq returned %d word timestamps (language=%s).", len(words), detected_lang)
    return TranscriptResult(language=detected_lang, text=text, words=words)


def transcribe_with_deepgram(
    audio_path: Path,
    model: str = config.DEFAULT_DEEPGRAM_MODEL,
    language_hint: str | None = None,
) -> TranscriptResult:
    """Optional Deepgram REST adapter returning word-level timestamps."""
    import requests

    api_key = config.get_secret("DEEPGRAM_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "DEEPGRAM_API_KEY is not set. Add it to .env or use Groq (default)."
        )

    params: dict[str, str] = {
        "model": model,
        "smart_format": "true",
        "punctuate": "true",
    }
    if language_hint:
        params["language"] = language_hint
    else:
        params["detect_language"] = "true"

    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "audio/wav",
    }
    audio_bytes = audio_path.read_bytes()

    def _call() -> dict:
        resp = requests.post(
            "https://api.deepgram.com/v1/listen",
            params=params,
            headers=headers,
            data=audio_bytes,
            timeout=120,
        )
        if resp.status_code in (429, 500, 502, 503, 504):
            raise RuntimeError(f"Deepgram HTTP {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        return resp.json()

    logger.info("Transcribing '%s' with Deepgram (%s)...", audio_path.name, model)
    payload = _retry_with_backoff(_call, label="Deepgram transcription")

    channel = (payload.get("results", {}).get("channels") or [{}])[0]
    alt = (channel.get("alternatives") or [{}])[0]
    raw_words = alt.get("words") or []

    words = [
        WordTimestamp(
            word=str(w.get("punctuated_word") or w.get("word") or "").strip(),
            start=round(float(w.get("start", 0.0)), 3),
            end=round(max(float(w.get("end", 0.0)), float(w.get("start", 0.0))), 3),
        )
        for w in raw_words
        if str(w.get("punctuated_word") or w.get("word") or "").strip()
    ]
    detected_lang = str(channel.get("detected_language") or language_hint or "en").lower()
    if detected_lang.startswith("hi"):
        detected_lang = "hinglish"
    elif detected_lang not in ("en", "hinglish", "hi"):
        detected_lang = "en"

    text = str(alt.get("transcript") or " ".join(w.word for w in words)).strip()
    logger.info("Deepgram returned %d word timestamps (language=%s).", len(words), detected_lang)
    return TranscriptResult(language=detected_lang, text=text, words=words)


def transcribe_audio(
    audio_path: Path,
    provider: Literal["groq", "deepgram"] = config.DEFAULT_TRANSCRIBER,
    language_hint: str | None = None,
) -> TranscriptResult:
    """Dispatch transcription to the configured cloud provider."""
    if provider == "deepgram":
        return transcribe_with_deepgram(audio_path, language_hint=language_hint)
    if provider == "groq":
        return transcribe_with_groq(audio_path, language_hint=language_hint)
    raise ValueError(f"Unsupported transcription provider: '{provider}'")
