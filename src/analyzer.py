"""Stage 3: Viral moment scoring via Gemini Flash with Pydantic v2 schema and sentence-boundary snapping."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import List, Literal, Sequence

from pydantic import BaseModel, Field, field_validator, model_validator

import config
from src.energy import EnergySpike
from src.transcribe import TranscriptResult, WordTimestamp, _retry_with_backoff

logger = logging.getLogger(__name__)

_SENTENCE_END_RE = re.compile(r"[.!?।]+[\"'”’\)\]]*$")


# ---------------------------------------------------------------------------
# Editable clips_plan.json Data Contract (Pydantic v2)
# ---------------------------------------------------------------------------
class CaptionWord(BaseModel):
    """Word-level caption entry aligned to source video time."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_order(self) -> "CaptionWord":
        if self.end < self.start:
            self.end = self.start
        return self


class SfxCue(BaseModel):
    """Single sparse sound-effect cue."""

    timestamp: float = Field(ge=0.0)
    type: Literal["riser", "pop", "whoosh"]
    volume: float = Field(default=config.DEFAULT_SFX_VOLUME, ge=0.0, le=1.0)


class ClipPlan(BaseModel):
    """Single selected viral clip arc."""

    clip_id: str
    title: str
    viral_score: int = Field(ge=0, le=100)
    reason: str
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    hook_text: str
    hook_duration: float = Field(default=config.DEFAULT_HOOK_DURATION, ge=1.0, le=6.0)
    sfx_cues: List[SfxCue] = Field(default_factory=list, max_length=config.MAX_SFX_CUES)
    captions: List[CaptionWord] = Field(default_factory=list)

    @field_validator("hook_text")
    @classmethod
    def _limit_hook_words(cls, v: str) -> str:
        words = v.strip().split()
        if len(words) > 10:
            return " ".join(words[:10])
        return v.strip()

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ClipPlan":
        if self.end <= self.start:
            raise ValueError(f"Clip end ({self.end}) must be greater than start ({self.start}).")
        return self


class ClipsPlan(BaseModel):
    """Top-level editable clips_plan.json schema."""

    source_video: str
    language: Literal["en", "hinglish", "hi"] = "en"
    clips: List[ClipPlan]


# Internal LLM response schema (before captions & boundary snapping are applied)
class _LLMClipCandidate(BaseModel):
    title: str
    viral_score: int = Field(ge=0, le=100)
    reason: str
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    hook_text: str
    hook_duration: float = Field(default=config.DEFAULT_HOOK_DURATION, ge=1.0, le=6.0)
    sfx_cues: List[SfxCue] = Field(default_factory=list)


class _LLMAnalysisResponse(BaseModel):
    clips: List[_LLMClipCandidate]


# ---------------------------------------------------------------------------
# Sentence-Boundary Snapping
# ---------------------------------------------------------------------------
def detect_sentence_boundaries(words: Sequence[WordTimestamp]) -> List[tuple[int, int]]:
    """Return list of (start_word_idx, end_word_idx) spans representing full sentences."""
    if not words:
        return []

    sentences: List[tuple[int, int]] = []
    sent_start = 0
    for i, w in enumerate(words):
        if _SENTENCE_END_RE.search(w.word.strip()):
            sentences.append((sent_start, i))
            sent_start = i + 1

    if sent_start < len(words):
        sentences.append((sent_start, len(words) - 1))

    return sentences


def snap_clip_boundaries(
    raw_start: float,
    raw_end: float,
    words: Sequence[WordTimestamp],
    video_duration: float,
    padding: float = config.DEFAULT_BREATHING_PADDING,
) -> tuple[float, float, List[CaptionWord]]:
    """Snap raw timestamps to nearest full sentence boundaries with natural breathing padding."""
    if not words:
        s = max(0.0, round(raw_start, 3))
        e = min(video_duration, round(raw_end, 3))
        return s, max(e, s + 0.1), []

    sentences = detect_sentence_boundaries(words)
    # Snap start to sentence start closest to raw_start
    best_start_sent_idx = min(
        range(len(sentences)),
        key=lambda idx: abs(words[sentences[idx][0]].start - raw_start),
    )
    # Snap end to sentence end closest to raw_end (never before snapped start sentence)
    valid_end_indices = range(best_start_sent_idx, len(sentences))
    best_end_sent_idx = min(
        valid_end_indices,
        key=lambda idx: abs(words[sentences[idx][1]].end - raw_end),
    )

    first_word_idx = sentences[best_start_sent_idx][0]
    last_word_idx = sentences[best_end_sent_idx][1]

    snapped_start = max(0.0, words[first_word_idx].start - padding)
    snapped_end = min(video_duration, words[last_word_idx].end + padding)

    # Round cleanly to 2 decimal places for human-friendly JSON editing.
    snapped_start = round(snapped_start, 2)
    snapped_end = round(max(snapped_end, snapped_start + 0.5), 2)

    captions = [
        CaptionWord(word=w.word, start=round(w.start, 3), end=round(w.end, 3))
        for w in words[first_word_idx : last_word_idx + 1]
    ]
    return snapped_start, snapped_end, captions


# ---------------------------------------------------------------------------
# Transcript Chunking & Deduplication
# ---------------------------------------------------------------------------
def chunk_words(
    words: Sequence[WordTimestamp],
    max_words: int = config.CHUNK_MAX_WORDS,
    overlap_seconds: float = config.CHUNK_OVERLAP_SECONDS,
) -> List[List[WordTimestamp]]:
    """Split long transcripts into overlapping chunks to stay within LLM context limits."""
    if not words:
        return []
    if len(words) <= max_words:
        return [list(words)]

    chunks: List[List[WordTimestamp]] = []
    start_idx = 0
    while start_idx < len(words):
        end_idx = min(start_idx + max_words, len(words))
        chunks.append(list(words[start_idx:end_idx]))
        if end_idx >= len(words):
            break
        cutoff_time = words[end_idx - 1].end - overlap_seconds
        next_idx = end_idx
        while next_idx > start_idx and words[next_idx - 1].start > cutoff_time:
            next_idx -= 1
        start_idx = next_idx if next_idx > start_idx else end_idx
    return chunks


def _iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter == 0.0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def deduplicate_clips(clips: List[ClipPlan], max_clips: int) -> List[ClipPlan]:
    """Keep top-scoring non-overlapping clips (IoU <= 0.35), sorted by viral_score desc."""
    ranked = sorted(clips, key=lambda c: c.viral_score, reverse=True)
    kept: List[ClipPlan] = []
    for clip in ranked:
        if any(_iou(clip.start, clip.end, k.start, k.end) > 0.35 for k in kept):
            continue
        kept.append(clip)
        if len(kept) >= max_clips:
            break
    # Assign stable clip IDs in ranked order.
    final: List[ClipPlan] = []
    for i, clip in enumerate(kept, start=1):
        final.append(clip.model_copy(update={"clip_id": f"clip_{i:02d}"}))
    return final


# ---------------------------------------------------------------------------
# Gemini Flash Viral Scoring
# ---------------------------------------------------------------------------
def _format_transcript_lines(words: Sequence[WordTimestamp]) -> str:
    """Format word timestamps as compact timestamped sentence lines for the prompt."""
    sentences = detect_sentence_boundaries(words)
    lines: List[str] = []
    for s_idx, e_idx in sentences:
        t0 = words[s_idx].start
        t1 = words[e_idx].end
        text = " ".join(w.word for w in words[s_idx : e_idx + 1])
        lines.append(f"[{t0:.2f}s - {t1:.2f}s] {text}")
    return "\n".join(lines)


def _format_spikes(spikes: Sequence[EnergySpike], t_min: float, t_max: float) -> str:
    local = [s for s in spikes if t_min <= s.timestamp <= t_max]
    if not local:
        return "None detected in this segment."
    return "\n".join(f"- {s.timestamp:.2f}s (ratio {s.rms_ratio:.2f}x baseline)" for s in local[:40])


def _build_prompt(
    transcript_block: str,
    spikes_block: str,
    max_clips: int,
    language: str,
) -> str:
    return f"""You are a short-form viral video editor selecting self-contained clips for Instagram Reels, YouTube Shorts, and TikTok.

Language detected: {language} (preserve English / Romanized Hinglish wording in hook_text).

Select up to {max_clips} of the strongest self-contained viral arcs from the transcript below.
Rules:
- Each clip must be between {int(config.MIN_CLIP_DURATION)} and {int(config.MAX_CLIP_DURATION)} seconds long.
- Start on a strong hook, curiosity gap, tension, or contrarian claim; end cleanly on a payoff or punchline.
- Use the audio energy spikes (laughter, emphasis, excitement) alongside the text to rank viral_score (0–100).
- `hook_text`: one punchy opening line (MAX 10 words).
- `hook_duration`: between 3.0 and 4.0 seconds.
- `sfx_cues`: SPARSE! Strictly 2–4 cues per clip max (only real beats, never on every cut). Allowed types: "riser", "pop", "whoosh". Volume between 0.20 and 0.30. Every timestamp must lie inside [start, end].

AUDIO ENERGY SPIKES (loudness peaks vs rolling baseline):
{spikes_block}

TIMESTAMPED TRANSCRIPT:
{transcript_block}
"""


def _call_gemini_chunk(
    prompt: str,
    model: str = config.DEFAULT_GEMINI_MODEL,
) -> _LLMAnalysisResponse:
    """Invoke Gemini Flash via google-genai with Pydantic structured JSON output."""
    api_key = config.get_secret("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to .env or Google Colab Secrets."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "google-genai package is required. Install with: pip install google-genai"
        ) from exc

    client = genai.Client(api_key=api_key)

    def _call() -> str:
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_LLMAnalysisResponse,
                temperature=0.4,
            ),
        )
        return resp.text or ""

    raw_text = _retry_with_backoff(_call, label=f"Gemini Flash ({model})")
    return _LLMAnalysisResponse.model_validate_json(raw_text)


def analyze_transcript(
    transcript: TranscriptResult,
    energy_spikes: Sequence[EnergySpike],
    source_video: str,
    video_duration: float,
    max_clips: int = config.DEFAULT_MAX_CLIPS,
    model: str = config.DEFAULT_GEMINI_MODEL,
) -> ClipsPlan:
    """Run viral moment scoring, snap boundaries to full sentences, and return ClipsPlan."""
    chunks = chunk_words(transcript.words)
    if not chunks:
        raise ValueError("Transcript contains no word timestamps to analyze.")

    candidates: List[ClipPlan] = []
    for idx, chunk in enumerate(chunks, start=1):
        t_min, t_max = chunk[0].start, chunk[-1].end
        logger.info("Analyzing chunk %d/%d (%.1fs - %.1fs)...", idx, len(chunks), t_min, t_max)
        prompt = _build_prompt(
            transcript_block=_format_transcript_lines(chunk),
            spikes_block=_format_spikes(energy_spikes, t_min, t_max),
            max_clips=max_clips,
            language=transcript.language,
        )
        llm_res = _call_gemini_chunk(prompt, model=model)

        for cand in llm_res.clips:
            snapped_start, snapped_end, captions = snap_clip_boundaries(
                raw_start=cand.start,
                raw_end=cand.end,
                words=transcript.words,
                video_duration=video_duration,
            )
            # Clamp SFX cues inside snapped range and cap strictly to MAX_SFX_CUES.
            safe_sfx = [
                SfxCue(
                    timestamp=round(min(max(c.timestamp, snapped_start), snapped_end), 2),
                    type=c.type,
                    volume=round(min(max(c.volume, 0.0), 1.0), 2),
                )
                for c in cand.sfx_cues[: config.MAX_SFX_CUES]
            ]
            candidates.append(
                ClipPlan(
                    clip_id="clip_00",
                    title=cand.title.strip(),
                    viral_score=cand.viral_score,
                    reason=cand.reason.strip(),
                    start=snapped_start,
                    end=snapped_end,
                    hook_text=cand.hook_text,
                    hook_duration=round(cand.hook_duration, 2),
                    sfx_cues=safe_sfx,
                    captions=captions,
                )
            )

    deduped = deduplicate_clips(candidates, max_clips=max_clips)
    lang = transcript.language if transcript.language in ("en", "hinglish", "hi") else "en"
    return ClipsPlan(source_video=source_video, language=lang, clips=deduped)  # type: ignore[arg-type]


def save_clips_plan(plan: ClipsPlan, output_path: Path) -> Path:
    """Write ClipsPlan to human-readable JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(plan.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Saved clips plan to %s", output_path)
    return output_path


def load_clips_plan(plan_path: Path) -> ClipsPlan:
    """Load and validate an existing clips_plan.json file."""
    if not plan_path.exists():
        raise FileNotFoundError(f"clips_plan.json not found: {plan_path}")
    return ClipsPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
