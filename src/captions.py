"""Stage 5a: ASS subtitle generation with active-word highlighting and upper-third hook banner."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Sequence

import config
from src.analyzer import CaptionWord, ClipPlan

logger = logging.getLogger(__name__)


def _fmt_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc."""
    s = max(0.0, seconds)
    hours = int(s // 3600)
    minutes = int((s % 3600) // 60)
    secs = int(s % 60)
    centis = int(round((s - int(s)) * 100))
    if centis >= 100:
        centis = 99
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _escape_ass_text(text: str) -> str:
    """Escape curly braces and newlines for safe ASS dialogue text."""
    return text.replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def _group_words(words: Sequence[CaptionWord], words_per_line: int) -> List[List[CaptionWord]]:
    """Chunk caption words into compact 3–5 word display lines."""
    size = max(1, words_per_line)
    return [list(words[i : i + size]) for i in range(0, len(words), size)]


def _build_ass_header(preset: config.CaptionPreset) -> str:
    return f"""[Script Info]
Title: AI Video Clipping Engine Captions
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: {config.OUTPUT_WIDTH}
PlayResY: {config.OUTPUT_HEIGHT}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{preset.font_name},{preset.font_size},{preset.primary_color},{preset.highlight_color},{preset.outline_color},&H80000000,-1,0,0,0,100,100,0,0,1,{preset.outline_width},{preset.shadow_depth},2,80,80,{preset.caption_margin_v},1
Style: Hook,{preset.font_name},{preset.hook_font_size},{preset.hook_text_color},{preset.hook_text_color},{preset.hook_bg_color},{preset.hook_bg_color},-1,0,0,0,100,100,0,0,3,18,0,8,90,90,{preset.hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def generate_ass_subtitles(
    clip: ClipPlan,
    output_ass_path: Path,
    preset_name: str = "clean",
) -> Path:
    """Write a complete .ass subtitle file for a clip with timestamps shifted relative to clip.start."""
    preset = config.get_caption_preset(preset_name)
    clip_duration = max(0.1, clip.end - clip.start)

    lines: List[str] = [_build_ass_header(preset)]

    # 1. Opening Hook Banner (upper third, inside mobile safe zones)
    hook = _escape_ass_text(clip.hook_text)
    if preset.uppercase:
        hook = hook.upper()
    if hook:
        hook_end = min(clip_duration, max(1.0, clip.hook_duration))
        # Subtle fade-in / fade-out
        hook_fx = r"{\fad(150,250)}" + hook
        lines.append(
            f"Dialogue: 1,{_fmt_ass_time(0.0)},{_fmt_ass_time(hook_end)},Hook,,0,0,0,,{hook_fx}\n"
        )

    # 2. Active-word highlighted captions (3–5 words per line)
    shifted_words: List[CaptionWord] = []
    for w in clip.captions:
        rel_start = w.start - clip.start
        rel_end = w.end - clip.start
        if rel_end <= 0.0 or rel_start >= clip_duration:
            continue
        shifted_words.append(
            CaptionWord(
                word=w.word,
                start=max(0.0, rel_start),
                end=min(clip_duration, max(rel_start + 0.05, rel_end)),
            )
        )

    groups = _group_words(shifted_words, preset.words_per_line)
    for group in groups:
        for active_idx, active_word in enumerate(group):
            ev_start = active_word.start
            # Hold active highlight until next word starts (if close) to avoid flicker.
            if active_idx + 1 < len(group):
                ev_end = max(active_word.end, group[active_idx + 1].start)
            else:
                ev_end = active_word.end
            ev_end = min(clip_duration, max(ev_start + 0.06, ev_end))

            styled_tokens: List[str] = []
            for j, token in enumerate(group):
                txt = _escape_ass_text(token.word)
                if preset.uppercase:
                    txt = txt.upper()
                if j == active_idx:
                    styled_tokens.append(
                        rf"{{\c{preset.highlight_color}\fscx108\fscy108}}{txt}{{\c{preset.primary_color}\fscx100\fscy100}}"
                    )
                else:
                    styled_tokens.append(txt)

            dialogue_text = " ".join(styled_tokens)
            lines.append(
                f"Dialogue: 0,{_fmt_ass_time(ev_start)},{_fmt_ass_time(ev_end)},Caption,,0,0,0,,{dialogue_text}\n"
            )

    output_ass_path.parent.mkdir(parents=True, exist_ok=True)
    output_ass_path.write_text("".join(lines), encoding="utf-8")
    logger.info("Generated ASS subtitles (%d caption lines) -> %s", len(groups), output_ass_path)
    return output_ass_path
