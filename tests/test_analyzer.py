"""Unit tests for Milestone 1: Pydantic v2 schema validation, chunking, and sentence-boundary snapping."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.analyzer import (
    ClipPlan,
    ClipsPlan,
    SfxCue,
    chunk_words,
    deduplicate_clips,
    detect_sentence_boundaries,
    snap_clip_boundaries,
)
from src.transcribe import WordTimestamp


def _sample_words() -> list[WordTimestamp]:
    """Three crisp sentences covering 0.5s – 11.4s (including Romanized Hinglish)."""
    tokens = [
        ("This", 0.5, 0.8),
        ("is", 0.8, 1.0),
        ("a", 1.0, 1.1),
        ("wild", 1.1, 1.5),
        ("story.", 1.5, 2.0),
        ("Matlab", 2.4, 2.8),
        ("nobody", 2.8, 3.2),
        ("expected", 3.2, 3.8),
        ("this", 3.8, 4.1),
        ("twist!", 4.1, 4.6),
        ("And", 5.0, 5.2),
        ("then", 5.2, 5.5),
        ("everything", 5.5, 6.2),
        ("changed", 6.2, 6.7),
        ("forever.", 6.7, 7.3),
    ]
    return [WordTimestamp(word=w, start=s, end=e) for w, s, e in tokens]


def test_detect_sentence_boundaries() -> None:
    words = _sample_words()
    spans = detect_sentence_boundaries(words)
    assert spans == [(0, 4), (5, 9), (10, 14)]


def test_snap_clip_boundaries_mid_sentence_with_padding() -> None:
    words = _sample_words()
    # Mid-sentence raw range: inside sentence 2 and sentence 3
    snapped_start, snapped_end, captions = snap_clip_boundaries(
        raw_start=2.9,
        raw_end=6.3,
        words=words,
        video_duration=20.0,
        padding=0.2,
    )
    # Must snap to start of sentence 2 ("Matlab" @ 2.4s - 0.2s = 2.2s)
    # and end of sentence 3 ("forever." @ 7.3s + 0.2s = 7.5s)
    assert snapped_start == pytest.approx(2.2, abs=0.01)
    assert snapped_end == pytest.approx(7.5, abs=0.01)
    assert captions[0].word == "Matlab"
    assert captions[-1].word == "forever."


def test_snap_clip_boundaries_clamps_to_video_duration() -> None:
    words = _sample_words()
    snapped_start, snapped_end, _ = snap_clip_boundaries(
        raw_start=0.05,
        raw_end=7.4,
        words=words,
        video_duration=7.35,
        padding=0.25,
    )
    assert snapped_start == pytest.approx(0.25, abs=0.01)
    assert snapped_end == 7.35

    # When padding exceeds the first word start, clamp to 0.0.
    snapped_zero, _, _ = snap_clip_boundaries(
        raw_start=0.0,
        raw_end=2.0,
        words=words,
        video_duration=7.35,
        padding=0.8,
    )
    assert snapped_zero == 0.0


def test_schema_validation_valid_plan() -> None:
    plan = ClipsPlan(
        source_video="sample.mp4",
        language="hinglish",
        clips=[
            ClipPlan(
                clip_id="clip_01",
                title="Wild twist",
                viral_score=88,
                reason="Strong curiosity gap with clear payoff.",
                start=2.2,
                end=7.5,
                hook_text="Wait till you hear this wild twist",
                hook_duration=3.5,
                sfx_cues=[
                    SfxCue(timestamp=2.2, type="pop", volume=0.25),
                    SfxCue(timestamp=5.0, type="riser", volume=0.20),
                ],
                captions=[],
            )
        ],
    )
    assert plan.clips[0].viral_score == 88
    assert len(plan.clips[0].sfx_cues) == 2


def test_schema_rejects_too_many_sfx_cues() -> None:
    with pytest.raises(ValidationError):
        ClipPlan(
            clip_id="clip_01",
            title="Overloaded SFX",
            viral_score=70,
            reason="Too many sound effects.",
            start=0.0,
            end=25.0,
            hook_text="Short hook",
            sfx_cues=[
                SfxCue(timestamp=1.0, type="pop", volume=0.2),
                SfxCue(timestamp=5.0, type="whoosh", volume=0.2),
                SfxCue(timestamp=10.0, type="riser", volume=0.2),
                SfxCue(timestamp=15.0, type="pop", volume=0.2),
                SfxCue(timestamp=20.0, type="whoosh", volume=0.2),
            ],
        )


def test_schema_rejects_invalid_bounds_and_score() -> None:
    with pytest.raises(ValidationError):
        ClipPlan(
            clip_id="clip_01",
            title="Bad bounds",
            viral_score=80,
            reason="End before start.",
            start=10.0,
            end=5.0,
            hook_text="Short hook",
        )
    with pytest.raises(ValidationError):
        ClipPlan(
            clip_id="clip_01",
            title="Bad score",
            viral_score=105,
            reason="Score out of range.",
            start=0.0,
            end=10.0,
            hook_text="Short hook",
        )


def test_hook_text_trimmed_to_10_words() -> None:
    clip = ClipPlan(
        clip_id="clip_01",
        title="Long hook",
        viral_score=75,
        reason="Test trimming.",
        start=0.0,
        end=20.0,
        hook_text="one two three four five six seven eight nine ten eleven twelve",
    )
    assert len(clip.hook_text.split()) == 10


def test_chunk_words_with_overlap() -> None:
    words = [WordTimestamp(word=f"w{i}.", start=float(i), end=float(i) + 0.5) for i in range(100)]
    chunks = chunk_words(words, max_words=40, overlap_seconds=10.0)
    assert len(chunks) >= 3
    # Second chunk starts before first chunk ends (overlap preserved).
    assert chunks[1][0].start < chunks[0][-1].end


def test_deduplicate_clips_removes_heavy_overlap() -> None:
    c1 = ClipPlan(
        clip_id="clip_00",
        title="Best",
        viral_score=92,
        reason="Top hook.",
        start=10.0,
        end=40.0,
        hook_text="Best hook",
    )
    c2 = ClipPlan(
        clip_id="clip_00",
        title="Duplicate",
        viral_score=80,
        reason="Overlaps heavily with c1.",
        start=12.0,
        end=42.0,
        hook_text="Duplicate hook",
    )
    c3 = ClipPlan(
        clip_id="clip_00",
        title="Distinct",
        viral_score=85,
        reason="Different segment.",
        start=60.0,
        end=90.0,
        hook_text="Distinct hook",
    )
    result = deduplicate_clips([c1, c2, c3], max_clips=4)
    assert [c.title for c in result] == ["Best", "Distinct"]
    assert [c.clip_id for c in result] == ["clip_01", "clip_02"]
