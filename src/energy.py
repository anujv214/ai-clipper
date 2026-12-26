"""Stage 2a: Audio extraction (16 kHz mono WAV) and RMS loudness spike detection."""

from __future__ import annotations

import logging
import subprocess
import wave
from pathlib import Path
from typing import List

import numpy as np
from pydantic import BaseModel

import config

logger = logging.getLogger(__name__)


class EnergySpike(BaseModel):
    """A high-energy audio moment relative to the rolling baseline."""

    timestamp: float
    duration: float
    rms_ratio: float
    rms_level: float


def extract_audio_wav(
    video_path: Path,
    output_wav: Path,
    sample_rate: int = config.AUDIO_SAMPLE_RATE,
) -> Path:
    """Extract mono 16 kHz PCM WAV audio from a video file using FFmpeg."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg audio extraction failed for '{video_path}': {result.stderr.strip()}"
        )
    logger.info("Extracted mono %d Hz WAV to %s", sample_rate, output_wav)
    return output_wav


def _load_wav_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM16 WAV file into a float32 NumPy array normalized to [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sample_width * 8}-bit.")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sample_rate


def detect_energy_spikes(
    wav_path: Path,
    window_seconds: float = config.ENERGY_WINDOW_SECONDS,
    baseline_window_seconds: float = config.ENERGY_BASELINE_WINDOW_SECONDS,
    percentile: float = config.ENERGY_SPIKE_PERCENTILE,
    min_gap_seconds: float = 1.5,
) -> List[EnergySpike]:
    """Identify top loudness peaks (default top 10%) vs. a rolling RMS baseline."""
    samples, sample_rate = _load_wav_mono(wav_path)
    win_size = max(1, int(window_seconds * sample_rate))
    n_windows = len(samples) // win_size

    if n_windows == 0:
        return []

    trimmed = samples[: n_windows * win_size].reshape(n_windows, win_size)
    rms = np.sqrt(np.mean(np.square(trimmed), axis=1) + 1e-12)

    # Rolling baseline using a simple moving average (pad with edge values).
    base_len = max(3, int(baseline_window_seconds / window_seconds))
    if base_len % 2 == 0:
        base_len += 1
    pad = base_len // 2
    padded = np.pad(rms, (pad, pad), mode="edge")
    kernel = np.ones(base_len, dtype=np.float32) / float(base_len)
    baseline = np.convolve(padded, kernel, mode="valid") + 1e-6

    ratios = rms / baseline
    threshold = float(np.percentile(ratios, percentile))

    candidate_indices = np.where(ratios >= threshold)[0]
    spikes: List[EnergySpike] = []

    for idx in candidate_indices:
        ts = round(float(idx * window_seconds), 2)
        if spikes and (ts - spikes[-1].timestamp) < min_gap_seconds:
            # Keep the stronger peak inside the minimum gap window.
            if float(ratios[idx]) > spikes[-1].rms_ratio:
                spikes[-1] = EnergySpike(
                    timestamp=ts,
                    duration=window_seconds,
                    rms_ratio=round(float(ratios[idx]), 2),
                    rms_level=round(float(rms[idx]), 4),
                )
            continue
        spikes.append(
            EnergySpike(
                timestamp=ts,
                duration=window_seconds,
                rms_ratio=round(float(ratios[idx]), 2),
                rms_level=round(float(rms[idx]), 4),
            )
        )

    logger.info("Detected %d energy spikes (threshold ratio >= %.2f)", len(spikes), threshold)
    return spikes
