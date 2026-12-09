"""Audio loading and long-audio chunking."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from stt_lab import SAMPLE_RATE


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any ffmpeg-readable file to mono float32 at `sr` Hz."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr), "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def save_wav(path: str | Path, wav: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def split_on_low_energy(
    wav: np.ndarray,
    sr: int,
    max_chunk_sec: float,
    search_expand_sec: float = 5.0,
    min_window_ms: float = 100.0,
) -> list[tuple[np.ndarray, float]]:
    """Split audio into chunks of at most ~`max_chunk_sec`, cutting at the quietest point
    within +/- `search_expand_sec` of each nominal cut.

    Port of `split_audio_into_chunks` from the official qwen-asr package (qwen_asr/inference/utils.py),
    so local chunking matches what Qwen3-ASR expects. Chunks concatenate back to the original audio.
    Returns (chunk, offset_seconds) pairs.
    """
    total = len(wav)
    if total / sr <= max_chunk_sec:
        return [(wav, 0.0)]

    max_len = int(max_chunk_sec * sr)
    expand = int(search_expand_sec * sr)
    win = max(4, int(min_window_ms / 1000.0 * sr))

    chunks: list[tuple[np.ndarray, float]] = []
    start = 0
    while total - start > max_len:
        cut = start + max_len
        left, right = max(start, cut - expand), min(total, cut + expand)
        if right - left <= win:
            boundary = cut
        else:
            seg_abs = np.abs(wav[left:right])
            window_sums = np.convolve(seg_abs, np.ones(win, dtype=np.float32), mode="valid")
            pos = int(np.argmin(window_sums))
            boundary = left + pos + int(np.argmin(seg_abs[pos:pos + win]))
        boundary = min(max(boundary, start + 1), total)
        chunks.append((wav[start:boundary], start / sr))
        start = boundary
    chunks.append((wav[start:], start / sr))
    return chunks
