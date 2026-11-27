"""Wav loading, framing and an adaptive energy VAD.

The pipeline carries no pretrained weights: every stage is deterministic signal
processing, so the same numbers reproduce on any machine with the pinned
library versions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
FRAME_MS = 25.0
HOP_MS = 10.0


@dataclass
class VadResult:
    mask: np.ndarray          # per-frame speech flag after gap closing
    pad_mask: np.ndarray      # the same flag dilated by pad_s on both sides
    times: np.ndarray         # centre time in seconds of every frame
    segments: list[tuple[float, float]] = field(default_factory=list)
    noise_floor: float = 0.0
    threshold: float = 0.0


def load_wav(path, sr: int = SR) -> np.ndarray:
    """Read a wav file as mono float32 at ``sr``."""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = data.mean(axis=1)
    if file_sr != sr:
        g = math.gcd(sr, file_sr)
        x = resample_poly(x, sr // g, file_sr // g)
    return np.ascontiguousarray(x, dtype=np.float32)


def frame_signal(x: np.ndarray, frame_ms: float = FRAME_MS, hop_ms: float = HOP_MS,
                 sr: int = SR) -> np.ndarray:
    """Split ``x`` into overlapping frames of shape (n_frames, frame_len)."""
    frame_len = int(round(sr * frame_ms / 1000.0))
    hop = int(round(sr * hop_ms / 1000.0))
    if len(x) < frame_len:
        return np.zeros((0, frame_len), dtype=np.float32)
    n = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def frame_energy(frames: np.ndarray) -> np.ndarray:
    if len(frames) == 0:
        return np.zeros(0, dtype=np.float64)
    return np.mean(frames.astype(np.float64) ** 2, axis=1)


def frame_times(n_frames: int, frame_ms: float = FRAME_MS,
                hop_ms: float = HOP_MS) -> np.ndarray:
    return np.arange(n_frames) * (hop_ms / 1000.0) + frame_ms / 2000.0


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the [start, end) index runs where ``mask`` is True."""
    out: list[tuple[int, int]] = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def fill_short_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Bridge internal False runs shorter than ``max_gap`` frames."""
    out = mask.copy()
    if max_gap <= 0 or len(out) == 0:
        return out
    for a, b in runs(~out):
        if a == 0 or b == len(out):   # a gap touching the edge is not bridged
            continue
        if b - a < max_gap:
            out[a:b] = True
    return out


def drop_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Drop True runs shorter than ``min_len`` frames."""
    out = mask.copy()
    for a, b in runs(out):
        if b - a < min_len:
            out[a:b] = False
    return out


def dilate(mask: np.ndarray, pad: int) -> np.ndarray:
    """Grow every True run by ``pad`` frames on both sides."""
    if pad <= 0:
        return mask.copy()
    out = mask.copy()
    for a, b in runs(mask):
        out[max(0, a - pad):min(len(mask), b + pad)] = True
    return out


def vad_energy(x: np.ndarray, sr: int = SR, frame_ms: float = FRAME_MS,
               hop_ms: float = HOP_MS, rel_threshold: float = 8.0,
               min_speech_s: float = 0.4, min_gap_s: float = 0.2,
               pad_s: float = 0.08) -> VadResult:
    """Adaptive energy VAD.

    The noise floor is the 10th percentile of frame energy; speech is any frame
    above ``noise_floor * rel_threshold``.  Runs shorter than ``min_speech_s``
    are dropped, internal gaps shorter than ``min_gap_s`` are bridged, and the
    reported mask is padded by ``pad_s`` on each side.
    """
    frames = frame_signal(x, frame_ms, hop_ms, sr)
    energy = frame_energy(frames)
    times = frame_times(len(frames), frame_ms, hop_ms)
    if len(energy) == 0:
        empty = np.zeros(0, dtype=bool)
        return VadResult(empty, empty, times, [], 0.0, 0.0)

    noise = float(np.percentile(energy, 10))
    threshold = max(noise * rel_threshold, 1e-12)
    mask = energy > threshold
    mask = fill_short_gaps(mask, int(round(min_gap_s * 1000 / hop_ms)))
    mask = drop_short_runs(mask, int(round(min_speech_s * 1000 / hop_ms)))
    pad_mask = dilate(mask, int(round(pad_s * 1000 / hop_ms)))

    frame_len_s = frame_ms / 1000.0
    hop_s = hop_ms / 1000.0
    segments = [(a * hop_s, b * hop_s + frame_len_s) for a, b in runs(pad_mask)]
    return VadResult(mask=mask, pad_mask=pad_mask, times=times,
                     segments=segments, noise_floor=noise, threshold=threshold)
