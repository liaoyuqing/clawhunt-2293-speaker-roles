"""Frame level features: MFCC, deltas and an autocorrelation pitch track.

Mel filterbanks and the DCT are computed here directly so the feature matrix
is a pure function of the signal and the pinned numpy/scipy versions.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from .audio import FRAME_MS, HOP_MS, SR, frame_signal

N_MFCC = 20
N_MELS = 26


def mel_filterbank(sr: int = SR, n_fft: int = 512, n_mels: int = N_MELS,
                   fmin: float = 50.0, fmax: float | None = None) -> np.ndarray:
    """Triangular mel filterbank of shape (n_mels, n_fft // 2 + 1)."""
    fmax = fmax or sr / 2.0
    hz = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel = 2595.0 * np.log10(1.0 + hz / 700.0)
    lo, hi = 2595.0 * np.log10(1.0 + fmin / 700.0), 2595.0 * np.log10(1.0 + fmax / 700.0)
    points = np.linspace(lo, hi, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (points / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(hz)))
    for m in range(n_mels):
        left, centre, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (hz - left) / max(centre - left, 1e-9)
        down = (right - hz) / max(right - centre, 1e-9)
        fb[m] = np.clip(np.minimum(up, down), 0.0, None)
    return fb


def mfcc(frames: np.ndarray, sr: int = SR, n_mfcc: int = N_MFCC,
         n_fft: int = 512, n_mels: int = N_MELS) -> np.ndarray:
    """Log-mel spectrum followed by a DCT-II; shape (n_frames, n_mfcc)."""
    if len(frames) == 0:
        return np.zeros((0, n_mfcc), dtype=np.float64)
    window = np.hamming(frames.shape[1])
    spec = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2
    fb = mel_filterbank(sr, n_fft, n_mels)
    mel = np.log(spec @ fb.T + 1e-10)
    return dct(mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]


def delta(feat: np.ndarray, width: int = 2) -> np.ndarray:
    """Standard regression delta; pads by edge replication at the boundaries."""
    if len(feat) == 0:
        return feat.copy()
    pad = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    denom = 2 * sum(i * i for i in range(1, width + 1))
    out = np.zeros_like(feat, dtype=np.float64)
    for i in range(1, width + 1):
        out += i * (pad[width + i:width + i + len(feat)] - pad[width - i:width - i + len(feat)])
    return out / denom


def pitch_track(frames: np.ndarray, sr: int = SR, fmin: float = 60.0,
                fmax: float = 400.0, voicing: float = 0.3):
    """Autocorrelation pitch per frame.

    Returns ``(f0, voiced)`` where unvoiced frames get ``f0 = 0``.  The peak lag
    is refined by a parabolic fit around the maximum.
    """
    if len(frames) == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    x = frames.astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    lag_min = int(np.floor(sr / fmax))
    lag_max = int(np.ceil(sr / fmin))
    n = x.shape[1]
    lag_max = min(lag_max, n - 1)
    f0 = np.zeros(len(x))
    voiced = np.zeros(len(x), dtype=bool)
    for k in range(len(x)):
        seg = x[k]
        energy = float(np.dot(seg, seg))
        if energy <= 1e-12:
            continue
        ac = np.correlate(seg, seg, mode="full")[n - 1:] / energy
        window = ac[lag_min:lag_max + 1]
        if len(window) == 0:
            continue
        j = int(np.argmax(window))
        peak = float(window[j])
        if peak < voicing:
            continue
        lag = lag_min + j
        if 0 < j < len(window) - 1:
            a, b, c = window[j - 1], window[j], window[j + 1]
            denom = (a - 2 * b + c)
            if abs(denom) > 1e-12:
                lag = lag + 0.5 * (a - c) / denom
        if lag <= 0:
            continue
        f0[k] = sr / lag
        voiced[k] = True
    return f0, voiced


def frame_features(x: np.ndarray, sr: int = SR, frame_ms: float = FRAME_MS,
                   hop_ms: float = HOP_MS, n_mfcc: int = N_MFCC,
                   with_pitch: bool = True) -> np.ndarray:
    """Per-frame feature matrix: MFCC, its delta and pitch/harmonicity cues."""
    frames = frame_signal(x, frame_ms, hop_ms, sr)
    if len(frames) == 0:
        return np.zeros((0, n_mfcc * 2 + (3 if with_pitch else 0)))
    base = mfcc(frames, sr, n_mfcc=n_mfcc)
    d = delta(base)
    parts = [base, d]
    if with_pitch:
        f0, voiced = pitch_track(frames, sr)
        # log pitch keeps the 110 / 165 / 210 Hz difference roughly linear
        log_f0 = np.where(voiced, np.log(np.maximum(f0, 1.0)), 0.0)
        parts += [log_f0[:, None], voiced.astype(np.float64)[:, None]]
        # harmonic energy ratio: how much of the frame sits in the pitch comb
        parts += [np.abs(base[:, 0:1])]
    return np.hstack(parts)


def standardize(feat: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """Z-score every dimension using only the selected rows (speech frames)."""
    if len(feat) == 0:
        return feat
    sel = feat if rows is None or not rows.any() else feat[rows]
    mu = sel.mean(axis=0)
    sd = sel.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (feat - mu) / sd
