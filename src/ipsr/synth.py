"""Procedural generator for the fictional evaluation samples.

The two dialogue files and the three-person on-site file shipped in
``eval/audio`` are produced by this module.  Every voice is a synthetic
glottal pulse train shaped by three formant resonators: no recorded speech,
no real person and no personal data is involved anywhere in the sample set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from .audio import SR


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    f0: float                  # base pitch in Hz
    formants: tuple[float, float, float]


# three clearly separated pitch registers plus distinct formant layouts
VOICES: dict[str, VoiceProfile] = {
    "A": VoiceProfile("A", 110.0, (700.0, 1220.0, 2600.0)),
    "B": VoiceProfile("B", 210.0, (480.0, 1900.0, 2750.0)),
    "C": VoiceProfile("C", 165.0, (600.0, 1500.0, 2450.0)),
}


def _resonator(x: np.ndarray, freq: float, bw: float, sr: int = SR) -> np.ndarray:
    """Two-pole resonator used as a crude formant filter."""
    r = math.exp(-math.pi * bw / sr)
    theta = 2 * math.pi * freq / sr
    a1, a2 = -2 * r * math.cos(theta), r * r
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for i in range(len(x)):
        v = x[i] - a1 * y1 - a2 * y2
        y[i] = v
        y2, y1 = y1, v
    return y


def synth_syllable(profile: VoiceProfile, duration: float, rng: np.random.Generator,
                   sr: int = SR, drift: float = 0.0) -> np.ndarray:
    """One voiced syllable: harmonic source, vibrato, formant shaping, envelope."""
    n = int(round(duration * sr))
    t = np.arange(n) / sr
    f0 = profile.f0 * (1.0 + drift) * (1.0 + 0.012 * np.sin(2 * math.pi * 5.0 * t))
    phase = 2 * math.pi * np.cumsum(f0) / sr
    src = np.zeros(n)
    for h in range(1, 18):
        if profile.f0 * h > sr / 2 - 200:
            break
        src += (1.0 / h) * np.sin(h * phase)
    shaped = src
    for freq, gain in zip(profile.formants, (1.0, 0.55, 0.28)):
        shaped = shaped + gain * _resonator(src, freq, 90.0 + 25.0 * freq / 1000.0, sr) * 0.02
    # syllabic envelope: quick attack, soft decay
    env = np.ones(n)
    ramp = max(1, int(0.02 * sr))
    env[:ramp] = np.linspace(0.0, 1.0, ramp)
    env[-ramp:] = np.linspace(1.0, 0.0, ramp)
    env *= 0.85 + 0.15 * np.sin(math.pi * np.linspace(0, 1, n))
    return (shaped * env * (0.9 + 0.2 * rng.random())).astype(np.float32)


def synth_utterance(profile: VoiceProfile, duration: float, rng: np.random.Generator,
                    sr: int = SR) -> np.ndarray:
    """A run of syllables with short internal pauses, total ``duration`` seconds."""
    chunks: list[np.ndarray] = []
    filled = 0.0
    drift = 0.0
    while filled < duration - 0.12:
        syl = float(rng.uniform(0.16, 0.26))
        syl = min(syl, duration - filled)
        drift = float(np.clip(drift + rng.normal(0.0, 0.02), -0.06, 0.06))
        chunks.append(synth_syllable(profile, syl, rng, sr, drift))
        filled += syl
        pause = float(rng.uniform(0.02, 0.06))
        if filled + pause < duration:
            chunks.append(np.zeros(int(round(pause * sr)), dtype=np.float32))
            filled += pause
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def build_timeline(turns: list[tuple[str, float, float]], total: float,
                   sr: int = SR, seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """Render [(speaker, start, duration), ...] into audio plus ground truth."""
    rng = np.random.default_rng(seed)
    n = int(round(total * sr))
    audio = rng.normal(0.0, 2e-4, n).astype(np.float32)
    truth: list[dict] = []
    for i, (spk, start, dur) in enumerate(turns):
        utt = synth_utterance(VOICES[spk], dur, rng, sr)
        a = int(round(start * sr))
        b = min(n, a + len(utt))
        audio[a:b] += utt[: b - a]
        truth.append({"speaker": spk, "start": round(start, 3),
                      "duration": round((b - a) / sr, 3), "index": i})
    peak = float(np.max(np.abs(audio))) or 1.0
    audio = (audio / peak * 0.89).astype(np.float32)
    return audio, truth


def two_speaker_turns() -> tuple[list[tuple[str, float, float]], float]:
    """Alternating two-person interview, 12 turns, 0.3-1.2 s gaps."""
    turns: list[tuple[str, float, float]] = []
    t = 0.5
    pattern = [("A", 2.6), ("B", 2.0), ("A", 2.1), ("B", 3.0), ("A", 1.8), ("B", 2.4),
               ("A", 3.2), ("B", 1.9), ("A", 2.2), ("B", 2.7), ("A", 2.5), ("B", 2.2)]
    gaps = [0.45, 0.9, 0.35, 1.1, 0.6, 0.8, 0.42, 1.2, 0.5, 0.95, 0.38, 0.7]
    for (spk, dur), gap in zip(pattern, gaps):
        turns.append((spk, round(t, 3), dur))
        t += dur + gap
    return turns, round(t + 0.4, 3)


def three_speaker_turns() -> tuple[list[tuple[str, float, float]], float]:
    """On-site panel: one host asking and two guests answering."""
    turns = [
        ("A", 0.4, 3.0), ("C", 3.9, 2.4), ("B", 6.8, 2.2), ("A", 9.5, 2.2),
        ("B", 12.2, 2.8), ("C", 15.5, 2.0), ("A", 18.0, 2.6), ("C", 21.1, 2.6),
        ("B", 24.2, 2.0), ("A", 26.7, 2.4), ("B", 29.6, 2.6), ("C", 32.7, 2.2),
        ("A", 35.4, 2.0), ("B", 37.9, 2.2), ("C", 40.6, 2.4),
    ]
    return turns, 43.5


def rttm_lines(truth: list[dict], uri: str) -> list[str]:
    lines = []
    for item in truth:
        lines.append("SPEAKER {uri} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>".format(
            uri=uri, start=item["start"], dur=item["duration"], spk=item["speaker"]))
    return lines


def write_sample(path, turns, total: float, uri: str, seed: int = 0):
    """Write the wav and the matching reference RTTM side by side."""
    from pathlib import Path

    audio, truth = build_timeline(turns, total, seed=seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SR, subtype="PCM_16")
    ref = path.with_suffix(".ref.rttm")
    with open(ref, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rttm_lines(truth, uri)) + "\n")
    return audio, truth, ref
