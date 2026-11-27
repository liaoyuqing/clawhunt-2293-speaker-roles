"""Offline diarization pipeline: VAD -> utterance embedding -> clustering.

The clustering unit is a VAD-bounded speech region (one conversational turn in
the samples, generally one uninterrupted stretch of speech).  Regions are
embedded with MFCC statistics plus pitch statistics, clustered with k-means, and
the number of speakers is chosen by silhouette score.  Working at region level
instead of frame level keeps short inter-syllable gaps from being mistaken for
speaker changes, and each region ends up homogeneous by construction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .audio import SR, load_wav, vad_energy
from .cluster import (SPEAKER_LIMIT, Segment, cap_speakers, frames_to_segments,
                      merge_gaps, speaker_durations)
from .features import frame_features, standardize


@dataclass
class DiarizationResult:
    segments: list[Segment]
    k: int
    silhouette: dict[int, float]
    regions: list[dict] = field(default_factory=list)
    speech_seconds: float = 0.0

    @property
    def speakers(self) -> list[str]:
        seen: list[str] = []
        for seg in self.segments:
            if seg.speaker not in seen:
                seen.append(seg.speaker)
        return seen


def region_embedding(frame_feats: np.ndarray) -> np.ndarray:
    """Summarise a speech region as a vector: MFCC mean/std, pitch mean/std."""
    base = frame_feats[:, :20]
    pitch = frame_feats[:, 40] if frame_feats.shape[1] > 40 else np.zeros(len(base))
    voiced = frame_feats[:, 41] if frame_feats.shape[1] > 41 else np.zeros(len(base))
    pitched = pitch[voiced > 0.5]
    pitch_stats = [float(pitched.mean()) if len(pitched) else 0.0,
                   float(pitched.std()) if len(pitched) > 1 else 0.0,
                   float(voiced.mean())]
    return np.concatenate([base.mean(axis=0), base.std(axis=0), np.array(pitch_stats)])


def _cluster(emb: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    k = max(1, min(k, len(emb)))
    return KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(emb)


def choose_k(emb: np.ndarray, k_min: int = 2, k_max: int = 8, seed: int = 0,
             min_size: int = 2) -> tuple[int, dict[int, float]]:
    """Silhouette-selected speaker count over the region embeddings."""
    from sklearn.metrics import silhouette_score

    scores: dict[int, float] = {}
    best_k, best_score = 1, -1.0
    upper = min(k_max, len(emb) // max(1, min_size))
    for k in range(k_min, upper + 1):
        labels = _cluster(emb, k, seed)
        if len(np.unique(labels)) < k:
            continue
        if np.bincount(labels, minlength=k).min() < min_size:
            continue
        score = float(silhouette_score(emb, labels))
        scores[k] = round(score, 4)
        if score > best_score:
            best_k, best_score = k, score
    return best_k, scores


def diarize(x: np.ndarray, sr: int = SR, k: int | None = None, k_range=(2, 8),
            seed: int = 0, min_speech_s: float = 0.4, rel_threshold: float = 8.0,
            limit: int = SPEAKER_LIMIT) -> DiarizationResult:
    """Run the pipeline over a waveform."""
    vad = vad_energy(x, sr, min_speech_s=min_speech_s, rel_threshold=rel_threshold)
    feats = frame_features(x, sr)
    n = min(len(feats), len(vad.times))
    if n == 0 or not vad.segments:
        return DiarizationResult([], 0, {})
    feats, times = feats[:n], vad.times[:n]
    z = standardize(feats, vad.pad_mask[:n])

    hop = 0.01
    regions: list[dict] = []
    embeddings: list[np.ndarray] = []
    for start, end in vad.segments:
        sel = (times >= start) & (times < end)
        sel &= vad.mask[:n]
        if sel.sum() < 10:
            continue
        emb = region_embedding(z[sel])
        regions.append({"start": round(float(start), 3), "end": round(float(end), 3),
                        "frames": int(sel.sum())})
        embeddings.append(emb)
    if not regions:
        return DiarizationResult([], 0, {})
    emb = np.vstack(embeddings)

    silhouette: dict[int, float] = {}
    if k is None:
        k_used, silhouette = choose_k(emb, k_min=k_range[0], k_max=k_range[1], seed=seed)
    else:
        k_used = int(k)
    labels = _cluster(emb, k_used, seed) if k_used > 1 else np.zeros(len(emb), dtype=int)

    order: list[int] = []
    for lab in labels:
        if int(lab) not in order:
            order.append(int(lab))
    names = {lab: "spk%d" % (i + 1) for i, lab in enumerate(order)}

    segments = [Segment(start=reg["start"], end=reg["end"], speaker=names[int(lab)])
                for reg, lab in zip(regions, labels)]
    for reg, lab in zip(regions, labels):
        reg["speaker"] = names[int(lab)]
    merged = merge_gaps(segments)
    capped, folded = cap_speakers(merged, limit=limit)
    capped = merge_gaps(capped)
    speech = round(float(sum(s.duration for s in capped)), 3)
    return DiarizationResult(segments=capped, k=k_used, silhouette=silhouette,
                             regions=regions, speech_seconds=speech)


def diarize_file(path, **kwargs) -> DiarizationResult:
    return diarize(load_wav(path), **kwargs)


def speaker_share(result: DiarizationResult) -> dict[str, float]:
    totals = speaker_durations(result.segments)
    total = sum(totals.values()) or 1.0
    return {name: round(dur / total, 3) for name, dur in sorted(totals.items())}


def to_json(result: DiarizationResult) -> str:
    return json.dumps({
        "k": result.k,
        "silhouette": {str(k): v for k, v in result.silhouette.items()},
        "speakers": result.speakers,
        "share": speaker_share(result),
        "segments": [{"start": s.start, "end": s.end, "speaker": s.speaker}
                     for s in result.segments],
    }, indent=2)
