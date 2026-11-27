"""Frame clustering, segment building, gap merging and the speaker cap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

MERGE_GAP_S = 1.5
SPEAKER_LIMIT = 8


@dataclass
class Segment:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def kmeans_labels(x: np.ndarray, k: int, seed: int = 0, n_init: int = 10) -> np.ndarray:
    if len(x) == 0:
        return np.zeros(0, dtype=int)
    k = max(1, min(k, len(x)))
    model = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
    return model.fit_predict(x)


def choose_k(x: np.ndarray, k_min: int = 2, k_max: int = 8, seed: int = 0,
             min_frames: int = 12) -> tuple[int, dict[int, float]]:
    """Pick k in [k_min, k_max] by silhouette score.

    A candidate k is skipped when any cluster would be smaller than
    ``min_frames`` frames (a cluster of a handful of frames is not a speaker).
    ``k_min`` is returned unchanged when no candidate qualifies.
    """
    scores: dict[int, float] = {}
    best_k, best_score = k_min, -1.0
    n = len(x)
    upper = min(k_max, max(1, n // max(1, min_frames)))
    for k in range(k_min, upper + 1):
        labels = kmeans_labels(x, k, seed=seed)
        counts = np.bincount(labels, minlength=k)
        if counts.min() < min_frames:
            continue
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(x, labels))
        scores[k] = round(score, 4)
        if score > best_score:
            best_k, best_score = k, score
    return best_k, scores


def frames_to_segments(times: np.ndarray, labels: np.ndarray, frame_s: float,
                       limit: int = SPEAKER_LIMIT) -> list[Segment]:
    """Collapse per-frame labels into maximal same-speaker runs.

    Speaker ids are renamed to ``spk1..spkN`` in order of first appearance so
    the output does not depend on the k-means integer assignment.
    """
    if len(labels) == 0:
        return []
    hop = float(times[1] - times[0]) if len(times) > 1 else 0.01
    order: list[int] = []
    for lab in labels:
        if lab not in order:
            order.append(int(lab))
    names = {lab: "spk%d" % (i + 1) for i, lab in enumerate(order)}
    out: list[Segment] = []
    run_start_i = 0
    for i in range(1, len(labels) + 1):
        if i < len(labels) and labels[i] == labels[run_start_i]:
            continue
        start = float(times[run_start_i]) - frame_s / 2.0
        end = float(times[i - 1]) + hop + frame_s / 2.0
        out.append(Segment(start=round(max(0.0, start), 3),
                           end=round(end, 3), speaker=names[int(labels[run_start_i])]))
        run_start_i = i
    return out


def merge_gaps(segments: list[Segment], max_gap: float = MERGE_GAP_S) -> list[Segment]:
    """Merge consecutive segments of the same speaker when the gap is < max_gap.

    The merged segment keeps the first ``start`` and the last ``end``, so a gap
    of exactly 1.5 s is not merged and 1.4 s is.
    """
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    out: list[Segment] = [Segment(ordered[0].start, ordered[0].end, ordered[0].speaker)]
    for seg in ordered[1:]:
        last = out[-1]
        gap = seg.start - last.end
        if seg.speaker == last.speaker and gap < max_gap:
            last.end = round(max(last.end, seg.end), 3)
        else:
            out.append(Segment(seg.start, seg.end, seg.speaker))
    return out


def speaker_durations(segments: list[Segment]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for seg in segments:
        totals[seg.speaker] = round(totals.get(seg.speaker, 0.0) + seg.duration, 3)
    return totals


def identified_speakers(segments: list[Segment],
                        overflow_label: str = "unknown") -> list[str]:
    """Distinct speaker labels that are actual people, i.e. excluding the bucket."""
    return sorted(name for name in speaker_durations(segments)
                  if name != overflow_label)


def cap_speakers(segments: list[Segment], limit: int = SPEAKER_LIMIT,
                 overflow_label: str = "unknown") -> tuple[list[Segment], list[str]]:
    """Fold the least speaking speakers into ``unknown`` until ``limit`` remain.

    ``limit`` bounds the number of *identified* speakers; the ``unknown`` bucket
    is a placeholder for "somebody we could not tell apart", not a speaker of its
    own, so it does not consume a slot.  Speakers are ranked by total speech time
    with ties broken by first appearance, and every folded label is reported.
    """
    current = list(segments)
    folded: list[str] = []
    while len(identified_speakers(current, overflow_label)) > limit:
        totals = speaker_durations(current)
        first_seen = {seg.speaker: seg.start for seg in current}
        candidates = identified_speakers(current, overflow_label)
        victim = min(candidates, key=lambda s: (totals[s], first_seen[s]))
        folded.append(victim)
        current = [Segment(seg.start, seg.end,
                           overflow_label if seg.speaker == victim else seg.speaker)
                   for seg in current]
        current = merge_gaps(current)
    return current, folded
