"""Diarization error rate with an optimal speaker mapping.

DER = (miss + false_alarm + confusion) / total_reference_speech

Boundary jitter is forgiven with a collar, following the usual diarization
scoring rule: every interval within ``collar`` seconds of a *reference* speaker
boundary is excluded from scoring altogether, so neither a small offset nor a
short tail at the edge of a turn counts as an error.  The denominator is the
reference speech that survives that exclusion; frames outside it are scored as
false alarm, and frames whose label does not match under the optimal speaker
mapping are scored as confusion.
"""

from __future__ import annotations

from dataclasses import dataclass

from .rttm import Turn, read_rttm

COLLAR_S = 0.25
TICK_S = 0.01


@dataclass
class DerResult:
    der: float
    miss: float
    false_alarm: float
    confusion: float
    total_speech: float
    mapping: dict[str, str]
    scored_seconds: float

    @property
    def components(self) -> float:
        return round(self.miss + self.false_alarm + self.confusion, 6)

    def as_line(self) -> str:
        return ("DER={der:.3f} miss={miss:.3f} false_alarm={fa:.3f} "
                "confusion={conf:.3f} total_speech={total:.2f}s").format(
            der=self.der, miss=self.miss, fa=self.false_alarm,
            conf=self.confusion, total=self.total_speech)


def label_at(turns: list[Turn], t: float) -> str | None:
    """Speaker of the turn covering ``t``, later turns winning on overlap."""
    found = None
    for turn in turns:
        if turn.start - 1e-9 <= t < turn.end - 1e-9:
            found = turn.speaker
    return found


def collar_zones(turns: list[Turn], collar: float,
                 total: float) -> list[tuple[float, float]]:
    """Intervals within ``collar`` of a turn boundary; merged, unscored regions."""
    zones: list[tuple[float, float]] = []
    for turn in turns:
        for edge in (turn.start, turn.end):
            a = max(0.0, edge - collar)
            b = min(total, edge + collar)
            if b > a:
                zones.append((a, b))
    zones.sort()
    merged: list[tuple[float, float]] = []
    for a, b in zones:
        if merged and a <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _covered(spans: list[tuple[float, float]], t: float) -> bool:
    for a, b in spans:
        if a - 1e-9 <= t < b - 1e-9:
            return True
    return False


def _optimal_mapping(ref: list[Turn], hyp: list[Turn], tick: float,
                     total: float) -> tuple[dict[str, str], dict]:
    """Speaker mapping that maximises co-speech overlap.

    The co-speech matrix is at most 8 x 8, so every injective assignment is
    enumerated while the hypothesis has <= 6 labels; a greedy assignment is
    used above that.  The mapping only changes ``confusion``: miss and false
    alarm are computed from the union of speech, not from labels.
    """
    ref_labels = sorted({t.speaker for t in ref})
    hyp_labels = sorted({t.speaker for t in hyp})
    overlap = {r: {h: 0.0 for h in hyp_labels} for r in ref_labels}
    t = 0.0
    while t < total:
        r = label_at(ref, t)
        h = label_at(hyp, t)
        if r is not None and h is not None:
            overlap[r][h] += tick
        t += tick
    if not hyp_labels or not ref_labels:
        return {}, overlap

    if len(hyp_labels) <= 6:
        from itertools import permutations

        best, best_score = None, -1.0
        pool = hyp_labels + [None] * max(0, len(ref_labels) - len(hyp_labels))
        for perm in permutations(pool, len(ref_labels)):
            score = sum(overlap[r][h] for r, h in zip(ref_labels, perm) if h)
            if score > best_score:
                best, best_score = perm, score
        mapping = {r: h for r, h in zip(ref_labels, best) if h}
        return mapping, overlap

    mapping: dict[str, str] = {}
    used: set[str] = set()
    for r in sorted(ref_labels, key=lambda x: -max(overlap[x].values())):
        choice = max((h for h in hyp_labels if h not in used),
                     key=lambda h: overlap[r][h], default=None)
        if choice is not None:
            mapping[r] = choice
            used.add(choice)
    return mapping, overlap


def score(ref: list[Turn], hyp: list[Turn], collar: float = COLLAR_S,
          tick: float = TICK_S) -> DerResult:
    """Score ``hyp`` against ``ref`` and return the DER breakdown."""
    total = max([t.end for t in ref] + [t.end for t in hyp] + [0.0])
    mapping, _ = _optimal_mapping(ref, hyp, tick, total)
    zones = collar_zones(ref, collar, total)
    reverse = {v: k for k, v in mapping.items()}

    ref_speech = miss = fa = conf = 0.0
    t = 0.0
    while t < total:
        if collar > 0 and _covered(zones, t):
            t += tick
            continue
        r = label_at(ref, t)
        h = label_at(hyp, t)
        if r is not None:
            ref_speech += tick
            if h is None:
                miss += tick
            elif reverse.get(h) != r:
                conf += tick
        elif h is not None:
            fa += tick
        t += tick

    if ref_speech <= 0:
        return DerResult(0.0 if fa == 0 else 1.0, 0.0, 0.0, 0.0, 0.0,
                         mapping, 0.0)
    return DerResult(
        der=round((miss + fa + conf) / ref_speech, 4),
        miss=round(miss / ref_speech, 4),
        false_alarm=round(fa / ref_speech, 4),
        confusion=round(conf / ref_speech, 4),
        total_speech=round(ref_speech, 3),
        mapping=mapping,
        scored_seconds=round(total, 3),
    )


def score_files(ref_path, hyp_path, collar: float = COLLAR_S) -> DerResult:
    return score(read_rttm(ref_path), read_rttm(hyp_path), collar=collar)
