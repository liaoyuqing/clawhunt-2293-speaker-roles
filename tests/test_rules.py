"""Behavioural checks that back the numbers quoted in the README and checks."""

from __future__ import annotations

from ipsr.audio import SR
from ipsr.cluster import Segment, cap_speakers, identified_speakers, merge_gaps
from ipsr.metrics import score
from ipsr.rttm import Turn


def test_merge_boundary_is_strictly_less_than_one_point_five():
    """>= 1.5 s never merges; 1.499 s does."""
    merged = merge_gaps([Segment(0.0, 1.0, "spk1"), Segment(2.499, 4.0, "spk1")])
    split = merge_gaps([Segment(0.0, 1.0, "spk1"), Segment(2.5, 4.0, "spk1")])
    assert len(merged) == 1 and len(split) == 2


def test_merge_of_three_short_runs_chains_forward():
    segs = [Segment(0.0, 0.5, "spk1"), Segment(1.0, 1.5, "spk1"),
            Segment(2.0, 2.5, "spk1")]
    got = merge_gaps(segs)
    assert len(got) == 1
    assert (got[0].start, got[0].end) == (0.0, 2.5)


def test_merge_is_stable_against_input_order():
    a = [Segment(2.0, 3.0, "spk1"), Segment(0.0, 1.0, "spk1")]
    b = list(reversed(a))
    assert [(s.start, s.end) for s in merge_gaps(a)] == [(s.start, s.end) for s in merge_gaps(b)]


def test_cap_keeps_eight_identified_speakers_plus_the_bucket():
    segs = [Segment(i * 5.0, i * 5.0 + 1.0 + i * 0.2, "spk%d" % (i + 1)) for i in range(9)]
    kept, folded = cap_speakers(segs)
    assert len(identified_speakers(kept)) == 8
    assert folded == ["spk1"]
    assert Segment(0.0, 1.0, "unknown") in kept


def test_der_components_always_sum_to_the_headline_number():
    ref = [Turn("u", 0.0, 4.0, "A"), Turn("u", 4.0, 4.0, "B")]
    hyp = [Turn("u", 0.2, 3.6, "X"), Turn("u", 4.4, 2.0, "Y")]
    got = score(ref, hyp, collar=0.1)
    assert abs((got.miss + got.false_alarm + got.confusion) - got.der) < 1e-3


def test_sample_rate_constant_matches_the_shipped_wavs():
    import soundfile as sf

    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for name in ("two_speaker", "three_speaker"):
        path = root / "eval" / "audio" / (name + ".wav")
        if not path.exists():
            continue
        info = sf.info(str(path))
        assert info.samplerate == SR
        assert info.channels == 1
