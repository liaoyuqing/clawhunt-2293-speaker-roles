"""Segment building, the 1.5 s merge boundary, and the 8-speaker cap."""

from __future__ import annotations

import numpy as np

from ipsr.cluster import (MERGE_GAP_S, SPEAKER_LIMIT, Segment, cap_speakers,
                          frames_to_segments, identified_speakers, merge_gaps,
                          speaker_durations)


def test_merge_gap_constant_is_one_and_a_half_seconds():
    assert MERGE_GAP_S == 1.5


def test_gap_of_1_4_s_merges_into_one_segment():
    segs = [Segment(0.0, 2.0, "spk1"), Segment(3.4, 5.0, "spk1")]
    got = merge_gaps(segs)
    assert len(got) == 1
    assert got[0].start == 0.0
    assert got[0].end == 5.0


def test_gap_of_exactly_1_5_s_is_not_merged():
    segs = [Segment(0.0, 2.0, "spk1"), Segment(3.5, 5.0, "spk1")]
    assert len(merge_gaps(segs)) == 2


def test_gap_of_1_6_s_is_not_merged():
    segs = [Segment(0.0, 2.0, "spk1"), Segment(3.6, 5.0, "spk1")]
    assert len(merge_gaps(segs)) == 2


def test_merge_never_joins_different_speakers():
    segs = [Segment(0.0, 2.0, "spk1"), Segment(2.2, 4.0, "spk2")]
    assert len(merge_gaps(segs)) == 2


def test_merge_keeps_the_highest_end_when_runs_overlap():
    segs = [Segment(0.0, 3.0, "spk1"), Segment(2.5, 6.0, "spk1")]
    got = merge_gaps(segs)
    assert len(got) == 1 and got[0].end == 6.0


def test_frames_to_segments_collapses_runs_and_keeps_gaps():
    times = np.arange(0.0125, 0.0125 + 0.01 * 100, 0.01)
    labels = np.array([0] * 40 + [1] * 20 + [0] * 40)
    got = frames_to_segments(times, labels, 0.025)
    assert [s.speaker for s in got] == ["spk1", "spk2", "spk1"]
    assert got[0].start == 0.0


def test_speaker_durations_sums_per_label():
    segs = [Segment(0.0, 2.0, "spk1"), Segment(3.0, 4.0, "spk1"),
            Segment(4.5, 6.0, "spk2")]
    assert speaker_durations(segs) == {"spk1": 3.0, "spk2": 1.5}


def test_cap_is_a_no_op_at_the_limit():
    segs = [Segment(i * 2.0, i * 2.0 + 1.0, "spk%d" % (i + 1)) for i in range(8)]
    kept, folded = cap_speakers(segs)
    assert len(identified_speakers(kept)) == 8
    assert folded == []


def test_ten_speakers_fold_down_to_eight_keeping_the_longest():
    segs = []
    for i in range(10):
        dur = 1.0 + i           # spk10 is the longest, spk1 the shortest
        segs.append(Segment(i * 20.0, i * 20.0 + dur, "spk%d" % (i + 1)))
    kept, folded = cap_speakers(segs, limit=SPEAKER_LIMIT)
    assert len(identified_speakers(kept)) == 8
    assert set(folded) == {"spk1", "spk2"}
    assert "unknown" in speaker_durations(kept)
    assert "spk10" in identified_speakers(kept)


def test_cap_reports_every_folded_label_in_ascending_order():
    segs = [Segment(i * 10.0, i * 10.0 + (1.0 + i), "s%d" % i) for i in range(12)]
    kept, folded = cap_speakers(segs, limit=8)
    assert folded == sorted(folded)
    assert len(folded) == 4
    assert len(identified_speakers(kept)) == 8
    assert len(speaker_durations(kept)) == 9   # eight people plus the bucket
