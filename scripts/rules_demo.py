#!/usr/bin/env python
"""Print the rule numbers quoted for AC2: speaker count, merge boundary, cap."""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipsr.cluster import (MERGE_GAP_S, Segment, cap_speakers,  # noqa: E402
                          identified_speakers, merge_gaps)
from ipsr.diarize import diarize_file, speaker_share  # noqa: E402


def main() -> int:
    result = diarize_file(ROOT / "eval" / "audio" / "three_speaker.wav")
    share = speaker_share(result)
    print("ac2 sample=three_speaker k=%d speakers=%d segments=%d" % (
        result.k, len(result.speakers), len(result.segments)))
    print("ac2 share=%s" % " ".join("%s=%.3f" % kv for kv in share.items()))
    print("ac2 silhouette=%s" % " ".join("%d:%.4f" % kv for kv in result.silhouette.items()))
    print("ac2 every_share_in_0.10..0.70=%s" %
          int(all(0.10 <= v <= 0.70 for v in share.values())))

    print("ac2 merge_gap_limit=%.1fs" % MERGE_GAP_S)
    for gap in (1.4, 1.5, 1.6):
        segs = [Segment(0.0, 1.0, "spk1"), Segment(1.0 + gap, 3.0, "spk1")]
        got = merge_gaps(segs)
        print("ac2 gap=%.1fs merged_segments=%d span=%.2f..%.2f" %
              (gap, len(got), got[0].start, got[-1].end))

    segs = [Segment(i * 5.0, i * 5.0 + 1.0 + 0.1 * i, "spk%d" % (i + 1)) for i in range(10)]
    kept, folded = cap_speakers(segs)
    print("ac2 cap_in=10 identified_out=%d folded=%s labels=%s" % (
        len(identified_speakers(kept)), ",".join(folded),
        ",".join(sorted(set(s.speaker for s in kept)))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
