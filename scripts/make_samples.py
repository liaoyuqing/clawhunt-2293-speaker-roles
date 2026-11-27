#!/usr/bin/env python
"""Regenerate the two fictional evaluation samples and their reference RTTMs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipsr import synth  # noqa: E402


def main() -> int:
    out = ROOT / "eval" / "audio"
    turns, total = synth.two_speaker_turns()
    _, truth2, ref2 = synth.write_sample(out / "two_speaker.wav", turns, total,
                                        "two_speaker", seed=7)
    turns3, total3 = synth.three_speaker_turns()
    _, truth3, ref3 = synth.write_sample(out / "three_speaker.wav", turns3, total3,
                                        "three_speaker", seed=11)
    print("two_speaker  turns={} duration={:.2f}s ref={}".format(len(truth2), total, ref2.name))
    print("three_speaker turns={} duration={:.2f}s ref={}".format(len(truth3), total3, ref3.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
