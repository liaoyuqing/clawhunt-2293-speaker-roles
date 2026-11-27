#!/usr/bin/env python
"""Run diarization on both samples, write hypothesis RTTMs and score them.

    python eval/run_eval.py

Produces ``out/{name}.hyp.rttm``, one summary line per sample with the scored DER,
an unscored (no collar) DER for the two-speaker sample, a control hypothesis with
one speaker removed, and finally asserts the acceptance thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")  # joblib core probe is noisy here

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipsr.diarize import diarize_file, speaker_share  # noqa: E402
from ipsr.metrics import score_files  # noqa: E402
from ipsr.rttm import Turn, write_rttm  # noqa: E402

SAMPLES = [
    ("two_speaker", "eval/audio/two_speaker.wav", "eval/audio/two_speaker.ref.rttm", 0.15),
    ("three_speaker", "eval/audio/three_speaker.wav", "eval/audio/three_speaker.ref.rttm", None),
]


def turns_of(result, uri):
    return [Turn(uri=uri, start=s.start, duration=round(s.end - s.start, 3),
                 speaker=s.speaker) for s in result.segments]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the offline pipeline on the shipped samples")
    ap.add_argument("--out", default="out", help="output directory for hypothesis RTTMs")
    ap.add_argument("--collar", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}
    ok = True
    for name, wav, ref_path, max_der in SAMPLES:
        result = diarize_file(ROOT / wav, seed=args.seed)
        hyp_path = out / (name + ".hyp.rttm")
        write_rttm(hyp_path, turns_of(result, name))
        share = speaker_share(result)
        entry = {"speakers": len(result.speakers), "share": share, "k": result.k,
                 "silhouette": {str(k): v for k, v in result.silhouette.items()},
                 "segments": len(result.segments)}

        if (ROOT / ref_path).exists():
            der = score_files(ROOT / ref_path, hyp_path, collar=args.collar)
            print("{:<14} {}".format(name, der.as_line()))
            entry.update({"der": der.der, "miss": der.miss,
                          "false_alarm": der.false_alarm, "confusion": der.confusion,
                          "mapping": der.mapping, "total_speech": der.total_speech})
            raw = score_files(ROOT / ref_path, hyp_path, collar=0.0)
            print("{:<14} no-collar DER={:.3f} (boundary jitter only)".format("", raw.der))
            entry["der_no_collar"] = raw.der
        else:
            print("{:<14} no reference RTTM".format(name))
            entry["der"] = None

        print("{:<14} speakers={} share={}".format(
            "", len(result.speakers),
            " ".join("%s=%.3f" % kv for kv in share.items())))

        if max_der is not None and entry.get("der") is not None and entry["der"] > max_der:
            print("FAIL {} DER {:.4f} > {:.2f}".format(name, entry["der"], max_der))
            ok = False
        if name == "three_speaker" and len(result.speakers) != 3:
            print("FAIL {} expected 3 speakers, found {}".format(name, len(result.speakers)))
            ok = False
        report[name] = entry

    # control hypothesis: keep only the first speaker, so the metric has to move
    result = diarize_file(ROOT / SAMPLES[0][1], seed=args.seed)
    first = result.segments[0].speaker
    broken = [t for t in turns_of(result, SAMPLES[0][0]) if t.speaker == first]
    broken_path = out / "two_speaker.broken.hyp.rttm"
    write_rttm(broken_path, broken)
    broken_der = score_files(ROOT / SAMPLES[0][2], broken_path, collar=args.collar)
    print("{:<14} {}".format("broken_hyp", broken_der.as_line()))
    report["broken_hyp"] = {"der": broken_der.der, "miss": broken_der.miss}
    if broken_der.der <= 0.15:
        print("FAIL control hypothesis did not exceed 0.15")
        ok = False

    with open(out / "eval-report.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=2) + "\n")
    print("{:<14} {}".format("verdict", "PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
