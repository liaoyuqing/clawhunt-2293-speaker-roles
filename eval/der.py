#!/usr/bin/env python
"""Diarization error rate for a reference/hypothesis RTTM pair.

    python eval/der.py --hyp out/two_speaker.hyp.rttm \
        --ref eval/audio/two_speaker.ref.rttm --collar 0.25

The single summary line is printed to stdout; the component table goes to
stderr so the numbers stay easy to redirect into a check log.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipsr.metrics import score_files  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Diarization error rate with an optimal speaker mapping")
    p.add_argument("--hyp", required=True, help="hypothesis RTTM")
    p.add_argument("--ref", required=True, help="reference RTTM")
    p.add_argument("--collar", type=float, default=0.25, help="collar in seconds (default 0.25)")
    p.add_argument("--max-der", type=float, default=None,
                   help="exit 1 when the measured DER exceeds this value")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = score_files(args.ref, args.hyp, collar=args.collar)
    print(result.as_line())
    print("collar={:.2f}s mapping={}".format(args.collar,
                                             ",".join("%s->%s" % kv for kv in sorted(result.mapping.items()))),
          file=sys.stderr)
    print("component   seconds_share", file=sys.stderr)
    print("miss        {:.4f}".format(result.miss), file=sys.stderr)
    print("false_alarm {:.4f}".format(result.false_alarm), file=sys.stderr)
    print("confusion   {:.4f}".format(result.confusion), file=sys.stderr)
    print("sum         {:.4f}".format(result.components), file=sys.stderr)
    if args.max_der is not None and result.der > args.max_der:
        print("FAIL DER {:.4f} > {:.4f}".format(result.der, args.max_der), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
