#!/usr/bin/env python
"""Run the documented commands and store their verbatim output under docs/checks.

    python scripts/make_check_logs.py

Every check log is a real capture: the command line, its stdout, its stderr when
there is any, and the exit code. Nothing in docs/checks is written by hand.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "checks"
PY = sys.executable
ENV = dict(os.environ, LOKY_MAX_CPU_COUNT="4", PYTHONIOENCODING="utf-8")


def run(cmd: list[str], name: str, note: str = "") -> int:
    """Execute ``cmd`` in the repository root and save the capture as ``name``."""
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=ENV)
    body = ["$ " + " ".join(cmd)]
    if note:
        body.append("# " + note)
    body.append("")
    body.append(proc.stdout.rstrip())
    if proc.stderr.strip():
        body += ["", "--- stderr ---", proc.stderr.rstrip()]
    body += ["", "exit=%d" % proc.returncode]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(body) + "\n")
    print("%-22s exit=%d" % (name, proc.returncode))
    return proc.returncode


def main() -> int:
    codes = []
    codes.append(run([PY, "scripts/env_check.py"], "env.log",
                      "versions every number in these logs was measured with"))
    codes.append(run([PY, "scripts/make_samples.py"], "samples.log",
                      "regenerate the two fictional samples and their reference RTTMs"))
    codes.append(run([PY, "eval/run_eval.py"], "ac1-der.log",
                      "AC1 + AC2: DER and the speaker count on both samples"))
    codes.append(run([PY, "eval/der.py", "--hyp", "out/two_speaker.hyp.rttm",
                      "--ref", "eval/audio/two_speaker.ref.rttm",
                      "--collar", "0.25", "--max-der", "0.15"],
                      "ac1-der-cli.log", "the exact command quoted in the README"))
    codes.append(run([PY, "eval/der.py", "--hyp", "out/two_speaker.hyp.rttm",
                      "--ref", "eval/audio/two_speaker.ref.rttm", "--collar", "0.0"],
                      "ac1-der-nocollar.log", "the same hypothesis without the collar"))
    codes.append(run([PY, "eval/der.py", "--hyp", "out/two_speaker.broken.hyp.rttm",
                      "--ref", "eval/audio/two_speaker.ref.rttm", "--collar", "0.25"],
                      "ac1-der-broken.log",
                      "one speaker dropped from the hypothesis: DER must exceed 0.15"))
    codes.append(run([PY, "scripts/rules_demo.py"], "ac2-rules.log",
                      "AC2: speaker count and shares, the 1.5 s merge boundary, the cap"))
    codes.append(run([PY, "scripts/demo_api.py", "--log", "docs/checks/ac3-api.log"],
                      "ac3-demo.log",
                      "AC3 demo; the same transcript lands in ac3-api.log"))
    codes.append(run([PY, "-m", "pytest", "-q"], "pytest.log", "the whole suite"))
    codes.append(run([PY, "-m", "alembic", "upgrade", "head"], "migration.log",
                      "the initial revision applied to SQLite"))
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    raise SystemExit(main())