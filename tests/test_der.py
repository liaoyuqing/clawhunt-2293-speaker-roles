"""DER script tests: perfect, missing, spurious, confused and boundary cases."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ipsr.metrics import score
from ipsr.rttm import Turn, parse_rttm, format_rttm

ROOT = Path(__file__).resolve().parents[1]


def turns(spec, uri="x"):
    return [Turn(uri=uri, start=s, duration=d, speaker=sp) for sp, s, d in spec]


def test_identical_hypothesis_scores_zero():
    ref = turns([("A", 0.0, 5.0), ("B", 5.0, 5.0)])
    got = score(ref, ref, collar=0.25)
    assert got.der == 0.0
    assert got.components == 0.0
    # 10 s of reference minus the two 0.25 s collars at 0/5/10 s -> 9.0 s scored
    assert got.total_speech == pytest.approx(9.0, abs=0.06)


def test_missing_speaker_turn_counts_as_miss():
    ref = turns([("A", 0.0, 5.0), ("B", 5.0, 5.0)])
    hyp = turns([("A", 0.0, 5.0)])
    got = score(ref, hyp, collar=0.0)
    assert got.der > 0.4
    assert got.miss > 0.4
    assert got.false_alarm == 0.0


def test_dropped_turns_push_der_above_threshold():
    ref = turns([("A", 0.0, 4.0), ("B", 4.0, 4.0), ("A", 8.0, 4.0)])
    hyp = turns([("A", 0.0, 4.0), ("A", 8.0, 4.0)])
    got = score(ref, hyp, collar=0.0)
    assert got.der > 0.15
    assert got.miss + got.false_alarm + got.confusion == pytest.approx(got.der, abs=1e-3)


def test_spurious_speech_is_false_alarm():
    ref = turns([("A", 0.0, 4.0)])
    hyp = turns([("A", 0.0, 4.0), ("B", 5.0, 3.0)])
    got = score(ref, hyp, collar=0.0)
    assert got.false_alarm > 0.0
    assert got.miss == 0.0
    assert got.der == pytest.approx(got.false_alarm, abs=1e-3)


def test_split_turn_makes_confusion():
    ref = turns([("A", 0.0, 10.0)])
    hyp = turns([("X", 0.0, 5.0), ("Y", 5.0, 5.0)])
    got = score(ref, hyp, collar=0.0)
    # the better of the two labels is mapped to A, the other half is confusion
    assert got.confusion == pytest.approx(0.5, abs=0.02)
    assert got.miss == 0.0
    assert got.false_alarm == 0.0


def test_label_permutation_does_not_cost_anything():
    ref = turns([("A", 0.0, 4.0), ("B", 4.0, 4.0)])
    hyp = turns([("B", 0.0, 4.0), ("A", 4.0, 4.0)])
    got = score(ref, hyp, collar=0.0)
    # labels are mapped, not compared literally: the swapped hypothesis still scores 0
    assert got.der == 0.0
    assert sorted(got.mapping) == ["A", "B"]
    assert sorted(got.mapping.values()) == ["A", "B"]


def test_collar_absorbs_a_small_offset():
    ref = turns([("A", 0.0, 5.0), ("B", 5.0, 5.0)])
    hyp = turns([("A", 0.2, 5.0), ("B", 5.2, 4.8)])
    tight = score(ref, hyp, collar=0.0)
    loose = score(ref, hyp, collar=0.25)
    assert loose.der < tight.der
    assert loose.der == 0.0


def test_collar_does_not_hide_an_off_by_one_second_error():
    ref = turns([("A", 0.0, 5.0)])
    hyp = turns([("A", 1.0, 4.0)])
    got = score(ref, hyp, collar=0.25)
    assert got.der > 0.1


def test_metric_rejects_empty_reference():
    got = score([], turns([("A", 0.0, 3.0)]))
    assert got.der == 1.0
    assert got.total_speech == 0.0


def test_parse_rttm_reads_speaker_records_and_skips_comments():
    text = "# comment\nSPEAKER u 1 0.500 2.600 <NA> <NA> A <NA> <NA>\n\n"
    got = parse_rttm(text)
    assert len(got) == 1
    assert got[0].speaker == "A"
    assert got[0].end == pytest.approx(3.1)


def test_parse_rttm_rejects_non_speaker_lines():
    with pytest.raises(ValueError):
        parse_rttm("SCORE u 0.0\n")


def test_rttm_roundtrip():
    ref = turns([("A", 0.0, 2.5)])
    assert parse_rttm(format_rttm(ref))[0].duration == pytest.approx(2.5)


def test_cli_prints_one_summary_line_and_exits_zero(tmp_path):
    ref = ROOT / "eval" / "audio" / "two_speaker.ref.rttm"
    if not ref.exists():
        pytest.skip("reference not generated")
    hyp = tmp_path / "hyp.rttm"
    hyp.write_text(ref.read_text(encoding="utf-8"), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(ROOT / "eval" / "der.py"),
                           "--hyp", str(hyp), "--ref", str(ref),
                           "--collar", "0.25"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    line = proc.stdout.strip()
    assert line.startswith("DER=0.000 ")
    assert "miss=0.000" in line and "confusion=0.000" in line


def test_cli_exit_code_follows_max_der(tmp_path):
    ref = ROOT / "eval" / "audio" / "two_speaker.ref.rttm"
    if not ref.exists():
        pytest.skip("reference not generated")
    hyp = tmp_path / "broken.rttm"
    rows = [ln for ln in ref.read_text(encoding="utf-8").splitlines() if ln][:3]
    hyp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    proc = subprocess.run([sys.executable, str(ROOT / "eval" / "der.py"),
                           "--hyp", str(hyp), "--ref", str(ref),
                           "--max-der", "0.15"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 1
    assert "FAIL DER" in proc.stderr
