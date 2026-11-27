"""End-to-end tests over the shipped fictional samples (AC1 and AC2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ipsr.diarize import diarize_file, speaker_share
from ipsr.metrics import score_files
from ipsr.rttm import Turn, write_rttm

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def samples():
    audio = ROOT / "eval" / "audio"
    two = audio / "two_speaker.wav"
    three = audio / "three_speaker.wav"
    if not (two.exists() and three.exists()):
        pytest.skip("run scripts/make_samples.py first")
    return two, three


def hypothesis(result, uri):
    return [Turn(uri=uri, start=s.start, duration=round(s.end - s.start, 3),
                 speaker=s.speaker) for s in result.segments]


def test_two_speaker_sample_identifies_two_speakers(samples, tmp_path):
    two, _ = samples
    result = diarize_file(two)
    assert len(result.speakers) == 2
    share = speaker_share(result)
    assert min(share.values()) > 0.30


def test_two_speaker_sample_der_is_at_most_fifteen_percent(samples, tmp_path):
    two, _ = samples
    result = diarize_file(two)
    hyp = tmp_path / "two.hyp.rttm"
    write_rttm(hyp, hypothesis(result, "two_speaker"))
    der = score_files(ROOT / "eval" / "audio" / "two_speaker.ref.rttm", hyp,
                      collar=0.25)
    assert der.der <= 0.15, der.as_line()
    assert der.components == pytest.approx(der.der, abs=1e-3)
    assert der.total_speech > 15.0


def test_der_is_not_zero_without_the_collar(samples, tmp_path):
    """The threshold must be earned by the pipeline, not by the collar alone."""
    two, _ = samples
    result = diarize_file(two)
    hyp = tmp_path / "two.hyp.rttm"
    write_rttm(hyp, hypothesis(result, "two_speaker"))
    der = score_files(ROOT / "eval" / "audio" / "two_speaker.ref.rttm", hyp,
                      collar=0.0)
    assert der.der <= 0.15


def test_der_rises_when_one_speaker_is_dropped(samples, tmp_path):
    two, _ = samples
    result = diarize_file(two)
    hyp_turns = [t for t in hypothesis(result, "two_speaker")
                 if t.speaker == result.segments[0].speaker]
    hyp = tmp_path / "broken.hyp.rttm"
    write_rttm(hyp, hyp_turns)
    der = score_files(ROOT / "eval" / "audio" / "two_speaker.ref.rttm", hyp,
                      collar=0.25)
    assert der.der > 0.15
    assert der.miss > 0.15


def test_three_speaker_sample_finds_three_speakers(samples, tmp_path):
    _, three = samples
    result = diarize_file(three)
    assert len(result.speakers) == 3
    share = speaker_share(result)
    assert all(0.10 <= value <= 0.70 for value in share.values())
    assert sum(share.values()) == pytest.approx(1.0, abs=0.01)


def test_three_speaker_sample_der_is_low_but_secondary(samples, tmp_path):
    _, three = samples
    result = diarize_file(three)
    hyp = tmp_path / "three.hyp.rttm"
    write_rttm(hyp, hypothesis(result, "three_speaker"))
    der = score_files(ROOT / "eval" / "audio" / "three_speaker.ref.rttm", hyp,
                      collar=0.25)
    assert der.der <= 0.15, der.as_line()


def test_pipeline_is_deterministic(samples):
    two, _ = samples
    a = diarize_file(two)
    b = diarize_file(two)
    assert [(s.start, s.end, s.speaker) for s in a.segments] == [
        (s.start, s.end, s.speaker) for s in b.segments]


def test_merging_joins_short_pauses_within_one_speaker(samples):
    two, _ = samples
    result = diarize_file(two)
    gaps = [round(result.segments[i + 1].start - result.segments[i].end, 3)
            for i in range(len(result.segments) - 1)
            if result.segments[i].speaker == result.segments[i + 1].speaker]
    assert all(gap >= 1.5 for gap in gaps)


def test_eval_script_asserts_both_samples(samples):
    proc = subprocess.run([sys.executable, str(ROOT / "eval" / "run_eval.py"),
                           "--out", "out"],
                          capture_output=True, text=True, timeout=600,
                          cwd=str(ROOT))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((ROOT / "out" / "eval-report.json").read_text(encoding="utf-8"))
    assert report["two_speaker"]["der"] <= 0.15
    assert report["three_speaker"]["speakers"] == 3
