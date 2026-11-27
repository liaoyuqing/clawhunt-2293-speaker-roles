"""VAD tests: silence, tone in silence, short blips and gap bridging."""

from __future__ import annotations

import numpy as np

from ipsr.audio import SR, frame_signal, vad_energy


def tone(duration, freq=220.0, amp=0.5, sr=SR):
    t = np.arange(int(duration * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(duration, sr=SR, floor=1e-4):
    rng = np.random.default_rng(3)
    return (rng.normal(0, floor, int(duration * sr))).astype(np.float32)


def test_frames_have_expected_shape():
    x = tone(1.0)
    frames = frame_signal(x, 25.0, 10.0, SR)
    assert frames.shape[1] == 400
    assert frames.shape[0] == 1 + (len(x) - 400) // 160


def test_all_silence_yields_no_segments():
    got = vad_energy(silence(2.0))
    assert got.segments == []
    assert not got.mask.any()


def test_single_tone_produces_one_segment_covering_it():
    x = np.concatenate([silence(0.5), tone(1.5), silence(0.5)])
    got = vad_energy(x)
    assert len(got.segments) == 1
    start, end = got.segments[0]
    assert 0.3 <= start <= 0.7
    assert 1.8 <= end <= 2.2


def test_short_blip_is_dropped_by_min_speech():
    x = np.concatenate([silence(0.5), tone(0.1), silence(1.0)])
    got = vad_energy(x, min_speech_s=0.4)
    assert got.segments == []


def test_short_gap_is_bridged():
    x = np.concatenate([silence(0.3), tone(1.0), silence(0.1), tone(1.0), silence(0.3)])
    got = vad_energy(x, min_gap_s=0.2)
    assert len(got.segments) == 1


def test_long_gap_is_not_bridged():
    x = np.concatenate([silence(0.3), tone(1.0), silence(1.0), tone(1.0), silence(0.3)])
    got = vad_energy(x, min_gap_s=0.2)
    assert len(got.segments) == 2


def test_threshold_scales_with_noise_floor():
    quiet = vad_energy(np.concatenate([silence(0.5, floor=1e-5), tone(1.0), silence(0.5, floor=1e-5)]))
    loud = vad_energy(np.concatenate([silence(0.5, floor=1e-3), tone(1.0), silence(0.5, floor=1e-3)]))
    assert quiet.threshold < loud.threshold
    assert len(quiet.segments) == len(loud.segments) == 1
