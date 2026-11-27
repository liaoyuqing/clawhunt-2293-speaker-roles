"""Feature tests: MFCC shape and determinism, delta, pitch, standardisation."""

from __future__ import annotations

import numpy as np

from ipsr.audio import SR, frame_signal
from ipsr.features import delta, frame_features, mfcc, pitch_track, standardize


def tone(duration, freq=220.0, sr=SR):
    t = np.arange(int(duration * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_mfcc_shape_and_determinism():
    x = tone(1.0)
    a = mfcc(frame_signal(x), n_mfcc=20)
    b = mfcc(frame_signal(x), n_mfcc=20)
    assert a.shape[1] == 20
    assert a.shape == b.shape
    assert np.allclose(a, b)


def test_mfcc_captures_spectral_difference_between_two_pitches():
    low = mfcc(frame_signal(tone(1.0, 110.0)))[5]
    high = mfcc(frame_signal(tone(1.0, 210.0)))[5]
    assert not np.allclose(low, high)
    assert np.abs(low - high).sum() > 1.0


def test_delta_of_a_linear_ramp_is_constant():
    feat = np.arange(40, dtype=float).reshape(20, 2)
    d = delta(feat, width=2)
    assert d.shape == feat.shape
    assert np.allclose(d[3:-3], d[3])


def test_delta_of_constant_feature_is_zero():
    feat = np.ones((30, 4))
    assert np.allclose(delta(feat), 0.0)


def test_pitch_track_recovers_a_known_frequency():
    frames = frame_signal(tone(1.0, 200.0))[:40]
    f0, voiced = pitch_track(frames)
    assert voiced.mean() > 0.9
    assert abs(float(np.median(f0[voiced])) - 200.0) < 6.0


def test_pitch_track_marks_noise_unvoiced():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.2, SR).astype(np.float32)
    _, voiced = pitch_track(frame_signal(noise)[:40])
    assert voiced.mean() < 0.3


def test_frame_features_has_expected_width():
    feat = frame_features(tone(1.0))
    assert feat.shape[1] == 43   # 20 MFCC + 20 delta + log f0 + voiced + harmonic cue


def test_standardize_uses_only_selected_rows_and_has_unit_variance():
    feat = np.vstack([np.full((10, 3), 5.0), np.arange(60, dtype=float).reshape(20, 3)])
    mask = np.zeros(len(feat), dtype=bool)
    mask[10:] = True
    z = standardize(feat, mask)
    assert abs(float(z[10:, 0].mean())) < 1e-9
    assert abs(float(z[10:, 0].std()) - 1.0) < 1e-6
    assert z[0, 0] < -1.0
