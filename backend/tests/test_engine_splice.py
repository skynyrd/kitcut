"""Tests for app.engine.splice: aligned, correlation-adaptive crossfades."""
from __future__ import annotations

import numpy as np
import pytest

from app.engine.splice import crossfade_join, fade_gains, seam_roughness
from tests.engine_synth import pink_noise

SR = 48000


def _power_db(y: np.ndarray, win: int) -> np.ndarray:
    p = np.convolve(y.astype(np.float64) ** 2, np.ones(win) / win, mode="valid")
    return 10 * np.log10(p + 1e-30)


def _tone(f0: float, n: int, rng, sr: int = SR) -> np.ndarray:
    """Harmonic 'voiced' tone (1/k harmonics, a formant bump), RMS 0.1, random phases."""
    t = np.arange(n) / sr
    x = np.zeros(n)
    for k in range(1, 60):
        if k * f0 > 7000:
            break
        amp = (1.0 / k) * (2.0 if 500 < k * f0 < 900 else 1.0)
        x += amp * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 2 * np.pi))
    return 0.1 * x / np.sqrt(np.mean(x**2))


def test_fade_gains_laws():
    ga, gb = fade_gains(1000, 0.0)
    assert np.allclose(ga**2 + gb**2, 1.0)            # equal power
    ga, gb = fade_gains(1000, 1.0)
    assert np.allclose(ga + gb, 1.0)                  # equal gain
    for r in (0.3, 0.7):
        ga, gb = fade_gains(1000, r)
        assert np.allclose(ga**2 + gb**2 + 2 * r * ga * gb, 1.0)
    assert ga[0] > 0.99 and gb[-1] > 0.99 and np.all(np.diff(ga) < 0) and np.all(np.diff(gb) > 0)


def test_room_tone_to_room_tone():
    """(1) Level through the join within ±1 dB of both sides (expected power,
    averaged over 40 joins), roughness like plain room tone."""
    for fade_s in (0.005, 0.010, 0.030):
        profiles, rough = [], []
        for seed in range(40):
            rng = np.random.default_rng(seed)
            a = 0.01 * pink_noise(rng, SR // 2, SR)
            b = 0.01 * pink_noise(rng, SR // 2, SR)
            y, info = crossfade_join(a, b, SR, fade_s=fade_s)
            c = info.a_kept + info.fade // 2
            seg = y[c - SR // 20: c + SR // 20]
            profiles.append(np.convolve(seg**2, np.ones(240) / 240, mode="valid"))
            rough.append(seam_roughness(y, SR, c))
        prof_db = 10 * np.log10(np.mean(profiles, axis=0) / 1e-4)
        assert np.max(np.abs(prof_db)) <= 1.0, (fade_s, np.max(np.abs(prof_db)))
        # plain room tone scored at arbitrary points, same statistic
        plain = [seam_roughness(0.01 * pink_noise(np.random.default_rng(500 + s), SR, SR), SR, SR // 2)
                 for s in range(40)]
        assert np.median(rough) <= np.median(plain) + 1.5
        assert np.max(rough) <= np.max(plain) + 3.0


def test_hum_with_arbitrary_phase():
    """(2) Steady 100 Hz hum with different phases on the two sides: the hum
    amplitude through the join stays within ±1 dB; without alignment the
    opposite-phase case collapses."""
    t = np.arange(SR // 2) / SR
    rng = np.random.default_rng(7)
    phases = list(rng.uniform(0, 2 * np.pi, size=(30, 2))) + [(0.0, np.pi), (1.0, 1.0 + np.pi)]
    for pa, pb in phases:
        a = 0.05 * np.sin(2 * np.pi * 100 * t + pa)
        b = 0.05 * np.sin(2 * np.pi * 100 * t + pb)
        for fade_s in (0.005, 0.010, 0.020):
            y, info = crossfade_join(a, b, SR, fade_s=fade_s)
            c = info.a_kept
            lv = _power_db(y[c - SR // 50: c + info.fade + SR // 50], SR // 100)  # one period
            ref = 10 * np.log10(0.05**2 / 2)
            assert np.max(np.abs(lv - ref)) <= 1.0, (pa, pb, fade_s, info)
            assert info.correlation > 0.5
    a = 0.05 * np.sin(2 * np.pi * 100 * t)
    b = -a
    y, info = crossfade_join(a, b, SR, fade_s=0.010, search_s=0.0)
    c = info.a_kept
    lv = _power_db(y[c: c + info.fade], SR // 400)
    assert lv.min() < 10 * np.log10(0.05**2 / 2) - 10  # deep dip without alignment


def test_voiced_tones_with_different_pitch():
    """(3) Two harmonic tones 1-5 % apart in pitch: no click, level ±1.5 dB.
    A hard cut between the same signals is audibly rougher."""
    rng = np.random.default_rng(3)
    worst_level, worst_rough, hard = 0.0, -99.0, []
    for _ in range(30):
        f1 = rng.uniform(90, 250)
        f2 = f1 * rng.uniform(1.01, 1.05)
        a, b = _tone(f1, SR // 2, rng), _tone(f2, SR // 2, rng)
        for fade_s in (0.005, 0.010, 0.020):
            y, info = crossfade_join(a, b, SR, fade_s=fade_s)
            c = info.a_kept
            win = 2 * int(SR / min(f1, f2))
            lv = _power_db(y[c - 2 * win: c + info.fade + 2 * win], win)
            worst_level = max(worst_level, float(np.max(np.abs(lv - 10 * np.log10(0.01)))))
            worst_rough = max(worst_rough, seam_roughness(y, SR, c + info.fade // 2))
        hard.append(seam_roughness(np.concatenate([a, b]), SR, a.size))
    assert worst_level <= 1.5
    assert worst_rough <= 3.0
    assert np.median(hard) >= worst_rough + 2.0


def test_multichannel_keeps_channels_aligned():
    """(4) The same shift applies to all channels: a stereo pair whose right
    channel is the left one scaled stays exactly that after the join."""
    rng = np.random.default_rng(1)
    t = np.arange(SR // 2) / SR
    left_a = _tone(140.0, t.size, rng)
    left_b = _tone(147.0, t.size, rng)
    a = np.stack([left_a, -0.5 * left_a], axis=1).astype(np.float32)
    b = np.stack([left_b, -0.5 * left_b], axis=1).astype(np.float32)
    y, info = crossfade_join(a, b, SR, fade_s=0.010)
    assert y.shape == (info.length, 2) and y.dtype == np.float32
    assert np.allclose(y[:, 1], -0.5 * y[:, 0], atol=1e-6)
    ym, im = crossfade_join(left_a, left_b, SR, fade_s=0.010)
    assert im.b_offset == info.b_offset
    assert np.allclose(ym, y[:, 0], atol=1e-6)


@pytest.mark.parametrize("fade_s,search_s", [(0.010, 0.004), (0.005, 0.0), (0.0, 0.004), (0.020, 0.002)])
def test_sample_accounting_is_exact(fade_s, search_s):
    """(5) y[:La-F] is a, y[La:] is b[d+F:], b[j] lands at j + b_to_out."""
    rng = np.random.default_rng(2)
    a = _tone(120.0, 20000, rng)
    b = np.concatenate([_tone(125.0, 25000, rng)])
    y, info = crossfade_join(a, b, SR, fade_s=fade_s, search_s=search_s)
    La, Lb, F, d = a.size, b.size, info.fade, info.b_offset
    assert F == round(fade_s * SR)
    assert info.search == round(search_s * SR) and 0 <= d <= 2 * info.search
    assert info.shift == d - info.search
    assert y.size == info.length == La - F + Lb - d
    assert info.a_kept == La - F and info.b_to_out == La - F - d
    assert np.array_equal(y[: La - F], a[: La - F])
    assert np.array_equal(y[La:], b[d + F:])
    j = np.arange(d + F, Lb)
    assert np.array_equal(y[j + info.b_to_out], b[j])
    if F:
        ga, gb = fade_gains(F, info.rho)
        assert np.allclose(y[La - F: La], ga * a[La - F:] + gb * b[d: d + F])


def test_short_inputs_and_errors():
    a = np.ones(10)
    b = np.ones(30)
    y, info = crossfade_join(a, b, SR, fade_s=0.01)
    assert info.fade == 10 and info.search == 10 and y.size == info.length
    with pytest.raises(ValueError):
        crossfade_join(np.zeros((10, 2)), np.zeros((10, 3)), SR, fade_s=0.001)
    # silence on one side: nothing to correlate, equal power, nominal alignment
    y, info = crossfade_join(np.zeros(4800), 0.1 * np.ones(4800), SR, fade_s=0.005)
    assert info.shift == 0 and info.law == "equal-power" and info.correlation == 0.0


def test_seam_roughness_detects_clicks():
    rng = np.random.default_rng(0)
    t = np.arange(SR) / SR
    y = 0.3 * np.sin(2 * np.pi * 150 * t)
    assert abs(seam_roughness(y, SR, SR // 2)) <= 1.0
    k = SR // 2 + 80  # a crest of the 150 Hz sine
    clicked = y.copy()
    clicked[k:] = -clicked[k:]  # phase flip: a hard click
    assert seam_roughness(clicked, SR, k) >= 20.0
    noise = 0.01 * rng.standard_normal(SR)
    spike = noise.copy()
    spike[SR // 2] += 0.2
    assert seam_roughness(spike, SR, SR // 2) >= 6.0
    assert abs(seam_roughness(noise, SR, SR // 2)) <= 3.0
