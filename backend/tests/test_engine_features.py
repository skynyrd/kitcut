"""Ground-truth tests for app.engine.features (synthetic audio, fixed seeds)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from app.engine.features import (
    Features,
    analyze,
    deepest_valley,
    mask_runs,
    quiet_point,
    runs,
)
from tests.engine_synth import (
    SceneBuilder,
    _shaped_noise,
    pink_noise,
    score_activity,
    speech_scene,
)

SR = 16000
SEEDS = (0, 1, 2)

# Acceptance windows (ms) from the engine spec.
ONSET_EARLY_MS, ONSET_LATE_MS = -15.0, 5.0
OFFSET_EARLY_MS, OFFSET_LATE_MS = -1.0, 30.0  # -1 ms: sub-frame rounding of the edge


def _collect(scenes):
    on, off, clo, bur, sil, iso, ferr = [], [], [], [], [], [], []
    for sc in scenes:
        f = analyze(sc.x, sc.sr)
        s = score_activity(sc, f)
        on += list(s.onset_ms)
        off += list(s.offset_ms)
        clo += s.closures
        bur += s.bursts_active
        sil.append(s.silence_active)
        iso.append(s.silence_isolated_max)
        ferr.append(s.floor_err_db)
    return np.array(on), np.array(off), clo, bur, max(sil), max(iso), ferr


def _assert_strict(on, off, clo, bur, sil, iso, ferr):
    assert on.size > 50 and off.size > 50
    assert not np.isnan(on).any() and not np.isnan(off).any()
    bad_on = on[(on < ONSET_EARLY_MS) | (on > ONSET_LATE_MS)]
    bad_off = off[(off < OFFSET_EARLY_MS) | (off > OFFSET_LATE_MS)]
    assert bad_on.size == 0, f"onset errors outside window (ms): {np.round(bad_on, 1)}"
    assert bad_off.size == 0, f"offset errors outside window (ms): {np.round(bad_off, 1)}"
    # every stop closure (35-100 ms) is inactive in its middle; every burst is active
    assert clo and all(mid_active == 0 and inactive > 0 for _, inactive, mid_active in clo)
    assert bur and all(bur)
    # pure room tone: at most rare isolated frames
    assert sil <= 0.002 and iso <= 2
    assert all(abs(e) <= 1.5 for e in ferr), ferr


@pytest.mark.parametrize("room_db", [-72.0, -60.0, -50.0, -45.0])
def test_activity_matches_ground_truth(room_db):
    _assert_strict(*_collect(speech_scene(s, room_db) for s in SEEDS))


def test_activity_loud_room_tone():
    """At -40 dBFS room tone weak fricative onsets (15-20 dB below the vowel,
    i.e. only a few dB above the room) are caught a few ms late."""
    on, off, clo, bur, sil, iso, ferr = _collect(speech_scene(s, -40.0) for s in SEEDS)
    assert not np.isnan(on).any()
    assert np.mean((on >= ONSET_EARLY_MS) & (on <= ONSET_LATE_MS)) >= 0.85
    assert on.min() >= ONSET_EARLY_MS and on.max() <= 12.0
    assert np.all((off >= OFFSET_EARLY_MS) & (off <= OFFSET_LATE_MS))
    assert all(b for b in bur)
    assert sil <= 0.002


def test_activity_with_mains_hum():
    _assert_strict(*_collect(speech_scene(s, -60.0, hum_db=-50.0) for s in SEEDS))


def test_activity_with_slow_drift():
    """Room tone drifting ±6 dB over a minute."""
    scenes = (speech_scene(s, -55.0, drift_db=6.0, drift_period=60.0, duration=60.0) for s in (0, 1))
    _assert_strict(*_collect(scenes))


def test_activity_dense_speech():
    """Almost all speech: pauses of 0-80 ms, little room tone to learn from."""
    on, off, clo, bur, sil, iso, ferr = _collect(speech_scene(s, -55.0, dense=True) for s in SEEDS)
    assert np.all((on >= ONSET_EARLY_MS) & (on <= ONSET_LATE_MS))
    assert np.all((off >= OFFSET_EARLY_MS) & (off <= OFFSET_LATE_MS))
    assert all(mid == 0 for _, _, mid in clo) and all(bur)


def test_low_soft_voice():
    """Low male voice (f0 80-95 Hz) at -30 dBFS (soft talker): voiced onsets
    caught although the fundamental lies below the speech band."""
    b = SceneBuilder(seed=11)
    rng = np.random.default_rng(11)
    starts = []
    t = 0.5
    for _ in range(25):
        ev = b.syllable(t, level_db=-30.0, f0=float(rng.uniform(80, 95)), attack=0.02,
                        sustain=0.12, decay=0.08)
        starts.append(ev.start)
        t = ev.end + rng.uniform(0.2, 0.5)
    sc = b.render(t + 0.5, room_db=-62.0)
    f = analyze(sc.x, SR)
    s = score_activity(sc, f)
    assert s.onset_ms.size == len(starts)
    assert np.all((s.onset_ms >= ONSET_EARLY_MS) & (s.onset_ms <= ONSET_LATE_MS)), s.onset_ms
    assert np.all((s.offset_ms >= OFFSET_EARLY_MS) & (s.offset_ms <= OFFSET_LATE_MS)), s.offset_ms
    assert -36.0 <= f.speech_db <= -28.0


def _words(b: SceneBuilder, t0: float, t1: float, rng) -> list[tuple[float, float]]:
    out = []
    t = t0
    while t < t1:
        s, e = b.word(t, n_syl=2, f0=140.0)
        out.append((s, e))
        t = e + rng.uniform(0.6, 1.0)
    return out


def test_near_silent_head_does_not_define_the_floor():
    """A clip that starts with 1.5 s of near-silence (-100 dBFS: a gated or
    muted start) followed by room tone at -60: nothing in the quiet head is
    active, and the room tone after it is inactive within 0.3 s."""
    for seed in (0, 1, 2):
        b = SceneBuilder(seed=seed)
        rng = np.random.default_rng(seed)
        head = 1.5
        words = _words(b, head + 2.0, 9.0, rng)
        sc = b.render(10.0, room_db=-60.0)
        x = sc.x.copy()
        n_head = int(head * SR)
        x[:n_head] = pink_noise(rng, n_head, SR) * 10 ** (-100 / 20)
        f = analyze(x, SR)
        t = np.arange(f.n) * f.hop_s
        assert not f.active[t < head - 0.01].any()
        quiet_room = (t >= head + 0.3) & (t < words[0][0] - 0.05)
        assert not f.active[quiet_room].any()
        # the floor after the head is the room tone, not the head
        assert abs(float(np.median(f.floor_db[quiet_room])) - sc.floor_db_at(head + 1.0)) <= 1.5
        for s, e in words:
            assert f.active[(t >= s + 0.02) & (t <= s + 0.05)].all()


def test_dropout_in_the_middle():
    """0.4 s of digital silence inside room tone (an edit or a dropout)."""
    b = SceneBuilder(seed=5)
    rng = np.random.default_rng(5)
    words = _words(b, 0.5, 4.0, rng) + _words(b, 6.5, 9.0, rng)
    sc = b.render(10.0, room_db=-58.0)
    x = sc.x.copy()
    gap = (5.0, 5.4)
    x[int(gap[0] * SR): int(gap[1] * SR)] = 0.0
    f = analyze(x, SR)
    t = np.arange(f.n) * f.hop_s
    assert np.isfinite(f.level_db).all() and np.isfinite(f.floor_db).all()
    pause = (t > max(e for _, e in words if e < gap[0]) + 0.05) & (t < 6.45)
    room_after = pause & (t >= gap[1] + 0.3)
    assert not f.active[(t > gap[0] + 0.01) & (t < gap[1] - 0.01)].any()
    assert not f.active[room_after].any()


def test_rumble_in_pauses_is_not_activity():
    """Low-frequency rumble bursts (< 100 Hz: handling, desk thumps, HVAC)
    20-30 dB above the room tone in the pauses do not make them active, and
    speech onsets are unaffected."""
    sc = speech_scene(3, -62.0)
    rng = np.random.default_rng(3)
    n = sc.x.size
    rumble = _shaped_noise(rng, n, SR, 15, 90, -6.0)
    # bursts of 0.2-0.6 s placed in the pauses only
    env = np.zeros(n)
    fg = 10 * np.log10(np.maximum(sc.fg_pow, 1e-20))
    quiet = fg < 10 * np.log10(sc.floor_pow) - 30
    d = np.diff(np.concatenate(([0], quiet.astype(np.int8), [0])))
    for a, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if (e - a) / SR >= 0.35:
            m = min(e - a - int(0.05 * SR), int(rng.uniform(0.2, 0.6) * SR))
            s0 = a + int(0.025 * SR)
            env[s0: s0 + m] = np.hanning(m)
    rumble_level = 10 ** ((-62.0 + rng.uniform(20, 30)) / 20)
    x = sc.x + rumble * env * rumble_level / np.sqrt(np.mean((rumble * env)[env > 0] ** 2))
    f_clean = analyze(sc.x, SR)
    f = analyze(x, SR)
    s_clean, s = score_activity(sc, f_clean), score_activity(sc, f)
    burst = env > 0.5
    assert burst.sum() > SR  # over a second of rumble, 20-30 dB above the room
    assert 10 * np.log10(np.mean(x[burst] ** 2)) >= -62.0 + 15.0
    assert s.silence_active <= 0.002, s.silence_active
    assert s.onset_ms.size == s_clean.onset_ms.size
    assert np.all((s.onset_ms >= ONSET_EARLY_MS) & (s.onset_ms <= ONSET_LATE_MS))
    assert np.max(np.abs(s.onset_ms - s_clean.onset_ms)) <= 5.0


def test_digital_silence_and_tiny_inputs():
    for x in (np.zeros(SR * 3), np.zeros(10), np.zeros(0), np.full(SR, 1e-9)):
        f = analyze(x, SR)
        for arr in (f.level_db, f.hf_db, f.voicing, f.floor_db, f.hf_floor_db):
            assert np.isfinite(arr).all()
        assert not f.active.any()
        assert np.isfinite(f.speech_db)


def test_almost_all_silence():
    """One word in a minute of room tone."""
    b = SceneBuilder(seed=8)
    s, e = b.word(30.0, n_syl=3, f0=140.0)
    sc = b.render(60.0, room_db=-65.0)
    f = analyze(sc.x, SR)
    t = np.arange(f.n) * f.hop_s
    assert f.active[(t > s + 0.03) & (t < s + 0.1)].all()
    assert not f.active[(t < s - 0.05) | (t > e + 0.05)].any()
    assert -22.0 <= f.speech_db <= -12.0
    assert abs(float(np.median(f.floor_db)) - sc.floor_db_at(10.0)) <= 1.0


def test_multichannel_input_is_analysed_as_mean():
    sc = speech_scene(0, -60.0, duration=8.0)
    st = np.stack([sc.x, sc.x], axis=1).astype(np.float32)
    f1, f2 = analyze(sc.x, SR), analyze(st, SR)
    assert np.array_equal(f1.active, f2.active)
    assert np.allclose(f1.level_db, f2.level_db, atol=1e-3)


def test_frame_grid_conventions():
    f = analyze(np.zeros(SR), SR)
    assert f.hop_s == pytest.approx(0.005)
    assert f.n == 200
    assert f.time(10) == pytest.approx(0.05)
    assert f.index(0.0524) == 10 and f.index(0.0526) == 11
    assert f.index(-1.0) == 0 and f.index(99.0) == f.n - 1
    assert f.edge(10) == pytest.approx(0.0475)
    assert f.duration == pytest.approx(1.0)


# --------------------------------------------------------------------------
# runs()
# --------------------------------------------------------------------------
def test_runs_describe_what_they_contain():
    b = SceneBuilder(seed=2)
    v = b.syllable(0.5, level_db=-18.0, f0=140.0, sustain=0.2, decay=0.05)
    s = b.fricative(1.5, 0.15, level_db=-34.0, kind="s")
    v2 = b.syllable(2.5, level_db=-18.0, f0=140.0, sustain=0.3, decay=0.05)
    sc = b.render(3.5, room_db=-65.0)
    f = analyze(sc.x, SR)
    rr = runs(f, 0.0, 3.5)
    assert len(rr) == 3
    for r, ev in zip(rr, (v, s, v2)):
        assert r.start <= ev.start + 0.005 and r.end >= ev.end - 0.06
    assert rr[0].voicing > 0.7 and rr[1].voicing < rr[0].voicing - 0.2
    assert rr[1].hf_ratio_db > rr[0].hf_ratio_db + 10
    assert rr[0].peak_db >= rr[0].mean_db
    # clipping to the window, without splitting the run
    w = runs(f, 2.6, 2.7)
    assert len(w) == 1 and w[0].start == pytest.approx(2.6) and w[0].end == pytest.approx(2.7)
    # an explicit mask
    m = np.zeros(f.n, bool)
    m[100:120] = True
    mr = runs(f, 0.0, 3.5, mask=m)
    assert len(mr) == 1 and (mr[0].i0, mr[0].i1) == (100, 120)
    assert mr[0].start == pytest.approx(f.edge(100)) and mr[0].end == pytest.approx(f.edge(120))
    with pytest.raises(ValueError):
        runs(f, 0, 1, mask=np.zeros(3, bool))


def test_mask_runs():
    s, e = mask_runs(np.array([0, 1, 1, 0, 1, 0, 0, 1], bool))
    assert s.tolist() == [1, 4, 7] and e.tolist() == [3, 5, 8]


# --------------------------------------------------------------------------
# deepest_valley()
# --------------------------------------------------------------------------
def _features_from_level(level: np.ndarray, hop: float = 0.005) -> Features:
    z = np.zeros_like(level, dtype=np.float32)
    lv = level.astype(np.float32)
    return Features(SR, hop, lv, z - 90, z, z - 70, -20.0, lv > -60, z - 80, level.size * hop)


def test_deepest_valley_on_constructed_level():
    t = np.arange(400) * 0.005
    # two peaks (-20 dB at 0.5 s, -26 dB at 1.5 s) with a V-shaped dip to -50 at 1.0 s
    level = np.interp(t, [0.0, 0.5, 1.0, 1.5, 2.0], [-40.0, -20.0, -50.0, -26.0, -45.0])
    f = _features_from_level(level)
    v = deepest_valley(f, 0.3, 1.8)
    assert v.t == pytest.approx(1.0, abs=0.006)
    # depth is measured from the lower of the two flanking peaks (-26)
    assert v.depth_db == pytest.approx(-26 - v.level_db, abs=0.5)
    assert 20.0 <= v.depth_db <= 25.0
    # a window without a dip (monotonic): minimum at the edge, depth 0
    v2 = deepest_valley(f, 0.5, 0.9)
    assert v2.depth_db == 0.0 and v2.t >= 0.88


def test_deepest_valley_flat_bottom_returns_middle():
    level = np.full(300, -20.0)
    level[100:160] = -60.0  # 0.5 .. 0.8 s
    f = _features_from_level(level)
    v = deepest_valley(f, 0.2, 1.2)
    assert v.t == pytest.approx(0.645, abs=0.015)
    assert v.depth_db == pytest.approx(40.0, abs=1.0)


# --------------------------------------------------------------------------
# quiet_point()
# --------------------------------------------------------------------------
def test_quiet_point_finds_gap_and_zero_crossing():
    rng = np.random.default_rng(0)
    x = 0.3 * rng.standard_normal(SR)
    # a 3 ms near-silent gap centred 6 ms after the requested time
    g0 = int(0.506 * SR) - 24
    x[g0: g0 + 48] *= 0.001
    q = quiet_point(x, SR, 0.5, radius_s=0.010)
    k = int(round(q * SR))
    assert g0 <= k <= g0 + 48
    # a pure tone: the result is a zero crossing within the radius
    t = np.arange(SR) / SR
    y = 0.5 * np.sin(2 * np.pi * 220 * t + 0.3)
    q = quiet_point(y, SR, 0.25)
    k = int(round(q * SR))
    assert abs(q - 0.25) <= 0.010 + 1e-9
    assert np.sign(y[k - 1]) != np.sign(y[k]) or y[k] == 0.0
    # sample-accurate output and stereo input
    st = np.stack([y, -0.5 * y], axis=1)
    q2 = quiet_point(st, SR, 0.25)
    assert q2 * SR == pytest.approx(round(q2 * SR))
    assert abs(q2 - 0.25) <= 0.010 + 1e-9


def test_quiet_point_edges():
    x = np.zeros(100)
    assert 0.0 <= quiet_point(x, SR, 0.0) <= 100 / SR
    assert 0.0 <= quiet_point(x, SR, 10.0) <= 100 / SR


# --------------------------------------------------------------------------
# speed
# --------------------------------------------------------------------------
def test_analyze_speed_five_minutes():
    rng = np.random.default_rng(0)
    b = SceneBuilder(seed=0)
    t = 0.3
    for _ in range(40):  # some speech; the rest is room tone (same cost)
        _, e = b.word(t, n_syl=2)
        t = e + rng.uniform(0.1, 0.5)
    x = b.render(300.0, room_db=-60.0).x.astype(np.float32)
    analyze(x[: SR * 5], SR)  # warm-up
    t0 = time.perf_counter()
    f = analyze(x, SR)
    dt = time.perf_counter() - t0
    assert f.n == 60000
    assert dt < 3.0, f"analyze took {dt:.2f} s for 5 minutes"  # ~0.7 s on a 4-core VM
