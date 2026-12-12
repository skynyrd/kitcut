"""Synthetic speech-like audio with exact ground truth, for engine tests.

Elements (all generated with fixed seeds):
* voiced syllables: harmonic tone with a pitch glide, formant shaping, a raised-
  cosine attack and a dB-linear decay (``decay`` = time to fall DECAY_RANGE_DB);
* fricatives (s, sh, f, h): band-shaped noise, used as onsets/tails of syllables;
* stop closures (true silence) followed by a strong short burst;
* breaths: band-shaped noise with slow attack and release;
* clicks (single, lip smacks, mouse double-clicks) and steady noise;
* room tone: pink-ish noise, optional 50/100/150 Hz hum and slow level drift.

Every element is recorded as an ``Event`` with its exact envelope extent and is
added to a clean foreground track (``speech``) and a foreground *power envelope*
(``fg_pow``: Σ amplitude-envelope² × element power), so tests can compute exact
reference points such as "where the decay meets floor + 3 dB". Powers in
``fg_pow`` / ``floor_pow`` count only the band the analysis measures level in
(≥ BAND_LO_HZ, mirroring features.LEVEL_LOW_CUT_HZ): e.g. hum below it and the
low part of pink noise are not part of the "floor" a detector can see.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DECAY_RANGE_DB = 70.0  # syllable decay runs from 0 to -70 dB, then stops
BAND_LO_HZ = 200.0     # ground-truth powers count only energy above this

VOWELS = {  # formant centre frequencies (Hz)
    "a": (730, 1090, 2440),
    "e": (530, 1840, 2480),
    "i": (300, 2200, 2950),
    "o": (570, 840, 2410),
    "u": (320, 870, 2240),
}

FRICATIVE_BANDS = {  # (lo, hi, tilt) band edges in Hz; tilt in dB/octave
    "s": (4000.0, 7600.0, 3.0),
    "sh": (2400.0, 6000.0, 0.0),
    "f": (1200.0, 7600.0, 0.0),
    "h": (500.0, 4500.0, -3.0),
}


@dataclass
class Event:
    kind: str      # syllable | fricative | burst | closure | breath | click | noise
    start: float  # s, first sample where the envelope is non-zero
    end: float    # s, last sample where the envelope is non-zero
    level_db: float  # RMS level of the element at full envelope, dBFS
    meta: dict = field(default_factory=dict)


@dataclass
class Scene:
    sr: int
    x: np.ndarray         # mixture (float64)
    speech: np.ndarray    # clean foreground (everything but room tone)
    noise: np.ndarray     # room tone (+ hum, drift)
    fg_pow: np.ndarray    # exact foreground power envelope per sample (linear)
    floor_pow: np.ndarray  # exact room-tone power per sample (linear, incl. hum)
    events: list[Event]

    def floor_db_at(self, t: float) -> float:
        i = min(max(int(round(t * self.sr)), 0), self.floor_pow.size - 1)
        return float(10 * np.log10(self.floor_pow[i]))

    def of(self, kind: str) -> list[Event]:
        return [e for e in self.events if e.kind == kind]


def band_fraction(sig: np.ndarray, sr: int, lo: float = BAND_LO_HZ) -> float:
    """Fraction of the power of ``sig`` above ``lo`` Hz."""
    S = np.abs(np.fft.rfft(sig)) ** 2
    f = np.fft.rfftfreq(sig.size, 1 / sr)
    tot = S.sum()
    return float(S[f >= lo].sum() / tot) if tot > 0 else 0.0


def _db(p):
    return 10 * np.log10(np.maximum(p, 1e-20))


def _shaped_noise(rng, n, sr, lo, hi, tilt_db_oct=0.0, peaks=()) -> np.ndarray:
    """Unit-RMS noise with a smooth band shape (FFT filtering)."""
    nfft = max(64, 1 << int(np.ceil(np.log2(n + 256))))
    w = rng.standard_normal(nfft)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(nfft, 1 / sr)
    g = np.zeros_like(f)
    edge = 0.15  # octaves of smooth roll-off at each band edge
    with np.errstate(divide="ignore", invalid="ignore"):
        oct_lo = np.log2(np.maximum(f, 1e-3) / lo)
        oct_hi = np.log2(np.maximum(f, 1e-3) / hi)
    g = np.clip(oct_lo / edge + 1, 0, 1) * np.clip(1 - oct_hi / edge, 0, 1)
    g = g * np.power(np.maximum(f, 1.0) / np.sqrt(lo * hi), tilt_db_oct / 6.02)
    for fc, q, gain_db in peaks:
        g = g * (1 + (10 ** (gain_db / 20) - 1) / (1 + ((f - fc) / (fc / q)) ** 2))
    y = np.fft.irfft(W * g, nfft)[:n]
    rms = np.sqrt(np.mean(y**2)) or 1.0
    return y / rms


def pink_noise(rng, n, sr, f_lo=20.0) -> np.ndarray:
    """Unit-RMS pink-ish (1/f) noise."""
    nfft = 1 << int(np.ceil(np.log2(n + 1)))
    W = np.fft.rfft(rng.standard_normal(nfft))
    f = np.fft.rfftfreq(nfft, 1 / sr)
    g = 1 / np.sqrt(np.maximum(f, f_lo))
    g[0] = 0
    y = np.fft.irfft(W * g, nfft)[:n]
    return y / np.sqrt(np.mean(y**2))


def _raised(n) -> np.ndarray:
    """Raised-cosine ramp 0→1 of n samples (first sample > 0)."""
    if n <= 0:
        return np.zeros(0)
    return 0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 1) / (n + 1))


class SceneBuilder:
    def __init__(self, sr: int = 16000, seed: int = 0):
        self.sr = sr
        self.rng = np.random.default_rng(seed)
        self.items: list[tuple[int, np.ndarray, np.ndarray, float]] = []
        self.events: list[Event] = []

    # -- low level -------------------------------------------------------
    def _add(self, t0: float, sig: np.ndarray, env: np.ndarray, level_db: float,
             kind: str, frac: np.ndarray | float | None = None, **meta) -> Event:
        """sig: unit-RMS carrier; env: amplitude envelope (same length); frac:
        in-band power fraction of the carrier (per sample, or measured)."""
        a = 10 ** (level_db / 20)
        s0 = int(round(t0 * self.sr))
        nz = np.flatnonzero(env > 0)
        ev = Event(kind, (s0 + nz[0]) / self.sr, (s0 + nz[-1]) / self.sr, level_db, meta)
        if frac is None:
            frac = band_fraction(sig * env, self.sr)
        self.items.append((s0, sig * env * a, env**2 * a**2 * frac, 0.0))
        self.events.append(ev)
        return ev

    # -- elements --------------------------------------------------------
    def syllable(self, t0: float, *, level_db: float = -16.0, f0: float = 120.0,
                 glide: float = -0.05, vowel: str = "a", attack: float = 0.015,
                 sustain: float = 0.12, decay: float = 0.08) -> Event:
        """Voiced syllable starting at t0; returns its Event. The decay is
        dB-linear: it falls DECAY_RANGE_DB over ``decay`` seconds. Pitches whose
        harmonics stay clear of BAND_LO_HZ (e.g. 90, 140, 250 Hz) give the most
        exact ground truth, since the analysis band edge is not a brick wall."""
        sr = self.sr
        na, ns, nd = int(attack * sr), int(sustain * sr), int(decay * sr)
        n = na + ns + nd
        t = np.arange(n) / sr
        f0t = f0 * (1 + glide * t / max(t[-1], 1e-3)) * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t))
        phase = 2 * np.pi * np.cumsum(f0t) / sr
        fm = VOWELS[vowel]
        bws = (90.0, 110.0, 150.0)
        kmax = int(min(5000, sr / 2 - 300) / f0)
        sig = np.zeros(n)
        p_all = 0.0
        p_band = np.zeros(n)  # in-band harmonic power per sample (pitch glides)
        for k in range(1, kmax + 1):
            fk = k * f0
            h = 1.0 / k  # -6 dB/oct source+radiation
            for F, B in zip(fm, bws):
                h *= 1 / np.sqrt((1 - (fk / F) ** 2) ** 2 + (fk * B / F**2) ** 2)
            sig += h * np.sin(k * phase + self.rng.uniform(0, 2 * np.pi))
            p_all += h * h / 2
            p_band += (k * f0t >= BAND_LO_HZ) * (h * h / 2)
        sig /= np.sqrt(np.mean(sig[na: na + ns] ** 2))
        asp = _shaped_noise(self.rng, n, sr, 500, 6000)
        g_asp = 10 ** (-30 / 20)
        sig = sig + g_asp * asp
        sig /= np.sqrt(np.mean(sig**2))
        frac = (p_band / p_all + g_asp**2 * band_fraction(asp, sr)) / (1 + g_asp**2)
        env = np.concatenate([
            _raised(na),
            np.ones(ns),
            10 ** (-DECAY_RANGE_DB * (np.arange(nd) + 1) / nd / 20),
        ])
        env[-1] = 0.0
        return self._add(t0, sig, env, level_db, "syllable", frac=frac, f0=f0,
                         vowel=vowel, attack=attack, decay=decay)

    def fricative(self, t0: float, dur: float, *, level_db: float, kind: str = "s",
                  attack: float = 0.012, release: float = 0.012) -> Event:
        sr = self.sr
        n = int(dur * sr)
        lo, hi, tilt = FRICATIVE_BANDS[kind]
        hi = min(hi, sr / 2 - 300)
        sig = _shaped_noise(self.rng, n, sr, lo, hi, tilt)
        na, nr = int(attack * sr), int(release * sr)
        env = np.ones(n)
        env[:na] = _raised(na)
        env[n - nr:] = _raised(nr)[::-1]
        env[-1] = 0.0
        return self._add(t0, sig, env, level_db, "fricative", phone=kind)

    def burst(self, t0: float, dur: float, *, level_db: float) -> Event:
        sr = self.sr
        n = int(dur * sr)
        sig = _shaped_noise(self.rng, n, sr, 600, min(7000, sr / 2 - 300))
        na = max(2, int(0.001 * sr))
        env = np.ones(n)
        env[:na] = _raised(na)
        nr = n // 2
        env[n - nr:] = _raised(nr)[::-1]
        env[-1] = 0.0
        return self._add(t0, sig, env, level_db, "burst")

    def breath(self, t0: float, dur: float, *, level_db: float, exhale: bool = False,
               rise: float = 0.4, fall: float = 0.4) -> Event:
        """Band-shaped noise; rise/fall are fractions of ``dur``."""
        sr = self.sr
        n = int(dur * sr)
        if exhale:
            sig = _shaped_noise(self.rng, n, sr, 250, 3500, -2.0, peaks=((900, 2, 6),))
        else:
            sig = _shaped_noise(self.rng, n, sr, 400, min(6500, sr / 2 - 300), -1.0,
                                peaks=((1500, 1.5, 6), (3200, 2, 3)))
        t = np.arange(n) / sr
        wob = 1 + 0.12 * np.sin(2 * np.pi * self.rng.uniform(3, 7) * t + self.rng.uniform(0, 6))
        na, nr = int(rise * n), int(fall * n)
        env = np.ones(n)
        env[:na] = _raised(na)
        env[n - nr:] = _raised(nr)[::-1]
        env = env * wob
        env[-1] = 0.0
        return self._add(t0, sig, env, level_db, "breath", exhale=exhale)

    def click(self, t0: float, *, level_db: float, style: str = "single") -> Event:
        """Short transient(s): 'single' (~5 ms), 'smack' (2-3 within ~30 ms),
        'mouse' (two clicks ~40 ms apart). level_db is the RMS of the click body."""
        sr = self.sr
        offs = {"single": [0.0], "smack": [0.0, 0.009, 0.022], "mouse": [0.0, 0.04]}[style]
        n = int((offs[-1] + 0.008) * sr)
        sig = np.zeros(n)
        env = np.zeros(n)
        m = int(0.006 * sr)
        tt = np.arange(m) / sr
        for o in offs:
            fc = self.rng.uniform(1500, 5000)
            tau = self.rng.uniform(0.0006, 0.0015)
            s = int(o * sr)
            sig[s: s + m] += np.sin(2 * np.pi * fc * tt) * np.exp(-tt / tau)
            env[s: s + m] = 1.0
        rms = np.sqrt(np.mean(sig[env > 0] ** 2))
        sig = np.where(env > 0, sig / rms, 0.0)
        # envelope is 1 where the click lives, so fg_pow is its body power
        env[-1] = 0.0
        return self._add(t0, sig, env, level_db, "click", style=style)

    def steady_noise(self, t0: float, dur: float, *, level_db: float) -> Event:
        sr = self.sr
        n = int(dur * sr)
        sig = _shaped_noise(self.rng, n, sr, 200, min(7000, sr / 2 - 300), -3.0)
        nr = int(0.015 * sr)
        env = np.ones(n)
        env[:nr] = _raised(nr)
        env[n - nr:] = _raised(nr)[::-1]
        env[-1] = 0.0
        return self._add(t0, sig, env, level_db, "noise")

    # -- composite helpers -----------------------------------------------
    def word(self, t0: float, *, level_db: float = -16.0, f0: float = 120.0,
             n_syl: int = 2, onset: str | None = None, tail: str | None = None,
             stop: bool = False) -> tuple[float, float]:
        """A word: optional fricative onset, n_syl syllables (optionally with a
        stop closure + burst between the first two), optional fricative tail.
        Returns (first non-zero sample time, end of the audible part) where the
        end is the end of the last element (its decay reaches -70 dB)."""
        rng = self.rng
        t = t0
        first = None
        if onset:
            fdur = rng.uniform(0.05, 0.12) if onset != "h" else rng.uniform(0.04, 0.08)
            lvl = level_db - rng.uniform(15, 20)
            ev = self.fricative(t, fdur, level_db=lvl, kind=onset,
                                attack=rng.uniform(0.010, 0.020), release=0.012)
            first = ev.start
            t = t + fdur - 0.012  # vowel attack overlaps the fricative release
        last_end = t
        for k in range(n_syl):
            vowel = rng.choice(list(VOWELS))
            lvl = level_db + rng.uniform(-3, 3)
            closing = stop and k == 0 and n_syl > 1
            is_last = k == n_syl - 1
            decay = rng.uniform(0.010, 0.020) if closing else (
                rng.uniform(0.040, 0.150) if is_last else rng.uniform(0.030, 0.060))
            ev = self.syllable(t, level_db=lvl, f0=f0 * rng.uniform(0.92, 1.08),
                               vowel=vowel, attack=rng.uniform(0.010, 0.030),
                               sustain=rng.uniform(0.06, 0.16), decay=decay)
            if first is None:
                first = ev.start
            last_end = ev.end
            if closing:
                cdur = rng.uniform(0.035, 0.10)
                c0 = ev.end + 1 / self.sr
                self.events.append(Event("closure", c0, c0 + cdur, -np.inf))
                bdur = rng.uniform(0.012, 0.025)
                b = self.burst(c0 + cdur, bdur, level_db=lvl - rng.uniform(4, 8))
                t = b.end + rng.uniform(0.0, 0.010)
            elif is_last and tail:
                # tail fricative starts as the vowel decay begins
                fstart = ev.end - decay + 0.004
                fdur = rng.uniform(0.06, 0.14)
                fe = self.fricative(fstart, fdur, level_db=lvl - rng.uniform(15, 20),
                                    kind=tail, attack=0.012, release=rng.uniform(0.010, 0.020))
                last_end = max(last_end, fe.end)
            else:
                t = ev.end - decay * 0.5  # next syllable starts during the decay
        return float(first), float(last_end)

    # -- render ----------------------------------------------------------
    def render(self, duration: float, *, room_db: float = -60.0, hum_db: float | None = None,
               drift_db: float = 0.0, drift_period: float = 20.0) -> Scene:
        sr = self.sr
        n = int(round(duration * sr))
        speech = np.zeros(n)
        fg_pow = np.zeros(n)
        for s0, sig, pw, _ in self.items:
            a, b = max(0, s0), min(n, s0 + sig.size)
            if b > a:
                speech[a:b] += sig[a - s0: b - s0]
                fg_pow[a:b] += pw[a - s0: b - s0]
        t = np.arange(n) / sr
        room = pink_noise(self.rng, n, sr) * 10 ** (room_db / 20)
        gain = 10 ** (drift_db * np.sin(2 * np.pi * t / drift_period) / 20) if drift_db else 1.0
        room = room * gain
        floor_pow = np.full(n, 10 ** (room_db / 10) * band_fraction(room, sr)) * (
            gain**2 if drift_db else 1.0)
        if hum_db is not None:
            hum = np.zeros(n)
            hp = 0.0
            for k, rel in ((1, 0.0), (2, -6.0), (3, -12.0)):
                amp = np.sqrt(2) * 10 ** ((hum_db + rel) / 20)  # RMS = hum_db + rel
                hum += amp * np.sin(2 * np.pi * 50 * k * t + self.rng.uniform(0, 6.3))
                if 50 * k >= BAND_LO_HZ:
                    hp += 10 ** ((hum_db + rel) / 10)
            room = room + hum
            floor_pow = floor_pow + hp
        events = sorted(self.events, key=lambda e: e.start)
        return Scene(sr, speech + room, speech, room, fg_pow, floor_pow, events)


# ----------------------------------------------------------------------
# Ground-truth helpers
# ----------------------------------------------------------------------
def units(scene: Scene, kinds=("syllable", "fricative", "burst")) -> list[tuple[float, float]]:
    """Maximal stretches where speech elements of the given kinds have a
    non-zero envelope (merged across overlaps), in seconds."""
    sr = scene.sr
    m = np.zeros(scene.x.size, bool)
    for e in scene.events:
        if e.kind in kinds:
            m[int(round(e.start * sr)): int(round(e.end * sr)) + 1] = True
    d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
    s, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(a / sr, (b - 1) / sr) for a, b in zip(s, en)]


def audible_end(scene: Scene, t_lo: float, t_hi: float, above_db: float = 3.0) -> float | None:
    """Last time in [t_lo, t_hi] where the foreground level is ≥ floor + above_db."""
    sr = scene.sr
    a, b = int(t_lo * sr), int(t_hi * sr) + 1
    ok = _db(scene.fg_pow[a:b]) >= _db(scene.floor_pow[a:b]) + above_db
    idx = np.flatnonzero(ok)
    return None if idx.size == 0 else (a + idx[-1]) / sr


def audible_span(scene: Scene, ev: Event, above_db: float = 0.0) -> tuple[float, float] | None:
    """Part of an element whose own level is ≥ floor + above_db."""
    sr = scene.sr
    a, b = int(round(ev.start * sr)), int(round(ev.end * sr)) + 1
    # own power envelope of this element only: recompute from its level and the
    # foreground power (exact when it does not overlap other elements)
    ok = _db(scene.fg_pow[a:b]) >= _db(scene.floor_pow[a:b]) + above_db
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return None
    return (a + idx[0]) / sr, (a + idx[-1]) / sr


# ----------------------------------------------------------------------
# Ready-made scenes and scoring used by several tests
# ----------------------------------------------------------------------
def speech_scene(seed: int, room_db: float, *, hum_db: float | None = None,
                 drift_db: float = 0.0, drift_period: float = 20.0, dense: bool = False,
                 duration: float = 30.0, sr: int = 16000) -> Scene:
    """Words (1-3 syllables, f0 90/140/250 Hz, fricative onsets/tails, stop
    closures) at -16 dBFS separated by pauses of 0.12-0.6 s (0-0.08 s if
    ``dense``), over room tone."""
    b = SceneBuilder(sr=sr, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    t = 0.4
    while t < duration - 1.5:
        onset = rng.choice([None, None, "s", "sh", "f", "h"])
        tail = rng.choice([None, None, "s", "sh"])
        _, e = b.word(t, onset=onset, tail=tail, stop=rng.random() < 0.6,
                      n_syl=int(rng.integers(1, 4)), f0=float(rng.choice([90.0, 140.0, 250.0])))
        t = e + (rng.uniform(0.0, 0.08) if dense else rng.uniform(0.12, 0.6))
    return b.render(duration, room_db=room_db, hum_db=hum_db, drift_db=drift_db,
                    drift_period=drift_period)


@dataclass
class ActivityScore:
    onset_ms: np.ndarray    # detected - true onset, per isolated unit onset
    offset_ms: np.ndarray   # detected end - audible end (floor + 3 dB), per unit end
    closures: list          # (closure s, inactive frames inside, active frames in its middle)
    bursts_active: list     # per burst: any active frame inside
    silence_active: float   # fraction of "pure room tone" frames that are active
    silence_isolated_max: int  # longest active run (frames) inside pure room tone
    floor_err_db: float     # median (floor_db - true floor) over pure room tone


def score_activity(sc: Scene, f) -> ActivityScore:
    """Compare ``f.active`` (a features.Features) with the scene's ground truth.

    Onsets are scored for units whose predecessor is audible-over by at least
    40 ms before; offsets for units followed by ≥ 40 ms before the next one.
    The true offset is the last moment the foreground is ≥ floor + 3 dB."""
    d = np.diff(np.concatenate(([0], f.active.astype(np.int8), [0])))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    rs = np.array([f.edge(i) for i in s])
    re_ = np.array([f.edge(i) for i in e])
    U = units(sc)
    ends = [audible_end(sc, a, b) for a, b in U]
    on, off = [], []
    for k, (a, b) in enumerate(U):
        prev_end = ends[k - 1] if k else None
        if (prev_end is None or prev_end <= a - 0.04) and a > 0.05:
            sel = np.flatnonzero((re_ >= a - 0.02) & (rs <= a + 0.03))
            on.append(rs[sel[0]] - a if sel.size else np.nan)
        T = ends[k]
        nxt = U[k + 1][0] if k + 1 < len(U) else None
        if T is not None and (nxt is None or nxt >= T + 0.04):
            sel = np.flatnonzero(rs < T)
            off.append(re_[sel[-1]] - T if sel.size else np.nan)
    tf = np.arange(f.n) * f.hop_s
    clo = []
    for ev in sc.of("closure"):
        m = (tf >= ev.start) & (tf <= ev.end)
        mid = (tf >= ev.start + 0.010) & (tf <= ev.end - 0.010)
        clo.append((ev.end - ev.start, int((~f.active[m]).sum()), int(f.active[mid].sum())))
    bur = [bool(f.active[(tf >= ev.start) & (tf <= ev.end)].any()) for ev in sc.of("burst")]
    # pure room tone: no foreground above floor - 20 dB within ± 12 ms
    fg = _db(sc.fg_pow)
    fl = _db(sc.floor_pow)
    loud = (fg > fl - 20).astype(float)
    w = int(0.012 * sc.sr)
    near = np.convolve(loud, np.ones(2 * w + 1), mode="same") > 0
    idx = np.minimum((tf * sc.sr).astype(int), sc.x.size - 1)
    sil = ~near[idx]
    act = f.active & sil
    dd = np.diff(np.concatenate(([0], act.astype(np.int8), [0])))
    lens = np.flatnonzero(dd == -1) - np.flatnonzero(dd == 1)
    ferr = float(np.median(f.floor_db[sil] - fl[idx][sil])) if sil.any() else float("nan")
    return ActivityScore(np.array(on) * 1000, np.array(off) * 1000, clo, bur,
                         float(act.sum() / max(sil.sum(), 1)), int(lens.max()) if lens.size else 0,
                         ferr)


BREATH_PAUSE_KINDS = ["iso", "iso", "pre", "pre", "post", "click", "clickbreath", "noise",
                      "none", "post0"]


def breath_scene(seed: int, room_db: float, *, n_pauses: int = 24, speech_db: float = -16.0,
                 sr: int = 16000) -> tuple[Scene, list[tuple[str, float, float, list[Event]]]]:
    """Words separated by pauses of different kinds; returns the scene and, per
    pause, (kind, end of the previous word, start of the next word, breaths).

    Kinds: iso (breath alone in the pause), pre (inhale running into the next
    word within 0-25 ms), post / post0 (exhale 50-200 ms / 0-20 ms after the
    word), click (a click, smack or mouse click, no breath), clickbreath (a
    click then an inhale), noise (steady noise 10-20 dB above the room, no
    breath), none (room tone only). Breaths are 0.15-0.6 s, 12-25 dB below the
    word level; words have fricative onsets/tails (s, ş, f, h) and stops."""
    b = SceneBuilder(sr=sr, seed=seed)
    rng = np.random.default_rng(seed + 77)
    t = 0.5
    pauses = []
    _, e = b.word(t, level_db=speech_db, onset=rng.choice([None, "s", "sh", "f", "h"]),
                  tail=rng.choice([None, "s", "sh"]), n_syl=2)
    prev_end = e
    for k in range(n_pauses):
        kind = BREATH_PAUSE_KINDS[(k + seed) % len(BREATH_PAUSE_KINDS)]
        t = prev_end
        truth: list[Event] = []
        bl = speech_db - rng.uniform(12, 25)
        bd = rng.uniform(0.15, 0.6)
        if kind == "iso":
            t += rng.uniform(0.08, 0.3)
            ev = b.breath(t, bd, level_db=bl, exhale=rng.random() < 0.3)
            truth.append(ev)
            t = ev.end + rng.uniform(0.08, 0.3)
        elif kind == "pre":
            t += rng.uniform(0.1, 0.3)
            ev = b.breath(t, bd, level_db=bl)
            truth.append(ev)
            t = ev.end + rng.uniform(0.0, 0.025)
        elif kind in ("post", "post0"):
            t += rng.uniform(0.05, 0.2) if kind == "post" else rng.uniform(0.0, 0.02)
            ev = b.breath(t, bd, level_db=bl, exhale=True)
            truth.append(ev)
            t = ev.end + rng.uniform(0.1, 0.3)
        elif kind == "click":
            t += rng.uniform(0.1, 0.3)
            b.click(t, level_db=speech_db - rng.uniform(5, 25),
                    style=str(rng.choice(["single", "smack", "mouse"])))
            t += rng.uniform(0.15, 0.4)
        elif kind == "clickbreath":
            t += rng.uniform(0.1, 0.2)
            b.click(t, level_db=speech_db - rng.uniform(5, 20), style=str(rng.choice(["single", "smack"])))
            t += rng.uniform(0.06, 0.15)
            ev = b.breath(t, bd, level_db=bl)
            truth.append(ev)
            t = ev.end + rng.uniform(0.08, 0.3)
        elif kind == "noise":
            t += rng.uniform(0.1, 0.3)
            ev = b.steady_noise(t, rng.uniform(0.4, 2.5), level_db=room_db + rng.uniform(10, 20))
            t = ev.end + rng.uniform(0.1, 0.3)
        else:
            t += rng.uniform(0.2, 0.6)
        onset = rng.choice([None, None, "s", "sh", "f", "h"])
        s, e = b.word(t, level_db=speech_db, onset=onset, tail=rng.choice([None, None, "s", "sh"]),
                      n_syl=int(rng.integers(1, 4)), stop=rng.random() < 0.4)
        pauses.append((kind, prev_end, s, truth))
        prev_end = e
    return b.render(prev_end + 0.5, room_db=room_db), pauses
