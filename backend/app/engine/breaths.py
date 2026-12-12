"""Breath detection (inhales, exhales, sighs) on top of ``features.Features``.

A breath is noise-like (low voicing), clearly above the noise floor in the
speech band or the HF band, well below the speech level, 0.1-1.5 s long, has
its own rise and fall (or plateau), and is not spectrally a sibilant.

Breaths very often touch speech (an inhale running into the first word, an
exhale right after the last one). Candidate regions are therefore split into
"bumps" at level valleys; a bump containing voiced or loud frames is speech.
A breath is delimited from touching speech at the valley between them, or, when
it runs into/out of the speech with no valley, at the "knee" where the level
leaves the breath's plateau. An unvoiced stretch that is short, sibilant,
wedged between speech without a pause (s, ş, f, h, stop releases), or hanging
on a word through a shallow dip while being nearly as loud as speech (a coda
ş, ç) is never a breath. "Speech" needs ≥ 30 ms of voicing (or speech-level
loudness): noise alone reads as voiced in isolated frames.

Nor is the end of a word: a sound that starts where a word ends (touching it,
or after a stop closure of up to ``ENDING_CLOSURE_S``) and is loud from its
first moment (``loud_start``) carries on from the word: the release and
aspiration of a final k/t, a devoiced final consonant, a whispered final
syllable, a vowel decaying through breathy voice. A breath rises out of the
floor instead (an exhale after a word starts faint). Endings found this way
count as part of the word for the next sound, so a chain of them (release,
then aspiration) stays with the word.

Times are seconds. ``Breath.start``/``end`` are generous on free sides (a cut
outside them does not clip the breath); on a side that touches speech they mark
the transition: the last moment before the speech rises (or the first after it
has decayed), so a cut there clips neither.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .features import Features, _fill_gaps, _hysteresis, mask_runs

# Candidate regions: "excess" = how far the louder of the two bands (speech band,
# HF band) sits above its own floor, median-smoothed so clicks do not count.
EXCESS_SMOOTH_FRAMES = 5    # median filter (25 ms) before anything else
CAND_ON_DB = 3.0            # candidate frames: excess ≥ this ...
CAND_TRIGGER_DB = 6.0       # ... in runs that reach this somewhere
CAND_BRIDGE_S = 0.060       # gaps up to this inside a candidate are bridged
SEARCH_MARGIN_S = 1.5       # look this far beyond [t0, t1] for the full extent

# What counts as speech inside a candidate region.
SPEECH_VOICING = 0.6        # voiced frames ...
SPEECH_MIN_EXCESS_DB = 6.0  # ... that are clearly above the floor, or
SPEECH_NEAR_DB = 6.0        # frames within this of speech_db (loud = speech)
SPEECH_MIN_VOICED_S = 0.030  # voiced stretches shorter than this are ignored:
#                             noise reads as voiced in isolated frames

# Breath acceptance.
BREATH_MIN_S = 0.10
BREATH_MAX_S = 1.5
BREATH_MAX_VOICING = 0.45   # mean voicing over the breath's audible frames
BREATH_BELOW_SPEECH_DB = 6.0  # peak speech-band level ≤ speech_db - this
BREATH_ABOVE_FLOOR_DB = 6.0   # peak excess ≥ this ("clearly above the floor")
BREATH_MIN_RAMP_S = 0.020   # free sides rise/fall to/from peak-6 dB over ≥ this
BREATH_MAX_FLAT = 0.85      # fraction of frames within 3 dB of the peak; above
#                             this the sound is steady noise, not a breath
SIBILANT_RATIO_DB = -1.5    # median per-frame HF/speech-band ratio ≥ this: the
#                             energy is almost all above 2.5 kHz (s, ş, f), so it
#                             is a consonant; breaths measure about -3 to -12 dB

# Splitting from touching speech.
SPLIT_DIP_DB = 4.0          # bumps are separated at valleys at least this deep
SPLIT_RISE_DB = 3.0         # a neighbour starts where the level has risen this
#                             far above the valley (the breath ends there)
SANDWICH_VALLEY_DB = 6.0    # a bump with speech on both sides is a breath only
SANDWICH_PAUSE_S = 0.080    # if on one side the level stays within this of the
#                             floor for this long (a pause), else it is a
#                             consonant (a stop closure is shorter)
GLUED_DIP_DB = 10.0         # a bump whose valley towards adjacent speech is
GLUED_BELOW_SPEECH_DB = 24.0  # shallower than GLUED_DIP_DB is part of the word
#                             (a coda fricative or aspiration: ş, ç, h) unless it
#                             is at least this far below speech_db
ATTACHED_MIN_S = 0.20       # unvoiced lead-in/tail of a speech bump (no valley)
#                             considered as a breath only from this long ...
KNEE_DB = 6.0               # ... cut where the level leaves its plateau by this
ATTACHED_PLATEAU_S = 0.08   # ... and only if it holds within 3 dB of its own
#                             peak this long (a decaying word tail does not)
EDGE_DB = 1.0               # free sides extend while excess ≥ this ...
EDGE_PAD_S = 0.010          # ... plus this pad

# Word endings (never breaths): a sound starting within a stop closure of word
# material that starts loud. Where it starts is measured at its edge (where it
# leaves the word, or rises out of the floor) and, when it touches the word,
# also at the foot of its first rise (after a closure, or a valley in the word's
# decay), where it must then reach its peak quickly. Of the 320 breaths found in
# 338 recordings of read speech without this rule, it calls 72 of the 82 lying
# mostly inside the voice detector's speech endings, and 16 of the other 238
# (half of them partly inside its speech; the rest clicks and decays right after
# a word); synthetic breaths: 0 of 299 (and all 48 faint exhales 20-120 ms after
# a word are still found); synthetic aspirated final stops, devoiced final
# consonants and whispered final syllables called breaths without it: 68 of 144,
# with it: 0.
ENDING_CLOSURE_S = 0.15     # a sound starting this soon after word material ...
ENDING_REACH_S = 0.50       # (word material: speech, or audible frames leading back to
ENDING_AUDIBLE_DB = 4.0     #  speech within this, at least this far above the floor) ...
ENDING_START_S = 0.030      # ... whose first this long is, in the median, ...
ENDING_START_DB = 7.0       # ... at least this far above the floor ...
ENDING_PEAK_DB = 25.0       # ... and at most this far below its own peak (a breath
#                             starting this far below its peak has a rise of its own)
ENDING_RISE_DB = 12.0       # ... (from the foot of the first rise: at most this far)
RISE_TOL_DB = 6.0           # level noise tolerated walking back down a sound's rise

_FREE, _VALLEY, _SPEECH = 0, 1, 2  # what lies beyond a side of a candidate


@dataclass(frozen=True)
class Breath:
    start: float       # s
    end: float         # s
    confidence: float  # 0..1
    touches_speech_before: bool = False  # speech ends at `start` (exhale)
    touches_speech_after: bool = False   # speech starts at `end` (inhale)


def _median_smooth(v: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or v.size < k:
        return v.copy()
    h = k // 2
    p = np.pad(v, h, mode="edge")
    return np.median(sliding_window_view(p, k), axis=1)


def excess_db(f: Features) -> np.ndarray:
    """Per frame: max(level - floor, hf - hf_floor), median-smoothed (dB)."""
    return _median_smooth(_raw_excess(f), EXCESS_SMOOTH_FRAMES)


def _raw_excess(f: Features) -> np.ndarray:
    return np.maximum(f.level_db - f.floor_db, f.hf_db - f.hf_floor_db).astype(np.float64)


def loud_start(ex: np.ndarray, i0: int, i1: int, hop: float, *, start_s: float = ENDING_START_S,
               start_db: float = ENDING_START_DB, peak_db: float = ENDING_PEAK_DB) -> bool:
    """Does the sound in frames [i0, i1) start loud? ``ex``: per-frame dB above
    the floor (louder band, not smoothed). Its first ``start_s`` must be, in the
    median, at least ``start_db`` above the floor and at most ``peak_db`` below
    the sound's own peak: it carries on at the level it starts with instead of
    rising out of the floor like a breath."""
    i0, i1 = max(i0, 0), min(i1, ex.size)
    if i1 - i0 < 1:
        return False
    k = max(1, int(round(start_s / hop)))
    first = float(np.median(ex[i0:min(i0 + k, i1)]))
    return first >= start_db and float(ex[i0:i1].max()) - first <= peak_db


def sound_edge(ex: np.ndarray, i: int, lo: int, hop: float) -> int:
    """Where the sound around frame i leaves the floor, as a breath's free
    side: walking back while ``ex`` (smoothed excess) ≥ EDGE_DB, then
    EDGE_PAD_S earlier; never before frame ``lo``."""
    lo = max(lo, 0)
    j = min(i, ex.size)
    while j > lo and ex[j - 1] >= EDGE_DB:
        j -= 1
    return max(lo, j - int(round(EDGE_PAD_S / hop)))


def rise_foot(ex: np.ndarray, lo: int, i0: int, i1: int, hop: float) -> int:
    """The foot of the first rise of the sound in frames [i0, i1): the lowest
    point passed walking back from its loudest frame within a stop closure and
    ENDING_START_S of i0, while ``ex`` stays ≥ EDGE_DB and within RISE_TOL_DB
    of that lowest point (the walk ends on the floor, or climbing back up the
    word's decay); never before frame ``lo``. ``ex``: excess per frame, not
    smoothed (smoothing fills the short valley before a whispered syllable)."""
    lo = max(lo, 0)
    i1 = min(i1, ex.size)
    if i1 <= i0:
        return max(lo, min(i0, ex.size))
    k = min(i1, i0 + int(round((ENDING_CLOSURE_S + ENDING_START_S) / hop)))
    j = foot = i0 + int(np.argmax(ex[i0:k]))
    while j > lo and ex[j - 1] >= EDGE_DB and ex[j - 1] <= ex[foot] + RISE_TOL_DB:
        j -= 1
        if ex[j] < ex[foot]:
            foot = j
    return foot


def _soft(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _bumps(ex: np.ndarray, a: int, b: int, dip: float) -> list[tuple[int, int, int, int]]:
    """Split frames [a, b) at valleys at least ``dip`` dB below the lower of the
    highest points on either side (recursively, deepest valley first).
    Returns (start, end, left_valley, right_valley) per bump; a valley index
    of -1 means the bump ends at the region edge on that side."""
    out: list[tuple[int, int, int, int]] = []

    def rec(lo: int, hi: int, lv: int, rv: int) -> None:
        if hi - lo >= 3:
            seg = ex[lo:hi]
            lmax = np.maximum.accumulate(seg)
            rmax = np.maximum.accumulate(seg[::-1])[::-1]
            depth = np.minimum(lmax, rmax) - seg
            depth[0] = depth[-1] = 0.0
            k = int(np.argmax(depth))
            if depth[k] >= dip:
                rec(lo, lo + k, lv, lo + k)
                rec(lo + k + 1, hi, lo + k, rv)
                return
        out.append((lo, hi, lv, rv))

    rec(a, b, -1, -1)
    return out


class _Ctx:
    def __init__(self, f: Features):
        self.f = f
        self.ex = excess_db(f)
        self.lv = f.level_db.astype(np.float64)
        self.voi = f.voicing.astype(np.float64)
        self.ratio = (f.hf_db - f.level_db).astype(np.float64)  # ≤ ~0 dB
        voiced = (_median_smooth(self.voi, EXCESS_SMOOTH_FRAMES) >= SPEECH_VOICING) & (
            self.ex >= SPEECH_MIN_EXCESS_DB)
        vs, ve = mask_runs(voiced)
        keep = int(round(SPEECH_MIN_VOICED_S / f.hop_s))
        for s0, s1 in zip(vs, ve):
            if s1 - s0 < keep:
                voiced[s0:s1] = False
        self.speech = voiced | (self.lv >= f.speech_db - SPEECH_NEAR_DB)
        self.raw = _raw_excess(f)
        self.word = self.speech.copy()            # speech plus the word endings found so far
        self.taken = np.zeros(f.n, dtype=bool)    # breaths found so far

    def after_word(self, k: int) -> bool:
        """Does frame k follow word material: walking back, word material is
        reached through audible frames and quiet stretches (a stop closure) no
        longer than ENDING_CLOSURE_S, within ENDING_REACH_S, without passing a
        breath?"""
        hop = self.f.hop_s
        closure = int(round(ENDING_CLOSURE_S / hop))
        quiet = 0
        for i in range(k - 1, max(-1, k - 1 - int(round(ENDING_REACH_S / hop))), -1):
            if self.word[i]:
                return True
            if self.taken[i]:
                return False
            if self.ex[i] >= ENDING_AUDIBLE_DB:
                quiet = 0
            else:
                quiet += 1
                if quiet > closure:
                    return False
        return False

    def ending(self, br: Breath) -> bool:
        """Is the would-be breath the end of the word before it?"""
        f = self.f
        i0, i1 = f.index(br.start), max(f.index(br.end), f.index(br.start) + 1)
        if self.after_word(i0) and loud_start(self.raw, i0, i1, f.hop_s):
            return True  # (a breath's start is its edge already)
        if not br.touches_speech_before:
            return False
        # it starts where the word ends: the sound itself may start after a
        # closure, or after a valley in the word's decay
        j = rise_foot(self.raw, i0, i0, i1, f.hop_s)
        return self.after_word(j) and loud_start(self.raw, j, i1, f.hop_s, peak_db=ENDING_RISE_DB)

    def settle(self, br: Breath | None) -> Breath | None:
        """Record a would-be breath as a breath or (returning None) as a word ending."""
        if br is None:
            return None
        i0, i1 = _frames_in(self.f, br.start, br.end)
        if self.ending(br):
            self.word[i0:i1] = True
            return None
        self.taken[i0:i1] = True
        return br


def _frames_in(f: Features, t0: float, t1: float) -> tuple[int, int]:
    """Frames whose centres lie in [t0, t1)."""
    a = int(np.ceil(t0 / f.hop_s - 1e-9))
    b = int(np.ceil(t1 / f.hop_s - 1e-9))
    return max(a, 0), min(max(b, 0), f.n)


def find_breaths(f: Features, t0: float | None = None, t1: float | None = None) -> list[Breath]:
    """Breaths whose extent intersects [t0, t1] seconds (typically a pause the
    planner is about to cut; default: the whole signal). Regions are examined
    in full even where they run past t0/t1, so a word at the edge of the window
    is recognised as speech."""
    t0 = 0.0 if t0 is None else t0
    t1 = f.duration if t1 is None else t1
    if f.n == 0 or t1 <= t0:
        return []
    c = _Ctx(f)
    a = f.index(t0 - SEARCH_MARGIN_S)
    b = f.index(t1 + SEARCH_MARGIN_S) + 1
    on = _fill_gaps(c.ex[a:b] >= CAND_ON_DB, int(round(CAND_BRIDGE_S / f.hop_s)))
    cand = _hysteresis(on, c.ex[a:b] >= CAND_TRIGGER_DB)
    rs, re_ = mask_runs(cand)
    hi_i = f.index(t1)
    out: list[Breath] = []
    for r0, r1 in zip(rs + a, re_ + a):
        if r0 > hi_i:
            break
        # regions before the window are examined too: an ending found there
        # makes the next sound an ending as well
        for br in _region(c, int(r0), int(r1)):
            if br.end > t0 and br.start < t1:
                out.append(br)
    return out


def _region(c: _Ctx, r0: int, r1: int) -> list[Breath]:
    bumps = _bumps(c.ex, r0, r1, SPLIT_DIP_DB)
    is_sp = [bool(c.speech[u0:u1].any()) for u0, u1, _, _ in bumps]
    found: list[Breath | None] = []
    for j, (u0, u1, lval, rval) in enumerate(bumps):
        left = _FREE if lval < 0 else (_SPEECH if is_sp[j - 1] else _VALLEY)
        right = _FREE if rval < 0 else (_SPEECH if is_sp[j + 1] else _VALLEY)
        if not is_sp[j]:
            pause = max(_pause_len(c, lval), _pause_len(c, rval)) if left == right == _SPEECH else 1.0
            if pause < SANDWICH_PAUSE_S:
                continue  # wedged between speech without a pause: a consonant
            if _glued(c, u0, u1, lval if left == _SPEECH else -1, rval if right == _SPEECH else -1):
                continue
            b0 = _after_valley(c, lval) if lval >= 0 else u0
            b1 = _before_rise(c, rval, u1) if rval >= 0 else u1
            found.append(c.settle(_judge(c, u0, u1, b0, b1, left, right)))
            continue
        # A speech bump: an unvoiced lead-in / tail with no valley may still be
        # a breath glued to the speech; cut it at the knee of its plateau.
        sp = np.flatnonzero(c.speech[u0:u1]) + u0
        first, last = int(sp[0]), int(sp[-1])
        if (first - u0) * c.f.hop_s >= ATTACHED_MIN_S:
            plat = float(np.median(c.ex[u0:first]))
            low = np.flatnonzero(c.ex[u0:first] <= plat + KNEE_DB)
            b1 = u0 + int(low[-1]) + 1 if low.size else u0
            while b1 - 1 > u0 and c.ratio[b1 - 1] >= SIBILANT_RATIO_DB:
                b1 -= 1  # a sibilant onset belongs to the word
            b0 = _after_valley(c, lval) if lval >= 0 else u0
            found.append(c.settle(_judge(c, u0, b1, b0, b1, left, _SPEECH, knee=True)))
        if (u1 - 1 - last) * c.f.hop_s >= ATTACHED_MIN_S:
            plat = float(np.median(c.ex[last + 1:u1]))
            low = np.flatnonzero(c.ex[last + 1:u1] <= plat + KNEE_DB)
            b0 = last + 1 + int(low[0]) if low.size else u1
            while b0 + 1 < u1 and c.ratio[b0] >= SIBILANT_RATIO_DB:
                b0 += 1  # a sibilant word ending belongs to the word
            b1 = _before_rise(c, rval, u1) if rval >= 0 else u1
            found.append(c.settle(_judge(c, b0, u1, b0, b1, _SPEECH, right, knee=True)))
    return [br for br in found if br is not None]


def _pause_len(c: _Ctx, v: int) -> float:
    """Length (s) of the stretch around valley ``v`` that stays within
    SANDWICH_VALLEY_DB of the floor (0 if the valley itself does not)."""
    low = c.ex <= SANDWICH_VALLEY_DB
    if not low[v]:
        return 0.0
    a = v
    while a > 0 and low[a - 1]:
        a -= 1
    b = v + 1
    while b < low.size and low[b]:
        b += 1
    return (b - a) * c.f.hop_s


def _glued(c: _Ctx, u0: int, u1: int, lval: int, rval: int) -> bool:
    """True if bump [u0, u1) hangs on adjacent speech (valley index lval/rval,
    -1 for none) through a shallow valley and is too loud to be a breath."""
    peak = float(c.ex[u0:u1].max())
    dips = [peak - float(c.ex[v]) for v in (lval, rval) if v >= 0]
    if not dips or min(dips) >= GLUED_DIP_DB:
        return False
    return c.f.speech_db - float(c.lv[u0:u1].max()) < GLUED_BELOW_SPEECH_DB


def _after_valley(c: _Ctx, v: int) -> int:
    """First frame after the previous neighbour has decayed into valley ``v``."""
    lo = max(0, v - 200)
    fall = np.flatnonzero(c.ex[lo: v + 1] >= c.ex[v] + SPLIT_RISE_DB)
    return lo + int(fall[-1]) + 1 if fall.size else v


def _before_rise(c: _Ctx, v: int, u1: int) -> int:
    """Frame where the next neighbour has risen out of valley ``v`` (exclusive end)."""
    hi = min(c.ex.size, v + 200)
    rise = np.flatnonzero(c.ex[v:hi] >= c.ex[v] + SPLIT_RISE_DB)
    return v + int(rise[0]) if rise.size else v


def _ramp(body: np.ndarray, from_left: bool) -> int:
    """Frames from the edge until the excess first reaches peak - 6 dB."""
    s = body if from_left else body[::-1]
    return int(np.argmax(s >= body.max() - 6.0))


def _judge(c: _Ctx, u0: int, u1: int, b0: int, b1: int, left: int, right: int,
           knee: bool = False) -> Breath | None:
    """Accept frames [u0, u1) as a breath spanning [b0, b1) (before the
    generous extension of free sides), or return None."""
    f, hop = c.f, c.f.hop_s
    if b1 - b0 < 2 or u1 - u0 < 2:
        return None
    body = c.ex[u0:u1]
    dur = (b1 - b0) * hop
    if not (BREATH_MIN_S <= dur <= BREATH_MAX_S):
        return None
    peak_ex = float(body.max())
    peak_lv = float(np.max(c.lv[u0:u1]))
    loud = body >= CAND_ON_DB
    if not loud.any():
        return None
    v_mean = float(np.mean(c.voi[u0:u1][loud]))
    core = body >= max(CAND_ON_DB, peak_ex - 10.0)
    sib = float(np.median(c.ratio[u0:u1][core]))
    near_peak = body >= peak_ex - 3.0
    flat = float(np.mean(near_peak))
    if v_mean > BREATH_MAX_VOICING or peak_ex < BREATH_ABOVE_FLOOR_DB:
        return None
    if peak_lv > f.speech_db - BREATH_BELOW_SPEECH_DB or sib >= SIBILANT_RATIO_DB:
        return None
    if flat > BREATH_MAX_FLAT and not knee:
        return None
    if knee and np.count_nonzero(near_peak) * hop < ATTACHED_PLATEAU_S:
        return None
    if (left == _FREE and _ramp(body, True) * hop < BREATH_MIN_RAMP_S) or (
            right == _FREE and _ramp(body, False) * hop < BREATH_MIN_RAMP_S):
        return None
    if left == _FREE:  # generous free sides: follow the excess down, then pad
        while b0 > 0 and c.ex[b0 - 1] >= EDGE_DB and not c.speech[b0 - 1]:
            b0 -= 1
    if right == _FREE:
        while b1 < f.n and c.ex[b1] >= EDGE_DB and not c.speech[b1]:
            b1 += 1
    start = max(0.0, f.edge(b0) - (EDGE_PAD_S if left == _FREE else 0.0))
    end = min(f.duration, f.edge(b1) + (EDGE_PAD_S if right == _FREE else 0.0))
    conf = min(
        _soft(BREATH_MAX_VOICING + 0.1 - v_mean, 0.0, 0.25),
        _soft(dur, BREATH_MIN_S - 0.02, BREATH_MIN_S + 0.08),
        _soft(f.speech_db - peak_lv, BREATH_BELOW_SPEECH_DB, BREATH_BELOW_SPEECH_DB + 6.0),
        _soft(peak_ex, BREATH_ABOVE_FLOOR_DB - 1.0, BREATH_ABOVE_FLOOR_DB + 6.0),
        _soft(SIBILANT_RATIO_DB - sib, 0.0, 2.0),
        1.0 if knee else _soft(BREATH_MAX_FLAT + 0.05 - flat, 0.0, 0.25),
    )
    return Breath(start, end, round(conf, 3), left == _SPEECH, right == _SPEECH)
