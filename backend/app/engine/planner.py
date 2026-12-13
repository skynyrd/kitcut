"""The cut planner: where every cut really lands, for the picture and for the sound.

kitcut decides *what* to remove (silences, removed words). The planner treats
the given times as hints, looks at the audio and returns an edit plan
(``plan.ClipPlan`` / ``plan.EditPlan``, see ``plan.py`` for the time model).

Per clip (``plan_clip``)
------------------------
1. Acoustic map (once per ``Features`` object, memoised): "speech proper" per
   active run (nuclei that are clearly above the floor and near the speech
   level, plus the unvoiced onsets and decaying tails hanging on them, plus
   final stop bursts after a short closure), breaths (``breaths.find_breaths``),
   transients (short non-speech sounds: clicks, smacks), the rest of the active
   frames (low-level noise), and a per-frame cost of cutting there.
2. Kept intervals (``cuts.project_kept``); kept pieces without speech that are
   shorter than ``merge_nonspeech_max_s`` next to a cut are dropped (between two
   cuts, and at the clip's start and end, where a silence cut leaves its padding).
3. For every boundary (the removed region ``(a, b)`` between two kept
   pieces): the left/right division between kept and removed speech (a gap
   between speech units near the hints, else the deepest level valley: a
   ``tight`` seam), the free zones ``ZA = [eA, rS]`` and ``ZB = [rE, sB]``,
   the target pause, the tail/lead taken from the zones (breaths and clicks are
   atomic obstacles), and for each side a preferred audio point with the range
   it may move in. Where the breaths are removed and the quiet left is too
   short for the target (``PlanParams.room_tone``), breaths and clicks next to
   the kept quiet may keep their time with their sound replaced by room tone
   from a quiet stretch nearby (``Seam.patches``, flag ``room_tone``; flag
   ``no_room_tone`` when there is no such stretch, the reason in the evidence).
   A seam's own breaths choice (``SeamAdjust.breaths``) changes what happens to
   its breaths, not the feel of its pause: told to keep them, it keeps at least
   the pause it has without the choice; told to remove a breath stuck to the
   speech, it keeps that breath's time with room tone in its place.
4. Frames: left to right, each seam picks the left piece's length ``n`` (timeline
   frames), the right piece's first frame ``v_in`` and the shared ``delta`` so
   that both audio points land where they cost least; then user adjustments: a
   pause asked for by hand is the pause the seam leaves, to the frame, moved
   from the seam as placed without it (flag ``pause_limited`` where the quiet
   does not allow it), and the frames asked for go on top.
5. Crossfade, pause, flags and score from what the seam now contains (flag
   ``level_jump``: the voice is clearly louder or softer after the cut than
   before it, each measured on the speech of the audio kept next to the cut,
   ``PlanParams.level_jump_db`` and the fields after it).

Times are seconds (source time of the clip) unless named ``*_frames``/``n``/
``v_in`` (frames) or ``*_db`` (dB). Frame ``i`` of the features covers
``[(i - 0.5) * hop, (i + 0.5) * hop)``.
"""
from __future__ import annotations

import itertools
import math
import weakref
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..cuts import project_kept
from ..models import CutKind, CutSource, Project
from . import plan as P
from .breaths import Breath, excess_db, find_breaths, loud_start, rise_foot, sound_edge
from .features import Features, mask_runs, quiet_point
from .plan import ClipPlan, EditPlan, Fd, Feel, PlanParams, Seam, SeamAdjust, Segment

_INF = 1e9
_BIG = 1e6
_SENT_END = ".?!…"
_CLAUSE_END = ",;:"
_TRAIL = "\"'”’»)]}"


# ---------------------------------------------------------------------------
# Acoustic map of one clip
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class _Map:
    f: Features
    hop: float
    n: int
    ex: np.ndarray       # dB above floor: louder of speech band / HF band, per frame
    exb: np.ndarray      # dB above floor, speech band
    exs: np.ndarray      # speech-band excess smoothed over 3 frames (valleys)
    lv: np.ndarray       # level_db (float64)
    speech: np.ndarray   # bool: speech proper
    hard: np.ndarray     # bool: speech, breath or transient (no cut point inside)
    cost: np.ndarray     # cut cost (dB-like) judged over ± cut_window_s; inf on hard frames
    soft: np.ndarray     # windowed excess above quiet_db (no inf): for edges that may sit anywhere
    us: np.ndarray       # speech units: start (s)
    ue: np.ndarray       # speech units: end (s)
    breaths: list[Breath]
    obs: list[tuple[float, float, str]]  # atomic non-speech sounds: (start, end, "breath" | "click")
    os_: np.ndarray      # their starts
    oe: np.ndarray       # their ends
    vp: np.ndarray       # running sums (length n + 1) of the power (level_db) of the speech frames ...
    vn: np.ndarray       # ... and of their count (_voice_level)

    def idx(self, t: float) -> int:
        return int(min(max(math.floor(t / self.hop + 0.5), 0), self.n - 1)) if self.n else 0

    def idxs(self, t: np.ndarray) -> np.ndarray:
        return np.clip(np.floor(np.asarray(t) / self.hop + 0.5).astype(np.int64), 0, max(self.n - 1, 0))

    def edge(self, i: int) -> float:
        return float(min(max((i - 0.5) * self.hop, 0.0), self.f.duration))


_MEMO: "weakref.WeakKeyDictionary[Features, dict]" = weakref.WeakKeyDictionary()

_MAP_FIELDS = ("core_above_floor_db", "core_voiced_above_floor_db", "core_voicing", "core_below_speech_db",
               "core_min_s", "unit_merge_s", "onset_above_floor_db", "onset_hf_above_floor_db", "onset_max_s",
               "tail_floor_db", "tail_max_s", "stop_gap_max_s", "burst_max_s", "burst_above_floor_db",
               "transient_max_s", "transient_above_floor_db", "quiet_db", "cut_window_s", "near_speech_cost_db",
               "obstacle_join_s", "quiet_slope", "quiet_slope_min_db", "breathlike_voiced_frac",
               "breathlike_below_speech_db", "breathlike_min_s", "breathlike_max_s", "ending_start_s",
               "ending_start_db", "ending_peak_db", "ending_rise_db", "ending_max_s", "vad_pad_s", "vad_inside_frac",
               "vad_touch_s", "vad_audible_db", "split_quiet_db", "split_rise_s")


def _acoustic(f: Features, prm: PlanParams, voice: list[tuple[float, float]] | tuple = ()) -> _Map:
    """The clip's acoustic map (memoised per ``Features``, parameters and
    voice-detector regions)."""
    voice = tuple((float(a), float(b)) for a, b in voice)
    key = tuple(getattr(prm, k) for k in _MAP_FIELDS) + (voice,)
    d = _MEMO.get(f)
    if d is None:
        d = {}
        _MEMO[f] = d
    m = d.get(key)
    if m is None:
        m = _build_map(f, prm, voice)
        d[key] = m
    return m


def _paint(n: int, s: np.ndarray, e: np.ndarray) -> np.ndarray:
    d = np.zeros(n + 1, dtype=np.int32)
    np.add.at(d, s, 1)
    np.add.at(d, e, -1)
    return np.cumsum(d)[:-1] > 0


def _wmax(v: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or v.size == 0:
        return v.copy()
    return sliding_window_view(np.pad(v, k, mode="edge"), 2 * k + 1).max(axis=1)


def _median5(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float64)
    if v.size < 5:
        return v
    return np.median(sliding_window_view(np.pad(v, 2, mode="edge"), 5), axis=1)


def _merge_overlaps(spans: list[list[int]]) -> list[list[int]]:
    """Sorted spans with overlapping ones joined (touching ones stay apart: a gap
    between two words stays a gap)."""
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s < out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _frames_of(f: Features, t0: float, t1: float) -> tuple[int, int]:
    """Frames whose centres lie in [t0, t1)."""
    a = int(math.ceil(t0 / f.hop_s - 1e-9))
    b = int(math.ceil(t1 / f.hop_s - 1e-9))
    return max(a, 0), min(max(b, 0), f.n)


def _own_sound(f: Features, ex: np.ndarray, b: Breath, prm: PlanParams) -> Breath:
    """The breath's own sound. The breath finder ends a breath that runs into a
    word where the word rises (starts one that follows a word, or another
    sound, where that has decayed) and pads its free sides: the dip between the
    breath and its neighbour, if any, is counted in. Where frames within
    ``split_quiet_db`` of the floor part the two (the neighbour's rise or decay
    may reach ``split_rise_s`` into the breath's edge), the breath ends (starts)
    at that dip instead, so a cut there removes the breath without touching
    the word. A breath that runs into the word without such a dip stays as
    found: the two cannot be parted. A side with nothing audible close beyond
    it (within obstacle_margin_s and the shortest tail / lead) is left as
    found: its faint padded edge is in no cut's way."""
    i0, i1 = _frames_of(f, b.start, b.end)
    if i1 - i0 < 3:
        return b
    q, reach = prm.split_quiet_db, max(1, int(round(prm.split_rise_s / f.hop_s)))
    near = int(round((prm.obstacle_margin_s + min(prm.tail_min_s, prm.lead_min_s)) / f.hop_s))
    edge = lambda i: float(min(max((i - 0.5) * f.hop_s, 0.0), f.duration))  # noqa: E731
    start, end = b.start, b.end
    before, after = b.touches_speech_before, b.touches_speech_after
    j = i1 - 1
    while j > i0 and ex[j] >= q and i1 - j <= reach:
        j -= 1
    if ex[j] < q and np.any(ex[i1:i1 + near] >= q):
        while j - 1 > i0 and ex[j - 1] < q:
            j -= 1
        if j - i0 >= 2:
            end, after, i1 = edge(j), False, j
    j = i0
    while j < i1 - 1 and ex[j] >= q and j - i0 < reach:
        j += 1
    if ex[j] < q and np.any(ex[max(0, i0 - near):i0] >= q):
        while j + 1 < i1 and ex[j + 1] < q:
            j += 1
        if i1 - (j + 1) >= 2:
            start, before = edge(j + 1), False
    if (start, end) == (b.start, b.end):
        return b
    return replace(b, start=start, end=end, touches_speech_before=before, touches_speech_after=after)


def _build_map(f: Features, prm: PlanParams, voice: tuple = ()) -> _Map:
    n, hop = f.n, f.hop_s
    lv = f.level_db.astype(np.float64)
    exb = lv - f.floor_db.astype(np.float64)
    exh = f.hf_db.astype(np.float64) - f.hf_floor_db.astype(np.float64)
    ex = np.maximum(exb, exh)
    act = f.active.astype(bool)
    vs = _median5(f.voicing)
    brs = [_own_sound(f, ex, b, prm) for b in find_breaths(f)] if n else []
    in_br = np.zeros(n, dtype=bool)
    for b in brs:
        i0, i1 = _frames_of(f, b.start, b.end)
        in_br[i0:i1] = True

    fr = lambda s: max(1, int(round(s / hop)))  # noqa: E731  seconds -> frames
    core = act & ~in_br & (lv >= f.speech_db - prm.core_below_speech_db) & (
        (exb >= prm.core_above_floor_db) | ((vs >= prm.core_voicing) & (exb >= prm.core_voiced_above_floor_db)))
    # close 1-2 frame holes inside nuclei (noise in the measurements)
    hs, he = mask_runs(~core)
    small = (hs > 0) & (he < n) & (he - hs <= 2)
    if small.any():
        core = core | _paint(n, hs[small], he[small])
    core &= act & ~in_br
    cs, ce = mask_runs(core)
    keep = (ce - cs) >= fr(prm.core_min_s)
    cs, ce = cs[keep], ce[keep]
    as_, ae = mask_runs(act)

    # group nuclei per active run
    units: list[list[int]] = []  # [run, c0, c1]
    if cs.size:
        run_of = np.searchsorted(as_, cs, side="right") - 1
        merge = fr(prm.unit_merge_s)
        i = 0
        while i < cs.size:
            r, c0, c1 = int(run_of[i]), int(cs[i]), int(ce[i])
            j = i + 1
            while j < cs.size and run_of[j] == r and cs[j] - c1 <= merge and not in_br[c1:cs[j]].any():
                c1 = int(ce[j])
                j += 1
            units.append([r, c0, c1])
            i = j

    on_max, tail_max = fr(prm.onset_max_s), fr(prm.tail_max_s)
    spans: list[list[int]] = []
    for k, (r, c0, c1) in enumerate(units):
        lo_b = int(as_[r])
        if k and units[k - 1][0] == r:
            lo_b = max(lo_b, spans[k - 1][1])
        st = c0
        while (st - 1 >= lo_b and not in_br[st - 1] and c0 - st + 1 <= on_max
               and (exb[st - 1] >= prm.onset_above_floor_db or exh[st - 1] >= prm.onset_hf_above_floor_db)):
            st -= 1
        hi_b = int(ae[r])
        if k + 1 < len(units) and units[k + 1][0] == r:
            hi_b = min(hi_b, units[k + 1][1])
        en = c1
        while (en < hi_b and not in_br[en] and en - c1 < tail_max
               and (exb[en] > prm.tail_floor_db or exh[en] > prm.tail_floor_db)):
            en += 1
        spans.append([st, en])

    # What follows a word within a stop closure belongs to it: a short strong
    # run (a final stop's burst), or a sound that starts loud (an ending: the
    # aspiration after the burst, a devoiced or whispered final sound, a vowel
    # decaying through breathy voice; a breath rises out of the floor instead).
    # Endings chain (burst, then aspiration); a breath ends the chain.
    ex_s = excess_db(f)
    gap_max = fr(prm.stop_gap_max_s)

    def loud(lo: int, a: int, b: int) -> bool:
        """Does the sound in frames [a, b) start loud, measured at its edge or,
        when it touches the word (a == lo, the end of the word), at the foot
        of its first rise (as the breath finder measures endings)?"""
        kw = dict(start_s=prm.ending_start_s, start_db=prm.ending_start_db)
        if loud_start(ex, sound_edge(ex_s, a, lo, hop), b, hop, peak_db=prm.ending_peak_db, **kw):
            return True
        if a > lo:
            return False
        j = rise_foot(ex, lo, a, b, hop)
        return j - lo <= gap_max and loud_start(ex, j, b, hop, peak_db=prm.ending_rise_db, **kw)

    if spans:
        sp = _paint(n, np.array([s for s, _ in spans]), np.array([e for _, e in spans]))
        ns, ne = mask_runs(act & ~sp & ~in_br)
        b_max, end_max = fr(prm.burst_max_s), fr(prm.ending_max_s)
        starts = np.array([s for s, _ in spans])
        for k in range(len(spans)):
            e = spans[k][1]
            nxt = int(starts[k + 1]) if k + 1 < len(spans) else n
            j = int(np.searchsorted(ns, e))
            while j < ns.size and ns[j] - e <= gap_max and ne[j] <= nxt:
                r0, r1 = int(ns[j]), int(ne[j])
                if in_br[e:r0].any() or (r1 < n and in_br[r1] and r1 - r0 <= b_max):
                    break  # a breath comes first, or the run is the start of one
                if r1 - r0 <= b_max:
                    if float(ex[r0:r1].max()) >= prm.burst_above_floor_db:
                        spans[k][1] = e = r1
                    j += 1  # weak remnants of the decay are skipped
                    continue
                if not loud(e, r0, r1):
                    break  # a longer sound rising out of the floor: not the word's
                if r1 - r0 > end_max:  # only the stretch still clearly above the floor
                    r1 = r0 + 1
                    while r1 < r0 + end_max and ex[r1] > prm.tail_floor_db:
                        r1 += 1
                spans[k][1] = e = r1
                j += 1
    # An unvoiced stretch right after a word (within a stop closure, nearer to
    # it than to the next word) that starts loud is the word's ending, however
    # loud (a final stop's aspiration can be nearly as loud as the vowel): one
    # unit with the word, so no division falls in the closure before it.
    # Otherwise an unvoiced stretch well below the speech level, standing on
    # its own, is a breath the breath finder missed (inhales in loud rooms).
    brs = list(brs)
    keep_sp = []
    for k, ((r, c0, c1), (st, en)) in enumerate(zip(units, spans)):
        vf = float(np.mean(vs[c0:c1] >= prm.core_voicing)) if c1 > c0 else 0.0
        if vf < prm.breathlike_voiced_frac and keep_sp:
            pe = keep_sp[-1][1]
            a0 = max(int(as_[r]), pe)  # where the sound starts
            nxt = spans[k + 1][0] if k + 1 < len(spans) else n
            if (a0 - pe <= gap_max and nxt - en > a0 - pe and not in_br[pe:st].any()
                    and loud(pe, a0, en)):
                keep_sp[-1][1] = max(pe, en)
                continue
        if vf < prm.breathlike_voiced_frac and float(lv[st:en].max()) < f.speech_db - prm.breathlike_below_speech_db:
            in_br[st:en] = True
            brs.append(Breath(start=float(min(max((st - 0.5) * hop, 0.0), f.duration)),
                              end=float(min(max((en - 0.5) * hop, 0.0), f.duration)), confidence=0.5))
        else:
            keep_sp.append([st, en])
    spans = keep_sp
    brs.sort(key=lambda b: b.start)
    u0 = np.array([s for s, _ in spans], dtype=np.int64)
    u1 = np.array([e for _, e in spans], dtype=np.int64)
    speech = _paint(n, u0, u1) if u0.size else np.zeros(n, dtype=bool)

    # non-speech sounds: breaths (atomic), transients (atomic), the rest is noise.
    # A transient stands on its own: short, clearly above the floor (it
    # triggered activity by itself) and not touching speech or a breath (what
    # touches them is the end of a decay or the start of an onset).
    ns, ne = mask_runs(act & ~speech & ~in_br)
    if ns.size:
        ln = ne - ns
        pk = np.array([float(ex[a:b].max()) for a, b in zip(ns, ne)])
        vfr = np.array([float(np.mean(vs[a:b] >= prm.core_voicing)) for a, b in zip(ns, ne)])
        bl = ((ln >= fr(prm.breathlike_min_s)) & (ln <= fr(prm.breathlike_max_s))
              & (pk >= prm.transient_above_floor_db) & (vfr < prm.breathlike_voiced_frac))
        for a, b in zip(ns[bl], ne[bl]):
            in_br[a:b] = True
            brs.append(Breath(start=float(min(max((a - 0.5) * hop, 0.0), f.duration)),
                              end=float(min(max((b - 0.5) * hop, 0.0), f.duration)), confidence=0.3))
        if bl.any():
            brs.sort(key=lambda x: x.start)
            ns, ne = mask_runs(act & ~speech & ~in_br)
    # The voice detector's regions (when the clip has them): a "breath" lying
    # mostly inside its speech is part of the word it touches (within a stop
    # closure; else a word of its own), so the pause is counted from its end.
    # Its speech also reaches further than a word's level alone shows (a faint
    # decay, a weak onset): inside it, a word's end and start move out to the
    # last / first frame still vad_audible_db above the floor.
    if voice:
        vr = [(a + prm.vad_pad_s, b - prm.vad_pad_s) for a, b in voice if b - a > 2 * prm.vad_pad_s]
        ends = np.array([(e - 0.5) * hop for e in u1]) if u1.size else np.zeros(0)
        keep_b, heard = [], []
        for b in brs:
            d = b.end - b.start
            inside = sum(max(0.0, min(b.end, y) - max(b.start, x)) for x, y in vr)
            i0, i1 = _frames_of(f, b.start, b.end)
            # (one that starts within a closure of a word and that it still hears
            # the word in for vad_touch_s carries the word on: its ending)
            j = int(np.searchsorted(ends, b.start + 1e-9)) - 1
            after_word = j >= 0 and b.start - ends[j] <= prm.stop_gap_max_s
            carried = max([min(b.end, y) - b.start for x, y in vr if x <= b.start + 1e-9 < y], default=0.0)
            if d > 0 and i1 > i0 and (inside >= prm.vad_inside_frac * d or (after_word and carried >= prm.vad_touch_s)):
                heard.append((i0, i1))
            else:
                keep_b.append(b)
        spans = [list(s) for s in zip(u0.tolist(), u1.tolist())]
        if heard:
            brs = keep_b
            in_br = np.zeros(n, dtype=bool)
            for b in brs:
                i0, i1 = _frames_of(f, b.start, b.end)
                in_br[i0:i1] = True
            for i0, i1 in sorted(heard):
                k = int(np.searchsorted(np.array([s for s, _ in spans], dtype=np.int64), i0, side="right"))
                if k and i0 - spans[k - 1][1] <= gap_max and not in_br[spans[k - 1][1]:i0].any():
                    spans[k - 1][1] = max(spans[k - 1][1], i1)
                elif k < len(spans) and spans[k][0] - i1 <= gap_max and not in_br[i1:spans[k][0]].any():
                    spans[k][0] = min(spans[k][0], i0)
                else:
                    spans.insert(k, [i0, i1])
            spans = _merge_overlaps(spans)
        for x, y in vr:
            ra, rb = _frames_of(f, x, y)
            inside = [k for k, (s, e) in enumerate(spans) if s < rb and e > ra]
            if not inside:
                continue
            k = inside[-1]
            lim = min(rb, spans[k + 1][0] if k + 1 < len(spans) else n)
            # (never across a breath, nor into the dip that parts it from the word)
            br_after = np.flatnonzero(in_br[spans[k][1]:lim])
            if br_after.size:
                lim = spans[k][1] + int(br_after[0])
                while lim > spans[k][1] and ex[lim - 1] < prm.split_quiet_db:
                    lim -= 1
            aud = np.flatnonzero(ex[spans[k][1]:lim] >= prm.vad_audible_db)
            if aud.size:
                spans[k][1] += int(aud[-1]) + 1
            k = inside[0]
            lim = max(ra, spans[k - 1][1] if k else 0)
            br_before = np.flatnonzero(in_br[lim:spans[k][0]])
            if br_before.size:
                lim += int(br_before[-1]) + 1
                while lim < spans[k][0] and ex[lim] < prm.split_quiet_db:
                    lim += 1
            aud = np.flatnonzero(ex[lim:spans[k][0]] >= prm.vad_audible_db)
            if aud.size:
                spans[k][0] = lim + int(aud[0])
        spans = _merge_overlaps(spans)
        u0 = np.array([s for s, _ in spans], dtype=np.int64)
        u1 = np.array([e for _, e in spans], dtype=np.int64)
        speech = _paint(n, u0, u1) if u0.size else np.zeros(n, dtype=bool)
        ns, ne = mask_runs(act & ~speech & ~in_br)
    near = speech | in_br
    touch = np.array([bool(near[max(0, a - 1):min(n, b + 1)].any()) for a, b in zip(ns, ne)], dtype=bool)
    peak = np.array([float(ex[a:b].max()) for a, b in zip(ns, ne)]) if ns.size else np.zeros(0)
    tr = ((ne - ns) <= fr(prm.transient_max_s)) & ~touch & (peak >= prm.transient_above_floor_db)
    in_tr = _paint(n, ns[tr], ne[tr]) if tr.any() else np.zeros(n, dtype=bool)
    edge = lambda i: float(min(max((i - 0.5) * hop, 0.0), f.duration))  # noqa: E731
    raw = [(b.start, b.end, "breath") for b in brs]
    raw += [(edge(int(a)), edge(int(b)), "click") for a, b in zip(ns[tr], ne[tr])]
    raw.sort()
    # overlapping or nearly touching obstacles are one (no cut fits between them)
    obs: list[tuple[float, float, str]] = []
    for o in raw:
        if obs and o[0] - obs[-1][1] < prm.obstacle_join_s:
            p0, p1, pk = obs[-1]
            obs[-1] = (p0, max(p1, o[1]), "breath" if "breath" in (pk, o[2]) else pk)
        else:
            obs.append(o)
    hard = speech | in_br | in_tr
    base = np.clip(ex - prm.quiet_db, 0.0, None)
    k = int(round(prm.cut_window_s / hop))
    cost = _wmax(np.where(hard, prm.near_speech_cost_db + base, base), k)
    # inside speech / a breath / a click: expensive but finite. The allowed
    # ranges already keep cut points out of them; only a transition point
    # (an inhale running into the word) touches them.
    cost[hard] = 2.0 * prm.near_speech_cost_db + base[hard]
    # within floor-level material the quieter moment still wins (noise is not
    # stationary; the edges should sit in its dips)
    slope = prm.quiet_slope * (_wmax(np.clip(ex, prm.quiet_slope_min_db, prm.quiet_db), k) - prm.quiet_slope_min_db)
    cost += slope
    soft = _wmax(base, k) + slope
    p = np.power(10.0, exb / 10.0)
    exs = 10.0 * np.log10(np.maximum(np.convolve(np.pad(p, 1, mode="edge"), np.ones(3) / 3, mode="valid"), 1e-12)) \
        if n >= 3 else exb.copy()
    vp = np.concatenate(([0.0], np.cumsum(np.where(speech, np.power(10.0, lv / 10.0), 0.0))))
    vn = np.concatenate(([0], np.cumsum(speech, dtype=np.int64)))
    return _Map(f=f, hop=hop, n=n, ex=ex, exb=exb, exs=exs, lv=lv, speech=speech, hard=hard, cost=cost, soft=soft,
                us=np.array([edge(int(i)) for i in u0]), ue=np.array([edge(int(i)) for i in u1]),
                breaths=brs, obs=obs, os_=np.array([o[0] for o in obs]), oe=np.array([o[1] for o in obs]),
                vp=vp, vn=vn)


# ---------------------------------------------------------------------------
# Words, pieces, context
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _W:
    start: float
    end: float
    text: str

    @property
    def mid(self) -> float:
        return 0.5 * (self.start + self.end)


def _klass(text: str) -> str:
    t = text.strip().rstrip(_TRAIL)
    if t and t[-1] in _SENT_END:
        return "sentence"
    if t.endswith("...") or (t and t[-1] in _CLAUSE_END):
        return "clause" if not t.endswith("...") else "sentence"
    return "phrase"


@dataclass
class _Side:
    """Where one side of a seam wants its audio point."""

    pref: float           # s: ideal point
    lo: float             # s: allowed range
    hi: float
    mode: str             # pause | tight | pin | free | fixed
    arr: np.ndarray       # per-frame cost used to judge candidate points
    guard: str = ""       # "lo" / "hi": kept speech lies beyond that end of the range (leaving the
    #                       range that way, forced by the frame grid, costs more than the other way)
    slack: float | None = None  # on the guarded end: how far past it (s) the point may still go, clear of
    #                             the speech, when the frame grid leaves no point inside the range: a
    #                             shorter tail or lead is better than a cut into a breath or removed speech
    room: tuple[float, float] | None = None  # pause sides: where the point may go for a pause asked for by
    #                                          hand, from the decay / pre-roll kept next to the words (or a
    #                                          breath kept with them) to what ends the quiet on the far side
    why: tuple[str, str] = ("", "")  # what stops it at each end of that room (the codes of _hand_why)


@dataclass
class _Bd:
    """One boundary: a removed region and how its two sides are placed."""

    kind: str                     # seam | head | tail
    a: float                      # removed region as given (source s)
    b: float
    lp: int | None                # left piece index
    rp: int | None                # right piece index
    key: str = ""
    R: list = field(default_factory=list)
    wA: _W | None = None
    wB: _W | None = None
    eA: float | None = None       # true end of the kept speech before the cut
    sB: float | None = None       # true start of the kept speech after it
    rS: float | None = None       # removed speech start / end (None: no removed speech heard)
    rE: float | None = None
    tightL: bool = False
    tightR: bool = False
    depth: float = _INF           # shallowest valley depth used (dB), tight seams
    cls: str = "phrase"
    target: float = 0.0
    breaths: str = "remove"
    L: _Side | None = None
    R_: _Side | None = None
    flags: set = field(default_factory=set)
    ev: dict = field(default_factory=dict)
    adj: SeamAdjust | None = None
    patch: list = field(default_factory=list)  # room tone: P.Patch, in order (copied into the seam)
    auto: "_Bd | None" = None     # a pause asked for by hand: the same boundary placed as without it
    hand: dict | None = None      # ... and what became of that pause (see _hand_pause)
    stuck: list = field(default_factory=list)  # (left, obstacle): breaths touching the speech that this seam
    #                               is told to remove, still kept in time by the placement (room tone is to
    #                               take their place: _room_tone; see _told_stuck)
    cut_stuck: bool = False       # ... none could: they are cut off at the transition instead
    stuck_why: str | None = None  # ... and why no room tone took their place
    floor: float | None = None    # a seam told to keep its breaths in a reel that removes them: the pause
    twin: "_Bd | None" = None     # (before frames) of the same boundary without that choice, and that
    #                               boundary (_room_tone)


class _Ctx:
    def __init__(self, project: Project, feats: Features, prm: PlanParams, fd: Fd, seq_fd: Fd,
                 n_frames: int | None, audio: np.ndarray | None, explain: bool = False):
        if project.duration is None:
            project = project.model_copy(update={"duration": feats.duration})
        self.project = project
        self.clip_id = project.id
        self.f = feats
        self.prm = prm
        self.fd = (int(fd[0]), int(fd[1]))
        self.seq_fd = (int(seq_fd[0]), int(seq_fd[1]))
        self.fdF = Fraction(*self.fd)
        self.sqF = Fraction(*self.seq_fd)
        self.fd_s = float(self.fdF)
        self.sq_s = float(self.sqF)
        self.D = prm.max_delta_frames * self.sq_s if prm.subframe_audio else 0.0
        self.audio = None
        if audio is not None:
            a = np.asarray(audio)
            self.audio = a.mean(axis=1) if a.ndim == 2 else a
        self.sr = feats.sr
        self.explain = explain
        self.m = _acoustic(feats, prm, project.speech_regions)
        self.level = np.clip(self.m.ex, 0.0, None)  # dB above the floor, ≥ 0: the cost of a point in a dip
        self.lo, self.hi = project.window()
        dur = float(project.duration or feats.duration)
        if n_frames is None:
            n_frames = int(math.floor(dur / self.fd_s + 1e-9))
        self.n_frames = int(n_frames)
        self.media_end = float(self.n_frames * self.fdF)
        self.hi = min(self.hi, self.media_end)
        ws = []
        for seg in project.segments:
            for w in seg.words:
                s, e = float(w.start), float(w.end)
                if e < s:
                    s, e = e, s
                ws.append((_W(s, e, w.text), bool(w.removed)))
        ws.sort(key=lambda x: (x[0].start, x[0].end))
        self.all_words = [w for w, _ in ws]
        self.word_removed = [r for _, r in ws]
        self.has_words = bool(self.all_words)
        self.mids = [w.mid for w in self.all_words]
        self.starts = [w.start for w in self.all_words]
        self.ends_max = list(np.maximum.accumulate([w.end for w in self.all_words])) if self.all_words else []
        man, brl = [], []
        self.manual_spans = []
        for c in project.cuts:
            if c.source == CutSource.manual:
                man += [float(c.start), float(c.end)]
                self.manual_spans.append((float(c.start), float(c.end)))
            if c.kind == CutKind.nonspeech:
                brl += [float(c.start), float(c.end)]
        self.manual = sorted(man)
        self.broll = sorted(brl)
        self.feel = {Feel.tight: prm.feel_tight, Feel.natural: prm.feel_natural}.get(prm.feel, 1.0)

    @staticmethod
    def _near(lst: list[float], t: float, tol: float) -> bool:
        i = bisect_left(lst, t - tol)
        return i < len(lst) and lst[i] <= t + tol

    def pinned(self, t: float) -> bool:
        return self._near(self.manual, t, self.prm.manual_tol_s)

    def broll_edge(self, t: float) -> bool:
        return self._near(self.broll, t, self.prm.manual_tol_s)

    def words_in(self, s: float, e: float) -> list[int]:
        return list(range(bisect_left(self.mids, s), bisect_right(self.mids, e)))

    def removed_in(self, s: float, e: float) -> list[int]:
        """Words the edit removes inside (s, e): marked removed, or under a hand-made
        cut. A word an automatic silence cut covers is a timing error of the
        recogniser (the detector found no speech there), not speech to remove."""
        return [i for i in self.words_in(s, e) if self.word_removed[i]
                or any(a <= self.mids[i] <= b for a, b in self.manual_spans)]

    def units_in(self, s: float, e: float) -> list[int]:
        m = self.m
        out = []
        for k in range(bisect_right(m.ue.tolist(), s) if False else int(np.searchsorted(m.ue, s, side="right")),
                       int(np.searchsorted(m.us, e, side="left"))):
            a, b = m.us[k], m.ue[k]
            ov = min(b, e) - max(a, s)
            if ov > 0 and (ov >= 0.5 * (b - a) or ov >= 0.1):
                out.append(k)
        return out

    def piece_has_speech(self, s: float, e: float) -> bool:
        """Is there speech to keep in the piece (s, e)? A kept word centred in it
        settles that. Word times are hints, though (a recogniser can put a word
        some 100 ms off, more around a pause), so where no word is centred in
        the piece, speech that can be heard in it counts when a kept word
        reaches into the piece. Sound no word reaches is not speech (music, a
        noise), and sound only removed words reach is what is left of those."""
        units = bool(self.units_in(s, e))
        if not self.has_words:
            return units
        if any(not self.word_removed[i] for i in self.words_in(s, e)):
            return True
        if not units:
            return False
        reach = [i for i in range(bisect_right(self.ends_max, s), bisect_left(self.starts, e))
                 if self.all_words[i].end > s]
        gone = set(self.removed_in(min([s] + [self.mids[i] for i in reach]),
                                   max([e] + [self.mids[i] for i in reach])))
        return any(i not in gone for i in reach)


# ---------------------------------------------------------------------------
# Pause targets from the speaker's rhythm
# ---------------------------------------------------------------------------
def _targets(ctx: _Ctx) -> tuple[dict, dict]:
    prm, m = ctx.prm, ctx.m
    gaps: dict[str, list[float]] = {"sentence": [], "clause": [], "phrase": []}
    ws, rem = ctx.all_words, ctx.word_removed
    for i in range(len(ws) - 1):
        if rem[i] or rem[i + 1]:
            continue
        w1, w2 = ws[i], ws[i + 1]
        if w1.end < ctx.lo or w2.start > ctx.hi:
            continue
        h = 0.5 * (w1.end + w2.start)
        g = _find_gap(m, prm, h, prm.gap_search_s)
        L = 0.0 if g is None else _gap_bounds(m, g)[1] - _gap_bounds(m, g)[0]
        if L > prm.rhythm_max_gap_s:
            continue
        gaps[_klass(w1.text)].append(L)
    out, info = {}, {}
    for cls, default, rng in (("sentence", prm.pause_sentence_s, prm.pause_sentence_range),
                              ("clause", prm.pause_clause_s, prm.pause_clause_range),
                              ("phrase", prm.pause_phrase_s, prm.pause_phrase_range)):
        v = [x for x in gaps[cls] if cls != "phrase" or x >= prm.rhythm_pause_min_s]
        if len(v) >= prm.rhythm_min_gaps:
            t = float(np.clip(np.percentile(v, prm.rhythm_pct), rng[0], rng[1]))
            src = "measured"
        else:
            t = default
            src = "default"
        out[cls] = t * ctx.feel
        info[cls] = {"target_s": round(t * ctx.feel, 4), "source": src, "n_gaps": len(v)}
    # keep the order sentence ≥ clause ≥ phrase (a default may disagree with a measurement)
    if out["sentence"] < out["clause"]:
        out["sentence"] = out["clause"]
        info["sentence"].update(target_s=round(out["sentence"], 4), source=info["sentence"]["source"] + "+order")
    if out["phrase"] > out["clause"]:
        out["phrase"] = out["clause"]
        info["phrase"].update(target_s=round(out["phrase"], 4), source=info["phrase"]["source"] + "+order")
    return out, info


# ---------------------------------------------------------------------------
# Gaps and valleys
# ---------------------------------------------------------------------------
def _gap_bounds(m: _Map, g: int) -> tuple[float, float]:
    """Gap g lies between speech unit g-1 and unit g."""
    g0 = float(m.ue[g - 1]) if g > 0 else 0.0
    g1 = float(m.us[g]) if g < m.us.size else float(m.f.duration)
    return g0, g1


def _find_gap(m: _Map, prm: PlanParams, h: float, radius: float, lo: float = -_INF,
              hi: float = _INF) -> int | None:
    """Index of the gap between speech units nearest to h (within radius),
    preferring longer gaps a little; None inside continuous speech."""
    nU = m.us.size
    k = int(np.searchsorted(m.us, h, side="right"))
    best, best_sc = None, _INF
    for g in range(max(0, k - 3), min(nU, k + 3) + 1):
        g0, g1 = _gap_bounds(m, g)
        g0, g1 = max(g0, lo), min(g1, hi)
        if g1 - g0 < prm.gap_min_s:
            continue
        d = 0.0 if g0 <= h <= g1 else min(abs(h - g0), abs(h - g1))
        if d > radius:
            continue
        sc = d - prm.gap_len_bonus * min(g1 - g0, 0.3)
        if sc < best_sc:
            best, best_sc = g, sc
    return best


def _unit_at(m: _Map, t: float) -> int | None:
    """Index of the speech unit with t strictly inside, or None."""
    k = int(np.searchsorted(m.us, t, side="right")) - 1
    return k if k >= 0 and m.us[k] < t < m.ue[k] else None


def _valley(m: _Map, lo: float, hi: float) -> tuple[float, float]:
    """Deepest point of the 3-frame smoothed speech-band level in [lo, hi]:
    (time, depth below the lower of the highest points on either side, dB)."""
    a, b = m.idx(lo), m.idx(hi) + 1
    if b - a < 1:
        return min(max(lo, 0.0), m.f.duration), 0.0
    seg = m.exs[a:b]
    k = int(np.argmin(seg))
    low = seg[k]
    flat = seg <= low + 0.5
    s, e = mask_runs(flat)
    j = int(np.searchsorted(e, k, side="right"))
    km = (int(s[j]) + int(e[j]) - 1) // 2
    depth = max(0.0, min(float(seg[: k + 1].max()), float(seg[k:].max())) - float(low))
    return (a + km) * m.hop, depth


def _valley_range(m: _Map, t: float, db: float, half: float) -> tuple[float, float]:
    """Stretch around t where the smoothed level stays within db of its value at t (≤ ± half)."""
    i = m.idx(t)
    ref = m.exs[i] + db
    lim = max(1, int(round(half / m.hop)))
    a = i
    while a - 1 >= max(0, i - lim) and m.exs[a - 1] <= ref:
        a -= 1
    b = i
    while b + 1 <= min(m.n - 1, i + lim) and m.exs[b + 1] <= ref:
        b += 1
    return (a - 0.5) * m.hop, (b + 0.5) * m.hop


def _obstacles(m: _Map, t0: float, t1: float) -> list[tuple[float, float, str]]:
    if t1 <= t0 or not m.obs:
        return []
    i = int(np.searchsorted(m.oe, t0, side="right"))
    out = []
    while i < len(m.obs) and m.obs[i][0] < t1:
        if m.obs[i][1] > t0:
            out.append(m.obs[i])
        i += 1
    return out


# ---------------------------------------------------------------------------
# Boundary analysis: divisions, zones, pause, side preferences
# ---------------------------------------------------------------------------
def _analyse(ctx: _Ctx, bd: _Bd, pieces: list[tuple[float, float]], targets: dict,
             speech_pieces: list[bool]) -> None:
    prm, m = ctx.prm, ctx.m
    a, b = bd.a, bd.b
    adj = bd.adj or SeamAdjust()
    bd.breaths = adj.breaths or prm.breaths
    if bd.kind == "seam" and adj.breaths == "keep" and adj.pause is None and prm.breaths == "remove" \
            and prm.room_tone:
        # keeping the breaths is not to shorten the pause the seam has without that choice
        # (room tone keeps the time of what else it replaced there: _room_tone)
        twin = _Bd(bd.kind, a, b, bd.lp, bd.rp, key=bd.key, adj=replace(adj, breaths=None, pause=None))
        _analyse(ctx, twin, pieces, targets, speech_pieces)
        if twin.L is not None and twin.R_ is not None and twin.eA is not None and twin.sB is not None:
            bd.floor = max(0.0, twin.L.pref - twin.eA) + max(0.0, twin.sB - twin.R_.pref)
            bd.twin = twin
    hasL, hasR = bd.lp is not None, bd.rp is not None
    # words: removed ones inside (a, b); the kept neighbours inside the pieces
    idx = ctx.removed_in(a, b)
    bd.R = [ctx.all_words[i] for i in idx]
    if hasL:
        ls, le = pieces[bd.lp]
        kept = [i for i in ctx.words_in(ls, le) if not ctx.word_removed[i]]
        bd.wA = ctx.all_words[kept[-1]] if kept else None
    if hasR:
        rs, re_ = pieces[bd.rp]
        kept = [i for i in ctx.words_in(rs, re_) if not ctx.word_removed[i]]
        bd.wB = ctx.all_words[kept[0]] if kept else None
    pinL = hasL and ctx.pinned(a)
    pinR = hasR and ctx.pinned(b)
    freeL = hasL and (not speech_pieces[bd.lp] or ctx.broll_edge(a))
    freeR = hasR and (not speech_pieces[bd.rp] or ctx.broll_edge(b))
    words = bool(bd.R)
    hL = 0.5 * (bd.wA.end + bd.R[0].start) if (bd.wA and bd.R) else a
    hR = 0.5 * (bd.R[-1].end + bd.wB.start) if (bd.wB and bd.R) else b
    if hasL and hasR and hL > hR:
        hL = hR = 0.5 * (hL + hR)
    rad = prm.gap_search_s if words else prm.silence_search_s
    lo_lim = ctx.lo if not hasL else -_INF
    hi_lim = ctx.hi if not hasR else _INF
    gL = _find_gap(m, prm, hL, rad) if hasL else None
    gR = _find_gap(m, prm, hR, rad) if hasR else None
    if not words:
        # a silence cut that starts (ends) inside a speech unit: the voice
        # detector heard speech up to there, so the unit is kept whole (a word
        # ending it missed); its division is the gap after (before) the unit
        if hasL and (k := _unit_at(m, hL)) is not None:
            g = _find_gap(m, prm, hL, rad, lo=float(m.ue[k]))
            gL = gL if g is None else g
        if hasR and (k := _unit_at(m, hR)) is not None:
            g = _find_gap(m, prm, hR, rad, hi=float(m.us[k]))
            gR = gR if g is None else g
    # the two divisions may not cross: a gap found for one side that lies on
    # the far side of the other hint serves both
    if hasL and hasR:
        if gR is not None and _gap_bounds(m, gR)[0] <= hL and (gL is None or gL > gR):
            gL = gR
        if gL is not None and _gap_bounds(m, gL)[1] >= hR and (gR is None or gR < gL):
            gR = gL
        if gL is not None and gR is not None and gL > gR:
            mid = 0.5 * (hL + hR)
            gL = gR = min((gL, gR), key=lambda g: _dist(_gap_bounds(m, g), mid))
            bd.flags.add("ambiguous")
    ev = bd.ev
    ev.update(hints={"a": a, "b": b, "hL": hL, "hR": hR,
                     "wA": _wd(bd.wA), "wB": _wd(bd.wB), "removed": [_wd(w) for w in bd.R]})
    vL = vR = None
    if hasL and gL is None and not pinL and not freeL:
        hi_v = hL + prm.valley_search_s
        if gR is not None:
            hi_v = min(hi_v, _gap_bounds(m, gR)[0])
        if hasR and gR is None:
            hi_v = min(hi_v, 0.5 * (hL + hR) if hR > hL else hL + prm.valley_search_s)
        vL = _valley(m, hL - prm.valley_search_s, max(hi_v, hL - prm.valley_search_s + m.hop))
    if hasR and gR is None and not pinR and not freeR:
        lo_v = hR - prm.valley_search_s
        if gL is not None:
            lo_v = max(lo_v, _gap_bounds(m, gL)[1])
        if hasL and gL is None:
            lo_v = max(lo_v, 0.5 * (hL + hR) if hR > hL else hR - prm.valley_search_s)
        vR = _valley(m, min(lo_v, hR + prm.valley_search_s - m.hop), hR + prm.valley_search_s)
    nU = m.us.size
    # left division
    if hasL:
        if gL is not None:
            g0, g1 = _gap_bounds(m, gL)
            bd.eA = g0 if gL > 0 else None
            if gR is not None and gR > gL:
                bd.rS = g1
            elif vR is not None:
                bd.rS = g1 if g1 < vR[0] else None
        elif vL is not None:
            bd.tightL = True
            bd.eA = bd.rS = vL[0]
            bd.depth = min(bd.depth, vL[1])
        else:  # pinned / free side inside continuous speech
            bd.eA = _last_speech_end(m, a)
    if hasR:
        if gR is not None:
            g0, g1 = _gap_bounds(m, gR)
            bd.sB = g1 if gR < nU else None
            if gL is not None and gR > gL:
                bd.rE = g0
            elif vL is not None:
                bd.rE = g0 if g0 > vL[0] else None
        elif vR is not None:
            bd.tightR = True
            bd.sB = bd.rE = vR[0]
            bd.depth = min(bd.depth, vR[1])
        else:
            bd.sB = _first_speech_start(m, b)
    # kept and removed speech only a hair apart: that side is a cut inside continuous speech
    if hasL and not bd.tightL and not pinL and not freeL and bd.eA is not None and bd.rS is not None \
            and bd.rS - bd.eA < prm.tight_gap_s:
        bd.tightL = True
        bd.eA = bd.rS = 0.5 * (bd.eA + bd.rS)
    if hasR and not bd.tightR and not pinR and not freeR and bd.sB is not None and bd.rE is not None \
            and bd.sB - bd.rE < prm.tight_gap_s:
        bd.tightR = True
        bd.sB = bd.rE = 0.5 * (bd.sB + bd.rE)
    if bd.tightL and bd.tightR and bd.rS is not None and bd.rE is not None and bd.rE < bd.rS:
        bd.rE = bd.rS
    if bd.tightL and gR is not None and bd.rE is None and hasR:
        # the removed speech runs from the valley up to the right gap
        bd.rE = _gap_bounds(m, gR)[0] if _gap_bounds(m, gR)[0] > bd.rS else None
    if bd.tightR and gL is not None and bd.rS is None and hasL:
        g1 = _gap_bounds(m, gL)[1]
        bd.rS = g1 if g1 < bd.rE else None
    if not hasL and hasR and gR is not None:  # clip head: removed speech before the first kept speech
        g0 = _gap_bounds(m, gR)[0]
        bd.rE = g0 if gR > 0 and g0 > ctx.lo else None
    if hasL and not hasR and gL is not None:  # clip tail
        g1 = _gap_bounds(m, gL)[1]
        bd.rS = g1 if gL < nU and g1 < ctx.hi else None
    # a side without speech next to it is placed like a kept piece without speech
    if hasL and bd.eA is None:
        freeL = True
    if hasR and bd.sB is None:
        freeR = True
    if hasL and hasR and bd.eA is not None and bd.sB is not None and bd.sB < bd.eA:
        bd.sB = bd.eA  # degenerate (pinned inside speech); keep the order
    # zones: material that belongs to nobody
    zA = (bd.eA if bd.eA is not None else (pieces[bd.lp][0] if hasL else ctx.lo),
          bd.rS if bd.rS is not None else (bd.sB if bd.sB is not None else ctx.hi))
    zB = (bd.rE if bd.rE is not None else (bd.eA if bd.eA is not None else ctx.lo),
          bd.sB if bd.sB is not None else (pieces[bd.rp][1] if hasR else ctx.hi))
    if not hasR:
        zA = (zA[0], min(zA[1], ctx.hi))
    if not hasL:
        zB = (max(zB[0], ctx.lo), zB[1])
    ev.update(eA=bd.eA, sB=bd.sB, rS=bd.rS, rE=bd.rE, zoneA=list(zA) if hasL else None,
              zoneB=list(zB) if hasR else None, tightL=bd.tightL, tightR=bd.tightR,
              valleys={"left": vL, "right": vR}, pinned={"left": pinL, "right": pinR},
              free={"left": freeL, "right": freeR})
    # target pause
    if bd.kind != "seam":
        bd.cls = "sentence"
    elif bd.wA is not None:
        bd.cls = _klass(bd.wA.text)
    elif ctx.has_words:
        bd.cls = "sentence"
    else:
        bd.cls = "clause"
    target = targets[bd.cls]
    if adj.pause is not None:
        target = max(0.0, float(adj.pause))
    bd.target = target
    if pinL or pinR:
        bd.flags.add("manual")
    if freeL or freeR:
        bd.flags.add("nonspeech")  # a side without speech: placed at the quietest point near the given time
    if bd.tightL or bd.tightR:
        bd.flags |= {"tight", "mid_speech"}
        if bd.depth < prm.valley_min_db:
            bd.flags.add("no_valley")
    flags0, ev0 = set(bd.flags), dict(bd.ev)
    _place_sides(ctx, bd, pieces, zA, zB, pinL, pinR, freeL, freeR)
    if bd.stuck:
        # told to remove a breath that cannot be parted from the speech, and no room tone took
        # its place: it is cut off at the transition (the pause loses its time; the flag
        # no_room_tone and the evidence say so where that leaves the pause short)
        why = (bd.ev.get("room_tone") or {}).get("reason") or ("" if prm.room_tone else "room tone is off")
        bd.flags, bd.ev, bd.patch, bd.L, bd.R_, bd.stuck = flags0, ev0, [], None, None, []
        bd.cut_stuck, bd.stuck_why = True, why
        _place_sides(ctx, bd, pieces, zA, zB, pinL, pinR, freeL, freeR)
        if "reason" not in bd.ev.get("room_tone", {}):  # _room_tone did not look at it (room tone is off)
            bd.ev["room_tone"] = {"reason": "a breath touching the speech is removed at the transition "
                                            f"(no room tone for it: {why or 'none found'})"}


def _dist(g: tuple[float, float], h: float) -> float:
    return 0.0 if g[0] <= h <= g[1] else min(abs(h - g[0]), abs(h - g[1]))


def _wd(w: _W | None):
    return None if w is None else {"text": w.text, "start": w.start, "end": w.end}


def _last_speech_end(m: _Map, t: float) -> float | None:
    k = int(np.searchsorted(m.us, t, side="left")) - 1
    return float(min(m.ue[k], t)) if k >= 0 else None


def _first_speech_start(m: _Map, t: float) -> float | None:
    k = int(np.searchsorted(m.ue, t, side="right"))
    return float(max(m.us[k], t)) if k < m.us.size else None


def _quietest(ctx: _Ctx, t: float, lo: float, hi: float) -> float:
    """Quietest point near t (soft cost + a small price for moving)."""
    m, prm = ctx.m, ctx.prm
    lo, hi = max(lo, t - prm.nonspeech_search_s), min(hi, t + prm.nonspeech_search_s)
    if hi <= lo:
        return min(max(t, lo), hi) if hi >= lo else t
    a, b = m.idx(lo), m.idx(hi)
    ts = np.arange(a, b + 1) * m.hop
    ts = np.clip(ts, lo, hi)
    c = m.cost[a:b + 1] + prm.nonspeech_move_db_per_s * np.abs(ts - t)
    return float(ts[int(np.argmin(c))])


def _stages_left(m: _Map, prm: PlanParams, eA: float, z1: float, z1_speech: bool, z1_why: str = "edge"):
    """Rooms for the left tail: stage k keeps the first k atomic obstacles.
    Each stage: (tail_min, tail_max, obstacles kept, what ends the room: the
    next obstacle's kind, "removed" before removed speech, else z1_why).
    Before removed speech, a breath leading into it (ending within
    breath_direct_s of it) goes with it, and so does what lies beyond: no
    stage keeps them."""
    obs = _obstacles(m, eA, z1)
    marg = prm.obstacle_margin_s
    out = []
    start = eA
    for k in range(len(obs) + 1):
        if z1_speech and k and (obs[k - 1][1] + marg > z1 - prm.removed_margin_s or (
                obs[k - 1][2] == "breath" and z1 - obs[k - 1][1] <= prm.breath_direct_s)):
            break
        if k < len(obs):
            # an obstacle touching the speech (an exhale glued to the word):
            # the cut goes exactly at the transition
            end = obs[k][0] if (k == 0 and obs[k][0] - eA < marg) else obs[k][0] - marg
            why = obs[k][2]
        elif z1_speech:
            # removed speech follows: keep clear of it (the fade must not catch
            # it), but in a short gap settle for its middle
            end = max(z1 - prm.removed_margin_s, min(start + prm.tail_min_s, 0.5 * (start + z1)))
            why = "removed"
        else:
            end = z1
            why = z1_why
        lo_t = start - eA
        out.append((lo_t, max(lo_t, end - eA), obs[:k], why))
        if k < len(obs):
            start = obs[k][1] + marg
    return out, obs


def _stages_right(m: _Map, prm: PlanParams, sB: float, z0: float, z0_speech: bool, z0_why: str = "edge"):
    """Rooms for the right lead (as _stages_left, from the right speech back).
    After removed speech, a breath trailing it (starting within breath_direct_s
    of it) goes with it."""
    obs = _obstacles(m, z0, sB)
    marg = prm.obstacle_margin_s
    out = []
    end = sB
    rev = obs[::-1]
    for k in range(len(rev) + 1):
        if z0_speech and k and (rev[k - 1][0] - marg < z0 + prm.removed_margin_s or (
                rev[k - 1][2] == "breath" and rev[k - 1][0] - z0 <= prm.breath_direct_s)):
            break
        if k < len(rev):
            # an inhale running into the word: cut exactly at the transition
            start = rev[k][1] if (k == 0 and sB - rev[k][1] < marg) else rev[k][1] + marg
            why = rev[k][2]
        elif z0_speech:
            start = min(z0 + prm.removed_margin_s, max(end - prm.lead_min_s, 0.5 * (z0 + end)))
            why = "removed"
        else:
            start = z0
            why = z0_why
        lo_l = sB - end
        out.append((lo_l, max(lo_l, sB - start), rev[:k], why))
        if k < len(rev):
            end = rev[k][0] - marg
    return out, obs


def _room_left(eA: float, A, keep: float) -> dict:
    """The room of a left pause side's stage A, for a pause asked for by hand:
    from the decay kept after the speech (keep: tail_min_s, as the placement
    keeps it; less where the room is shorter) or a breath kept with it, to
    what ends the stage."""
    lo = min(max(A[0], keep), A[1])
    return {"room": (eA + lo, eA + A[1]), "why": ("kept" if A[2] and A[0] >= lo else "words", A[3])}


def _room_right(sB: float, B, keep: float) -> dict:
    """The room of a right pause side's stage B (keep: lead_min_s), as _room_left."""
    lo = min(max(B[0], keep), B[1])
    return {"room": (sB - B[1], sB - lo), "why": (B[3], "kept" if B[2] and B[0] >= lo else "words")}


def _alloc(target: float, share: float, A: tuple[float, float] | None, B: tuple[float, float] | None,
           minA: float, minB: float) -> tuple[float, float]:
    """Split a pause into tail (after the left speech) and lead (before the
    right speech) within their rooms [lo, hi]; each at least its minimum when
    the room allows."""
    tail = lead = 0.0
    if A is not None and B is not None:
        tail = min(max(target * share, A[0], min(minA, A[1])), A[1])
        lead = min(max(target - tail, B[0], min(minB, B[1])), B[1])
        tail = min(max(target - lead, A[0], min(minA, A[1])), A[1])
    elif A is not None:
        tail = min(max(target, A[0], min(minA, A[1])), A[1])
    elif B is not None:
        lead = min(max(target, B[0], min(minB, B[1])), B[1])
    return tail, lead


def _place_sides(ctx: _Ctx, bd: _Bd, pieces, zA, zB, pinL, pinR, freeL, freeR) -> None:
    prm, m = ctx.prm, ctx.m
    hasL, hasR = bd.lp is not None, bd.rp is not None
    half = 0.5 * ctx.sq_s
    share = prm.tail_share
    # bounds: never outside the window or the pieces' outer ends
    lbound = (pieces[bd.lp][0] if hasL else ctx.lo)
    rbound = (pieces[bd.rp][1] if hasR else ctx.hi)
    pauseL = hasL and not (pinL or freeL or bd.tightL)
    pauseR = hasR and not (pinR or freeR or bd.tightR)
    pause_sides = (pauseL, pauseR)  # before a breath next to the speech turns one into a "close" side
    # fixed contributions of non-pause sides
    if hasL and pinL:
        bd.L = _Side(bd.a, bd.a - half, bd.a + half, "pin", m.soft)
    elif hasL and freeL:
        z1 = bd.rS if bd.rS is not None else bd.b + prm.nonspeech_search_s
        t = _quietest(ctx, bd.a, lbound + ctx.fd_s, max(lbound + ctx.fd_s, min(z1, rbound)))
        bd.L = _Side(t, t - half, t + half, "free", m.cost)
    elif hasL and bd.tightL:
        r0, r1 = _valley_range(m, bd.eA, prm.tight_range_db, half)
        bd.L = _Side(bd.eA, r0, r1, "tight", np.clip(m.exs, 0.0, None))
    if hasR and pinR:
        bd.R_ = _Side(bd.b, bd.b - half, bd.b + half, "pin", m.soft)
    elif hasR and freeR:
        z0 = bd.rE if bd.rE is not None else bd.a - prm.nonspeech_search_s
        t = _quietest(ctx, bd.b, min(max(z0, lbound), rbound - ctx.fd_s), rbound - ctx.fd_s)
        bd.R_ = _Side(t, t - half, t + half, "free", m.cost)
    elif hasR and bd.tightR:
        r0, r1 = _valley_range(m, bd.sB, prm.tight_range_db, half)
        bd.R_ = _Side(bd.sB, r0, r1, "tight", np.clip(m.exs, 0.0, None))
    if not (pauseL or pauseR):
        return
    target = bd.target
    # stages (rooms) on each pause side
    stL = stR = None
    if pauseL:
        z1_speech = bd.rS is not None or (not hasR) and zA[1] < ctx.hi
        stL, _ = _stages_left(m, prm, bd.eA, zA[1], z1_speech and bd.rS is not None,
                              "all" if hasR and bd.rS is None and bd.sB is not None else "edge")
    if pauseR:
        stR, _ = _stages_right(m, prm, bd.sB, zB[0], bd.rE is not None,
                               "all" if hasL and bd.rE is None and bd.eA is not None else "edge")
    bd.stuck = [(left, o) for left, st, ok in ((True, stL, pauseL), (False, stR, pauseR))
                if ok and (o := _told_stuck(ctx, bd, st, left)) is not None]
    flags_extra = set()
    # A breath right next to the kept speech, too close for the usual tail /
    # lead and obstacle margin, goes (unless breaths="keep" keeps that inhale):
    # the cut goes in the dip between them (see _close_side) and that side's
    # share of the pause is what the dip leaves. An editor does the same: a cut
    # 10-20 ms off the word with a short fade, rather than 0.4 s of breath kept
    # for the sake of 20 ms of room tone.
    keep_in = pauseR and _keeps_inhale(prm, bd, stR, target)
    close = {}
    if pauseL:
        side = _close_side(ctx, bd, zA[1], True)
        if side is not None:
            bd.L, pauseL, close["left"] = side, False, side
    if pauseR and not keep_in:
        side = _close_side(ctx, bd, zB[0], False)
        if side is not None:
            bd.R_, pauseR, close["right"] = side, False, side
    if close:
        flags_extra.add("breath_close")
        bd.ev["close"] = {k: [v.lo, v.pref, v.hi] for k, v in close.items()}
    if not (pauseL or pauseR):
        got = (bd.L.pref - bd.eA if hasL and bd.eA is not None else 0.0) + \
            (bd.sB - bd.R_.pref if hasR and bd.sB is not None else 0.0)
        bd.ev["room_limited"] = bool(got < target - 1e-6)
        bd.ev["stages"] = {"left": _stage_ev(stL) if stL else None, "right": _stage_ev(stR) if stR else None,
                           "chosen": [None, None]}
        bd.flags |= flags_extra
        _room_tone(ctx, bd, stL, stR, pause_sides)
        return
    shared = pauseL and pauseR and bd.rS is None and bd.rE is None  # one gap: the same obstacles from both ends
    fixed = ("pin", "tight", "close")
    # how much of the target the pause sides must provide
    tgtL = tgtR = None
    if pauseL and pauseR:
        pass
    elif pauseL:
        if hasR and bd.R_ is not None and bd.R_.mode in fixed and bd.sB is not None:
            tgtL = max(0.0, target - max(0.0, bd.sB - bd.R_.pref))
        else:
            tgtL = target * share
    elif pauseR:
        if hasL and bd.L is not None and bd.L.mode in fixed and bd.eA is not None:
            tgtR = max(0.0, target - max(0.0, bd.L.pref - bd.eA))
        else:
            tgtR = target * (1.0 - share)
    kL = kR = 0
    minL = _with_speech(ctx, bd, stL, True) if pauseL else 0
    minR = _with_speech(ctx, bd, stR, False) if pauseR else 0
    if pauseL and pauseR:
        nobs = len(stL) - 1
        options = [(0, 1), (0, 0)] if keep_in else [(0, 0)]
        options = list(dict.fromkeys((max(i, minL), max(j, minR)) for i, j in options))
        if shared and all(i + j > nobs for i, j in options):
            options = [(minL, nobs - minL)] if minL else [(nobs - minR, minR)]
        best = None
        for (i, j) in options:
            if shared and i + j > nobs:
                continue
            A, B = stL[i], stR[j]
            meet = shared and i + j == nobs
            tail, lead = _alloc(target, share, A[:2], B[:2], prm.tail_min_s, prm.lead_min_s)
            if meet:
                tail, lead = _meet(bd.eA, bd.sB, tail, lead)
            pause = tail + lead
            kept = A[2] + B[2]
            limit = target * prm.breath_keep_max if (i, j) == (0, 1) and bd.breaths == "keep" else None
            if limit is not None and pause > limit:
                continue
            err = abs(pause - target)
            if i or j:
                err -= 1e-6  # on equal terms, keeping the inhale (it sits naturally before speech)
            if best is None or err < best[0] - 1e-9 or (bd.breaths == "keep" and (i, j) == (0, 1) and best[1] == (0, 0)):
                best = (err, (i, j), tail, lead, kept, A, B, meet)
            if bd.breaths == "keep" and (i, j) == (0, 1):
                break
        _, (kL, kR), tail, lead, kept, A, B, meet = best
        if any(o[2] == "breath" for o in kept):
            flags_extra.add("breath_kept")
        bd.ev["room_limited"] = bool(tail + lead < target - 1e-6)
        tL, tR = bd.eA + tail, bd.sB - lead
        loL, hiL = bd.eA + min(max(A[0], prm.tail_min_s), A[1]), bd.eA + A[1]
        loR, hiR = bd.sB - B[1], bd.sB - min(max(B[0], prm.lead_min_s), B[1])
        if meet:
            loL, hiL = min(loL, tL), max(min(hiL, bd.sB - min(prm.lead_min_s, B[1])), tL)
            loR, hiR = min(max(loR, bd.eA + min(prm.tail_min_s, A[1])), tR), max(hiR, tR)
            if tR - tL < ctx.sq_s:
                # nothing (or under a frame) to remove: the pause is the whole
                # stretch wherever the two points meet, so meet where it is quietest
                q = _quiet_in(m, max(loL, loR), min(hiL, hiR), 0.5 * (tL + tR))
                tL = tR = q
        bd.L = _Side(tL, loL, max(hiL, loL), "pause", m.cost, "lo", _slack(prm, loL - bd.eA),
                     **_room_left(bd.eA, A, prm.tail_min_s))
        bd.R_ = _Side(tR, min(loR, hiR), hiR, "pause", m.cost, "hi", _slack(prm, bd.sB - hiR),
                      **_room_right(bd.sB, B, prm.lead_min_s))
        bd.ev["stages"] = {"left": _stage_ev(stL), "right": _stage_ev(stR), "chosen": [kL, kR],
                           "tail": tail, "lead": lead, "shared": shared}
    elif pauseL:
        i = minL
        A = stL[i]
        tail, _ = _alloc(tgtL, 1.0, A[:2], None, prm.tail_min_s, 0.0)
        if any(o[2] == "breath" for o in A[2]):
            flags_extra.add("breath_kept")
        bd.ev["room_limited"] = bool(tail < tgtL - 1e-6)
        tL = bd.eA + tail
        hiL = bd.eA + A[1]
        if bd.R_ is not None and bd.R_.mode in ("pin", "free", "tight", "close"):
            hiL = min(hiL, max(bd.R_.pref, bd.eA))
            tL = min(tL, hiL)
        loL = min(bd.eA + min(max(A[0], prm.tail_min_s), A[1]), tL)
        bd.L = _Side(tL, loL, max(hiL, loL), "pause", m.cost, "lo", _slack(prm, loL - bd.eA),
                     **_room_left(bd.eA, A, prm.tail_min_s))
        bd.ev["stages"] = {"left": _stage_ev(stL), "chosen": [i, None], "tail": tail}
    elif pauseR:
        j = max(int(_keeps_inhale(prm, bd, stR, tgtR)), minR)
        B = stR[j]
        _, lead = _alloc(tgtR, 0.0, None, B[:2], 0.0, prm.lead_min_s)
        if any(o[2] == "breath" for o in B[2]):
            flags_extra.add("breath_kept")
        bd.ev["room_limited"] = bool(lead < tgtR - 1e-6)
        tR = bd.sB - lead
        loR = bd.sB - B[1]
        if bd.L is not None and bd.L.mode in ("pin", "free", "tight", "close"):
            loR = max(loR, min(bd.L.pref, bd.sB))
            tR = max(tR, loR)
        hiR = max(bd.sB - min(max(B[0], prm.lead_min_s), B[1]), tR)
        bd.R_ = _Side(tR, min(loR, hiR), hiR, "pause", m.cost, "hi", _slack(prm, bd.sB - hiR),
                      **_room_right(bd.sB, B, prm.lead_min_s))
        bd.ev["stages"] = {"right": _stage_ev(stR), "chosen": [None, j], "lead": lead}
    bd.flags |= flags_extra
    _room_tone(ctx, bd, stL, stR, pause_sides)


def _with_speech(ctx: _Ctx, bd: _Bd, st, left: bool, forced: bool | None = None) -> int:
    """How many obstacles next to the speech on a pause side stay with it (0 or 1).

    A breath that cannot be parted from the speech (it touches it, no dip
    between them) stays with it, in either breaths mode: a cut at the
    transition would land in the breath's sound and take the start (end) of
    the word hidden under it. A seam whose own adjustment says "remove" keeps
    its time all the same, with room tone in place of its sound (_told_stuck),
    and cuts at the transition only where no room tone can take its place
    (bd.cut_stuck; ``forced`` asks as if that were so or not). Any other breath
    goes, whatever the pause. A click right at the speech edge (prevoicing of
    b/d/g, a lip opening, a release) belongs to the word: never cut between it
    and the speech."""
    prm, m = ctx.prm, ctx.m
    forced = bd.cut_stuck if forced is None else forced
    if left:
        stuck = not forced and len(st) > 1 and _stuck(st[1][2][0], bd.eA, True, m.hop)
        return int(_edge_click(st, prm.obstacle_margin_s + prm.tail_min_s, bd.eA, True)
                   or _glued(st, prm, bd.eA) or stuck)
    stuck = not forced and len(st) > 1 and _stuck(st[1][2][-1], bd.sB, False, m.hop)
    return int(_edge_click(st, prm.obstacle_margin_s + prm.lead_min_s, bd.sB, False) or stuck)


def _told_stuck(ctx: _Ctx, bd: _Bd, st, left: bool) -> tuple | None:
    """The breath touching the speech on this pause side (stages st) that the
    seam is told to remove (its SeamAdjust.breaths is "remove"): the placement
    keeps its time as if it stayed with the speech, so that the cut keeps its
    pause and lies in the quiet beyond it, and room tone takes the place of its
    sound (_room_tone). None: no such breath (or none could: bd.cut_stuck)."""
    if bd.cut_stuck or bd.adj is None or bd.adj.breaths != "remove" or st is None or len(st) < 2:
        return None
    if _with_speech(ctx, bd, st, left, False) and not _with_speech(ctx, bd, st, left, True):
        return st[1][2][0] if left else st[1][2][-1]
    return None


def _slack(prm: PlanParams, room: float) -> float:
    """How far a pause side's point may go past the guarded end of its range
    (room: from there to the speech) when the frame grid forces it: down to
    close_margin_s from the speech."""
    return max(0.0, room - prm.close_margin_s)


def _keeps_inhale(prm: PlanParams, bd: _Bd, st, tgt: float) -> bool:
    """breaths="keep": is there an inhale directly before the right speech
    (within breath_direct_s) whose keeping leaves the pause under tgt ×
    breath_keep_max?"""
    if bd.breaths != "keep" or st is None or len(st) < 2:
        return False
    last = st[1][2][-1]
    return last[2] == "breath" and bd.sB - last[1] <= prm.breath_direct_s \
        and st[1][0] + prm.obstacle_margin_s <= tgt * prm.breath_keep_max


def _stuck(o: tuple, edge: float, left: bool, hop: float) -> bool:
    """A breath that touches the speech (no dip between them): it cannot be parted from it."""
    return o[2] == "breath" and (o[0] - edge if left else edge - o[1]) < 0.5 * hop


def _close_side(ctx: _Ctx, bd: _Bd, z: float, left: bool) -> _Side | None:
    """The cut next to a breath that lies right after the left speech (before
    the right one), parted from it by a dip but too close for the usual tail
    (lead) plus obstacle_margin_s. The cut goes in the dip, close_margin_s (at
    most half the dip) from the breath, so the tail (lead) is the rest of the
    dip; when the frame grid forces a move it may go anywhere in the dip but
    close_edge_s from either. A point costs the level there (the quietest
    moment of the dip wins). None: no such breath."""
    prm, m = ctx.prm, ctx.m
    if left:
        obs = _obstacles(m, bd.eA, z)
        if not obs:
            return None
        o, need = obs[0], prm.tail_min_s
        gap = o[0] - bd.eA
    else:
        obs = _obstacles(m, z, bd.sB)
        if not obs:
            return None
        o, need = obs[-1], prm.lead_min_s
        gap = bd.sB - o[1]
    if o[2] != "breath" or gap < 0.5 * m.hop or gap >= prm.obstacle_margin_s + need:
        return None
    marg, edge = min(prm.close_margin_s, 0.5 * gap), min(prm.close_edge_s, 0.5 * gap)
    if left:
        return _Side(o[0] - marg, bd.eA + edge, o[0] - edge, "close", ctx.level, "lo")
    return _Side(o[1] + marg, o[1] + edge, bd.sB - edge, "close", ctx.level, "hi")


def _edge_click(st, within: float, edge: float, left: bool) -> bool:
    """Is the obstacle nearest the speech a click within `within` s of it?"""
    if st is None or len(st) < 2 or st[1][1] - st[1][0] < 1e-3:
        return False  # (no room left beyond it: cutting before it is the lesser evil)
    o = st[1][2][0]
    gap = o[0] - edge if left else edge - o[1]
    return o[2] == "click" and gap < within


def _glued(st, prm: PlanParams, eA: float) -> bool:
    """A short breath glued to the end of the left speech (see glued_breath_max_s)."""
    if st is None or len(st) < 2 or st[1][1] - st[1][0] < 1e-3:
        return False
    o = st[1][2][0]
    return o[2] == "breath" and o[0] - eA < prm.obstacle_margin_s and o[1] - o[0] < prm.glued_breath_max_s


def _quiet_in(m: _Map, lo: float, hi: float, t: float) -> float:
    """Quietest point of [lo, hi] by the cut cost (ties: nearest to t)."""
    if hi <= lo:
        return t
    a, b = m.idx(lo), m.idx(hi)
    ts = np.clip(np.arange(a, b + 1) * m.hop, lo, hi)
    c = m.cost[a:b + 1] + 1.0 * np.abs(ts - t)
    return float(ts[int(np.argmin(c))])


def _meet(eA: float, sB: float, tail: float, lead: float) -> tuple[float, float]:
    """Both ends in one quiet stretch: the two cut points may not cross."""
    if eA + tail <= sB - lead:
        return tail, lead
    room = max(0.0, sB - eA)
    tot = tail + lead
    if tot <= 0:
        return 0.0, room
    return room * tail / tot, room * lead / tot


def _stage_ev(st):
    return [{"min": round(s[0], 4), "max": round(s[1], 4), "kept": [list(o[:2]) + [o[2]] for o in s[2]]}
            for s in st]


# ---------------------------------------------------------------------------
# Room tone in place of a breath (Seam.patches)
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class _Room:
    """Where a clip's room tone can come from, and the means to compare levels."""

    s: np.ndarray       # stretches of room tone: starts (s), in order ...
    e: np.ndarray       # ... and ends: every frame quiet (room_tone_quiet_db in both bands, not active),
    #                     nothing hard or active within room_tone_clear_s
    quiet: np.ndarray   # bool per frame: quiet, not active, not hard (the room around a breath)
    cl: np.ndarray      # running sums (length n + 1) of the speech-band power ...
    ch: np.ndarray      # ... and the HF-band power of every frame
    ql: np.ndarray      # ... of quiet frames only
    qh: np.ndarray
    qn: np.ndarray      # ... and their count


_ROOM: "weakref.WeakKeyDictionary[_Map, dict]" = weakref.WeakKeyDictionary()


def _room(ctx: _Ctx) -> _Room:
    """The clip's room tone stretches (memoised with its acoustic map)."""
    prm, m, f = ctx.prm, ctx.m, ctx.f
    key = (prm.room_tone_quiet_db, prm.room_tone_clear_s)
    d = _ROOM.get(m)
    if d is None:
        d = {}
        _ROOM[m] = d
    r = d.get(key)
    if r is not None:
        return r
    act = f.active.astype(bool) | m.hard
    quiet = (m.ex <= prm.room_tone_quiet_db) & ~act
    k = int(round(prm.room_tone_clear_s / m.hop))
    near = _wmax(act.astype(np.float64), k) > 0 if m.n else act
    s, e = mask_runs(quiet & ~near)
    pl = np.power(10.0, m.lv / 10.0)
    ph = np.power(10.0, f.hf_db.astype(np.float64) / 10.0)

    def run(v):
        return np.concatenate(([0.0], np.cumsum(v)))

    r = _Room(s=np.array([m.edge(int(i)) for i in s]), e=np.array([m.edge(int(i)) for i in e]), quiet=quiet,
              cl=run(pl), ch=run(ph), ql=run(np.where(quiet, pl, 0.0)), qh=run(np.where(quiet, ph, 0.0)),
              qn=run(quiet.astype(np.float64)))
    d[key] = r
    return r


def _db_of(p: float) -> float:
    return 10.0 * math.log10(max(p, 1e-12))


def _tone_level(m: _Map, r: _Room, t0: float, t1: float) -> tuple[float, float]:
    """Speech-band and HF-band level (dB, power mean) of the frames inside [t0, t1)."""
    i0 = min(max(math.ceil(t0 / m.hop + 0.5 - 1e-9), 0), m.n - 1)
    i1 = max(min(math.floor(t1 / m.hop + 0.5 + 1e-9), m.n), i0 + 1)
    n = i1 - i0
    return _db_of((r.cl[i1] - r.cl[i0]) / n), _db_of((r.ch[i1] - r.ch[i0]) / n)


def _room_level(m: _Map, r: _Room, t0: float, t1: float) -> tuple[float, float] | None:
    """The room around [t0, t1): level of the quiet frames just before and
    after it (within 0.3 s; 1 s or 3 s when there are too few), both bands."""
    a0, a1 = m.idx(t0), m.idx(t1) + 1
    for w in (0.3, 1.0, 3.0):
        k = int(round(w / m.hop))
        b0, b1 = max(a0 - k, 0), min(a1 + k, m.n)
        n = (r.qn[a0] - r.qn[b0]) + (r.qn[b1] - r.qn[a1])
        if n >= 8:  # 40 ms of room
            pl = (r.ql[a0] - r.ql[b0]) + (r.ql[b1] - r.ql[a1])
            ph = (r.qh[a0] - r.qh[b0]) + (r.qh[b1] - r.qh[a1])
            return _db_of(pl / n), _db_of(ph / n)
    return None


def _minus(lo: float, hi: float, holes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """[lo, hi] without the holes."""
    out = [(lo, hi)]
    for h0, h1 in holes:
        nxt = []
        for a, b in out:
            if h1 <= a or h0 >= b:
                nxt.append((a, b))
                continue
            if h0 > a:
                nxt.append((a, h0))
            if h1 < b:
                nxt.append((h1, b))
        out = nxt
    return out


_TONE_S_PER_DB = 10.0  # choosing the tone: 10 s further away costs like 1 dB more level difference


def _place_tone(m: _Map, r: _Room, u: float, v: float, n: float, t0: float, ref,
                tol: float) -> tuple[float, float, tuple] | None:
    """The best start c of n seconds of tone in [u, v] for a stretch at t0:
    (cost, c, (speech dB, HF dB)) of the closest match to ref among those
    within tol dB of it in both bands (level first, then time); None when
    there is none (or [u, v] is shorter than n)."""
    if v - u < n:
        return None
    span = v - u - n
    cands = {u, v - n, min(max(t0, u), v - n)}
    steps = min(int(span / max(0.5 * n, 0.05)), 20)
    cands |= {u + span * i / steps for i in range(1, steps)} if steps > 1 else set()
    best = None
    for c in sorted(cands):
        lv = _tone_level(m, r, c, c + n)
        d = max(abs(lv[0] - ref[0]), abs(lv[1] - ref[1]))
        if d > tol:
            continue
        cost = d + abs(c - t0) / _TONE_S_PER_DB
        if best is None or cost < best[0] - 1e-12:
            best = (cost, c, lv)
    return best


def _find_tone(ctx: _Ctx, t0: float, t1: float, holes: list[tuple[float, float]]
               ) -> tuple[float | None, list[list[float]], str]:
    """Room tone for [t0, t1): (tone, pieces, why). The tone comes from room
    tone stretches within room_tone_search_s, not from the holes, and matches
    the room around [t0, t1) in both bands within room_tone_match_db; the
    closest match wins (level first, then time). One stretch long enough is
    used whole (no pieces); without one, two or else three pieces of at least
    room_tone_piece_s from different stretches (each matching the room, and
    one another, within room_tone_match_db) follow one another, each handing
    over to the next over room_tone_fade_s: no sound is heard twice, so
    nothing loops. (None, [], why) when there is no such tone."""
    prm, m = ctx.prm, ctx.m
    r = _room(ctx)
    n = t1 - t0
    ref = _room_level(m, r, t0, t1)
    if ref is None:
        return None, [], "no quiet room around it to match the tone to"
    tol = prm.room_tone_match_db
    lo, hi = max(t0 - prm.room_tone_search_s, 0.0), t1 + prm.room_tone_search_s
    pmin = prm.room_tone_piece_s
    free = []  # the parts of room tone stretches the tone may come from, at least a piece long
    for k in range(int(np.searchsorted(r.e, lo + min(n, pmin))), r.s.size):
        if r.s[k] > hi - min(n, pmin):
            break
        free += [(u, v) for u, v in _minus(max(float(r.s[k]), lo), min(float(r.e[k]), hi), holes)
                 if v - u >= min(n, pmin)]
    best, long_enough = None, False
    for u, v in free:
        long_enough = long_enough or v - u >= n
        b = _place_tone(m, r, u, v, n, t0, ref, tol)
        if b is not None and (best is None or b[0] < best[0] - 1e-12):
            best = b
    if best is not None:
        return round(best[1], 6), [], ""
    J = prm.room_tone_fade_s
    ok = None
    for k in range(2, max(prm.room_tone_pieces, 1) + 1):
        need = n + (k - 1) * J  # the pieces overlap by J where they hand over
        if need < k * pmin:
            break
        if ok is None:  # the stretches that match the room as a whole, the best few (by level, then time)
            ok = []
            for u, v in free:
                b = _place_tone(m, r, u, v, v - u, t0, ref, tol) if v - u >= pmin else None
                if b is not None:
                    ok.append((b[0], u, v))
            ok = sorted(ok)[:8]
        for combo in itertools.combinations(ok, k):
            have = [c[2] - c[1] for c in combo]
            if sum(have) < need - 1e-9:
                continue
            spare = sum(h - pmin for h in have)
            lens = [pmin + (h - pmin) * (need - k * pmin) / spare if spare > 0 else pmin for h in have]
            placed = [_place_tone(m, r, c[1], c[2], ln, t0, ref, tol) for c, ln in zip(combo, lens)]
            if any(p is None for p in placed):
                continue
            lvs = [p[2] for p in placed]
            if any(max(abs(a[0] - b[0]), abs(a[1] - b[1])) > tol for a, b in itertools.combinations(lvs, 2)):
                continue
            cost = sum(p[0] * ln for p, ln in zip(placed, lens)) / need
            if best is None or cost < best[0] - 1e-12:
                best = (cost, placed, lens)
        if best is not None:
            _, placed, lens = best
            ats, at = [], t0
            for ln in lens[:-1]:
                at += ln - J
                ats.append(at)
            return (round(placed[0][1], 6),
                    [[round(a, 6), round(p[1], 6)] for a, p in zip(ats, placed[1:])], "")
    if long_enough:
        return None, [], f"no stretch of room tone within {tol:g} dB of the room around it"
    if ok:  # pieces that match the room, but not enough of them or not one another
        return None, [], (f"no stretch of room tone {n:.2f} s long within {prm.room_tone_search_s:g} s, "
                          f"nor pieces of it that match one another")
    return None, [], f"no stretch of room tone {n:.2f} s long within {prm.room_tone_search_s:g} s"


def _patch_spans(ctx: _Ctx, bd: _Bd, obs: list) -> list[list[float]]:
    """[start, end, fade_in, fade_out] of the patches over these obstacles: the
    tone replaces each fully from room_tone_pad_s before to room_tone_pad_s
    after it and fades over room_tone_fade_s beyond that, but never closer
    than close_edge_s to the speech (a fade that does not fit there is
    shortened, to room_tone_fade_min_s at least: it then reaches into the
    obstacle's faint edge). Obstacles whose patches would touch share one."""
    prm = ctx.prm
    pad, F, fmin, guard = prm.room_tone_pad_s, prm.room_tone_fade_s, prm.room_tone_fade_min_s, prm.close_edge_s
    groups: list[list[float]] = []
    for o in sorted(obs):
        if groups and o[0] - groups[-1][1] < 2.0 * (pad + F):
            groups[-1][1] = max(groups[-1][1], o[1])
        else:
            groups.append([o[0], o[1]])
    out = []
    for g0, g1 in groups:
        start = max(g0 - pad - F, bd.eA + guard)
        end = min(g1 + pad + F, bd.sB - guard)
        if end - start < 2.0 * fmin:
            continue
        fi = min(F, max(fmin, g0 - pad - start))
        fo = min(F, max(fmin, end - g1 - pad))
        out.append([round(start, 6), round(end, 6), round(fi, 6), round(fo, 6)])
    return out


def _sides_for(ctx: _Ctx, bd: _Bd, A, B, tail: float, lead: float, meet: bool, fixL: _Side | None,
               fixR: _Side | None, edgeL: float, edgeR: float) -> tuple[_Side, _Side]:
    """The sides of a seam whose pause sides (A: rooms of the left tail, B of
    the right lead; None for a fixed side) take this tail and lead. The frame
    grid may push a point past its guarded end down to close_margin_s from
    edgeL / edgeR (the speech, or the last replaced obstacle)."""
    prm, m = ctx.prm, ctx.m
    tL, tR = bd.eA + tail, bd.sB - lead
    if A is not None and B is not None:
        loL, hiL = bd.eA + min(max(A[0], prm.tail_min_s), A[1]), bd.eA + A[1]
        loR, hiR = bd.sB - B[1], bd.sB - min(max(B[0], prm.lead_min_s), B[1])
        if meet:
            loL, hiL = min(loL, tL), max(min(hiL, bd.sB - min(prm.lead_min_s, B[1])), tL)
            loR, hiR = min(max(loR, bd.eA + min(prm.tail_min_s, A[1])), tR), max(hiR, tR)
            if tR - tL < ctx.sq_s:
                q = _quiet_in(m, max(loL, loR), min(hiL, hiR), 0.5 * (tL + tR))
                tL = tR = q
        return (_Side(tL, loL, max(hiL, loL), "pause", m.cost, "lo", _slack(prm, loL - edgeL),
                      **_room_left(bd.eA, A, prm.tail_min_s)),
                _Side(tR, min(loR, hiR), hiR, "pause", m.cost, "hi", _slack(prm, edgeR - hiR),
                      **_room_right(bd.sB, B, prm.lead_min_s)))
    if A is not None:
        hiL = min(bd.eA + A[1], max(fixR.pref, bd.eA))
        tL = min(tL, hiL)
        loL = min(bd.eA + min(max(A[0], prm.tail_min_s), A[1]), tL)
        return _Side(tL, loL, max(hiL, loL), "pause", m.cost, "lo", _slack(prm, loL - edgeL),
                     **_room_left(bd.eA, A, prm.tail_min_s)), fixR
    loR = max(bd.sB - B[1], min(fixL.pref, bd.sB))
    tR = max(tR, loR)
    hiR = max(bd.sB - min(max(B[0], prm.lead_min_s), B[1]), tR)
    return fixL, _Side(tR, min(loR, hiR), hiR, "pause", m.cost, "hi", _slack(prm, edgeR - hiR),
                       **_room_right(bd.sB, B, prm.lead_min_s))


def _room_tone(ctx: _Ctx, bd: _Bd, stL, stR, pause_sides: tuple[bool, bool]) -> None:
    """Where removing the breaths leaves a pause seam's quiet more than 1.5
    frames short of its target: keep the time of breaths (and clicks) instead,
    their sound replaced by room tone, when that brings the pause at least a
    frame closer to the target. The breaths kept are whole ones next to the
    kept quiet (the stages), never one that stays with the speech nor one the
    seam keeps because its breaths are kept. A seam told to keep them in a
    reel that removes them gets room tone for the rest, and at least the pause
    it has without that choice (bd.floor): where its own placement falls more
    than half a frame short of that, the choices aim at it, and one of them is
    the placement without the choice (bd.twin) with the breaths kept here
    heard instead of replaced, where their time is in it. A breath touching the
    speech that the seam is told to remove (bd.stuck) is always replaced: as
    placed (its time kept) or with the pause lengthened as above; where no
    room tone is found for it, _analyse places the seam again with the breath
    cut off at the transition (bd.cut_stuck), and that seam gets no room tone
    at all (any other change could move that cut, the two sides share the
    sub-frame offset, further into the word hidden under the breath). Among
    the choices that come within half a frame of the best pause the one leaving
    no cut right next to a word ("close"), then replacing the fewest
    obstacles, then the least time wins, and only if room tone is found for
    each of its patches. The patches go to ``bd.patch``; the reason when there
    are none to ``bd.ev["room_tone"]``. A pause asked for by hand is to be met
    on the frame grid: there half a frame short is already too short, and a
    choice half a frame closer is closer."""
    prm, m = ctx.prm, ctx.m
    if not (prm.room_tone and bd.kind == "seam" and "remove" in (bd.breaths, prm.breaths) and bd.target > 0
            and bd.eA is not None and bd.sB is not None and bd.L is not None and bd.R_ is not None):
        return
    target, sq = bd.target, ctx.sq_s
    hand = bd.adj is not None and bd.adj.pause is not None
    short, gain = (0.5 * sq, 0.5 * sq) if hand else (1.5 * sq, sq)
    base = max(0.0, bd.L.pref - bd.eA) + max(0.0, bd.sB - bd.R_.pref)
    need = {True: [o for left, o in bd.stuck if left], False: [o for left, o in bd.stuck if not left]}
    lengthen = base < target - short
    if bd.floor is not None and base < bd.floor - 0.5 * sq:
        # told to keep its breaths: at least the pause it has without that choice
        lengthen, target = True, max(target, bd.floor)
    if not (lengthen or bd.stuck):
        return
    ev: dict = {"base_pause": base}
    if bd.floor is not None:
        ev["pause_without_keep"] = bd.floor
    bd.ev["room_tone"] = ev

    def forced_stuck(left: bool) -> bool:
        """A breath touching the speech that the seam is told to remove: the cut lies at the
        transition, where the word's edge may hide under the breath."""
        st, ok = (stL, pause_sides[0]) if left else (stR, pause_sides[1])
        return bool(ok and st is not None and len(st) > 1 and _with_speech(ctx, bd, st, left) == 0
                    and _stuck(st[1][2][0] if left else st[1][2][-1], bd.eA if left else bd.sB, left, m.hop))

    if forced_stuck(True) or forced_stuck(False):
        # never replaced, and nothing else changed at this seam: any other change could move that
        # cut (the two share the sub-frame offset) further into the hidden word
        ev["reason"] = "a breath touching the speech is removed at the transition"
        if bd.stuck_why is not None:
            ev["reason"] += f" (no room tone for it: {bd.stuck_why or 'none found'})"
            bd.flags.add("no_room_tone")
        return
    chosen = (bd.ev.get("stages") or {}).get("chosen") or [None, None]

    def options(left: bool):
        """(kind, stage, first obstacle replaced) per choice for one side."""
        st, side, ok = (stL, bd.L, pause_sides[0]) if left else (stR, bd.R_, pause_sides[1])
        if not ok or st is None or side.mode not in ("pause", "close"):
            return [("fixed", 0, 0)]
        if side.mode == "close":  # its breath (beyond the dip) may stay, replaced
            return [("fixed", 0, 0)] + [("stage", k, 0) for k in range(1, len(st))]
        k0 = _with_speech(ctx, bd, st, left)
        if bd.breaths == "keep" and chosen[0 if left else 1]:
            k0 = max(k0, chosen[0 if left else 1])  # what the seam keeps for its breaths stays as it is
        return [("stage", k, k0) for k in range(k0, len(st))]

    optL, optR = options(True), options(False)
    shared = bd.rS is None and bd.rE is None and stL is not None and stR is not None
    nobs = len(stL) - 1 if shared else 0
    cands = []
    if bd.stuck:
        # the seam as placed, its breaths touching the speech replaced
        rep = need[True] + need[False]
        kept = [o for side, k in ((stL, chosen[0]), (stR, chosen[1])) if side is not None and k is not None
                for o in side[k][2] if o not in rep]
        cands.append((abs(base - target), int(bd.L.mode == "close") + int(bd.R_.mode == "close"), len(rep),
                      sum(o[1] - o[0] for o in rep), None, None, 0, 0, base, 0.0, False, need[True], need[False],
                      kept, (bd.L, bd.R_)))
    tw = bd.twin
    if bd.floor is not None and lengthen and tw is not None and tw.L is not None and tw.R_ is not None:
        # the seam as it is without the choice, the breaths kept here heard in it instead of replaced
        # (where their time is in it): its pause, and no more removed
        keep_obs = [o for side, k in ((stL, chosen[0]), (stR, chosen[1])) if side is not None and k
                    for o in side[k][2]]
        tL, tR = tw.L.pref, tw.R_.pref

        def in_twin(o) -> bool:
            return bd.eA - 1e-9 <= o[0] and o[1] <= tL + 1e-9 or tR - 1e-9 <= o[0] and o[1] <= bd.sB + 1e-9

        if keep_obs and all(in_twin(o) for o in keep_obs):
            spans_tw = [(q.start, q.end) for q in tw.patch]
            rep = [o for o in m.obs if in_twin(o) and o not in keep_obs
                   and any(a <= 0.5 * (o[0] + o[1]) <= b for a, b in spans_tw)]
            kept = [o for o in m.obs if in_twin(o) and o not in rep]
            p_tw = max(0.0, tL - bd.eA) + max(0.0, bd.sB - tR)
            cands.append((abs(p_tw - target), int(tw.L.mode == "close") + int(tw.R_.mode == "close"), len(rep),
                          sum(o[1] - o[0] for o in rep), None, None, 0, 0, p_tw, 0.0, False,
                          [o for o in rep if o[1] <= tL + 1e-9], [o for o in rep if o[1] > tL + 1e-9], kept,
                          (tw.L, tw.R_)))
    for kl, i, i0 in optL:
        for kr, j, j0 in optR:
            nrep = (i - i0 if kl == "stage" else 0) + (j - j0 if kr == "stage" else 0)
            if not lengthen or nrep + len(bd.stuck) == 0 \
                    or (shared and (i if kl == "stage" else 0) + (j if kr == "stage" else 0) > nobs):
                continue
            A = stL[i] if kl == "stage" else None
            B = stR[j] if kr == "stage" else None
            meet = shared and A is not None and B is not None and i + j == nobs
            if A is not None and B is not None:
                tail, lead = _alloc(target, prm.tail_share, A[:2], B[:2], prm.tail_min_s, prm.lead_min_s)
                if meet:
                    tail, lead = _meet(bd.eA, bd.sB, tail, lead)
            elif A is not None:
                lead = max(0.0, bd.sB - bd.R_.pref)
                tail, _ = _alloc(max(0.0, target - lead), 1.0, A[:2], None, prm.tail_min_s, 0.0)
                tail = min(tail, max(0.0, bd.R_.pref - bd.eA))
            else:
                tail = max(0.0, bd.L.pref - bd.eA)
                _, lead = _alloc(max(0.0, target - tail), 0.0, None, B[:2], 0.0, prm.lead_min_s)
                lead = min(lead, max(0.0, bd.sB - bd.L.pref))
            repL = need[True] + (list(A[2][i0:i]) if A is not None else [])
            repR = need[False] + (list(B[2][j0:j]) if B is not None else [])
            err = abs(tail + lead - target)
            if err <= abs(base - target) - gain:
                secs = sum(o[1] - o[0] for o in repL + repR)
                close = int(A is None and bd.L.mode == "close") + int(B is None and bd.R_.mode == "close")
                kept = [o for o in (list(A[2][:i0]) if A is not None else []) + (list(B[2][:j0]) if B is not None
                                                                                 else []) if o not in repL + repR]
                cands.append((err, close, nrep + len(bd.stuck), secs, A, B, i0, j0, tail, lead, meet, repL, repR,
                              kept, None))
    if not cands:
        ev["reason"] = "no breath to keep that would lengthen the pause"
        return
    # among the choices within half a frame of the best pause: rather no cut right next to a word
    # (its fade comes within a few ms of the word), then the fewest obstacles replaced, the least time
    best = min(c[0] for c in cands)
    near = sorted((c for c in cands if c[0] <= best + 0.5 * sq), key=lambda c: (c[1], c[2], c[3], c[0]))
    rest = sorted((c for c in cands if c[0] > best + 0.5 * sq), key=lambda c: (c[0], c[1], c[2], c[3]))
    why = ""
    for err, _, nrep, _, A, B, i0, j0, tail, lead, meet, repL, repR, kept, fixed in near + rest:
        if fixed is not None:  # as placed (or as without the choice to keep the breaths)
            L, R = fixed
        else:
            L, R = _sides_for(ctx, bd, A, B, tail, lead, meet, None if A is not None else bd.L,
                              None if B is not None else bd.R_, max([o[1] for o in repL] or [bd.eA]),
                              min([o[0] for o in repR] or [bd.sB]))
        rep = repL + repR
        spans = _patch_spans(ctx, bd, rep)
        # the tone comes from anywhere but this pause's kept sound (removed material in its middle is fine)
        g = sq + 0.5 * prm.xfade_room_s + ctx.D
        holes = [(bd.eA - g, L.hi + g), (R.lo - g, bd.sB + g)]
        found: list[P.Patch] = []
        for sp in sorted(spans, key=lambda s: s[0] - s[1]):  # longest first
            c, pieces, why = _find_tone(ctx, sp[0], sp[1], holes + [ts for q in found for ts in q.tone_spans()])
            if c is None:
                break
            found.append(P.Patch(ctx.clip_id, sp[0], sp[1], c, sp[2], sp[3], pieces,
                                 prm.room_tone_fade_s if pieces else 0.0))
        if len(found) != len(spans) or not (spans or fixed is not None and not rep):
            why = why or "nothing left to replace next to the speech"
            continue
        bd.L, bd.R_ = L, R
        bd.patch = sorted(found, key=lambda q: q.start)
        bd.stuck = []
        bd.flags -= {"breath_close", "breath_kept"}
        if any(o[2] == "breath" for o in kept):
            bd.flags.add("breath_kept")
        if "close" in (L.mode, R.mode):
            bd.flags.add("breath_close")
        ev.update(pause=tail + lead, replaced=[list(o[:2]) + [o[2]] for o in rep],
                  patches=[[q.start, q.end, q.tone, q.fade_in, q.fade_out] + ([q.pieces] if q.pieces else [])
                           for q in bd.patch])
        return
    ev["reason"] = why
    bd.flags.add("no_room_tone")


# ---------------------------------------------------------------------------
# Frames: choose n (left), v_in (right) and the shared delta
# ---------------------------------------------------------------------------
_LAM_OUT = 1e4  # cost per second outside a side's allowed range (on top of _BIG)


def _side_cost(ctx: _Ctx, side: _Side, T: np.ndarray) -> np.ndarray:
    m = ctx.m
    c = side.arr[m.idxs(T)].astype(np.float64)
    c = np.minimum(c, _BIG)
    c = c + ctx.prm.move_cost_db_per_s * np.abs(T - side.pref)
    below, above = np.maximum(side.lo - T, 0.0), np.maximum(T - side.hi, 0.0)
    out = below + above
    pen = np.where(out > 1e-9, _BIG + _LAM_OUT * out, 0.0)
    if side.guard:
        # into the kept speech is worse than into the dropped material; the
        # slack before it is better
        into = below if side.guard == "lo" else above
        sl = side.slack or 0.0
        pen = np.where((into > 1e-9) & (into <= sl + 1e-9), 0.5 * _BIG + _LAM_OUT * into, pen)
        pen = pen + np.where(into > sl + 1e-9, 2.0 * _BIG, 0.0)
    return c + pen


def _lattice(pref: float, origin: float, step: float, lo: float, hi: float, extra: int) -> np.ndarray:
    """Integers k with origin + k*step around [lo, hi] and pref."""
    k0 = math.floor((min(lo, pref) - origin) / step) - extra
    k1 = math.ceil((max(hi, pref) - origin) / step) + extra
    if k1 - k0 > 40:  # long rooms (delta 0): stay near pref
        kc = round((pref - origin) / step)
        k0, k1 = max(k0, kc - 20), min(k1, kc + 20)
    return np.arange(k0, k1 + 1)


def _feasible(ks: np.ndarray, lo: int, hi: int | None, pref: float) -> np.ndarray:
    """The lattice ks within [lo, hi]; if none is, the feasible values nearest
    the preference (never a value far from both)."""
    out = ks[ks >= lo]
    if hi is not None:
        out = out[out <= hi]
    if out.size:
        return out
    kc = int(round(pref))
    kc = max(kc, lo) if hi is None else min(max(kc, lo), hi)
    return np.arange(max(lo, kc - 20), (kc + 20 if hi is None else min(hi, kc + 20)) + 1)


def _deltas(ctx: _Ctx) -> np.ndarray:
    """The sub-frame offsets of the sound join tried (every 0.5 ms within ± D)."""
    if ctx.D > 0:
        nd = int(math.ceil(ctx.D / 0.0005))
        return np.linspace(-ctx.D, ctx.D, 2 * nd + 1)
    return np.zeros(1)


def _solve_seam(ctx: _Ctx, pin: Fraction, L: _Side, R: _Side, n_max: int | None,
                v_lo: int, v_hi: int | None, n_lo: int = 1) -> tuple[int, int, float]:
    """Left piece length n (timeline frames from p_in=pin, at least n_lo), right
    first frame v, delta (s), minimising both sides' costs."""
    pin_f = float(pin)
    n_hi = None if n_max is None else max(n_max, n_lo)
    ns = _feasible(_lattice(L.pref, pin_f, ctx.sq_s, L.lo - ctx.D, L.hi + ctx.D, 1), n_lo, n_hi,
                   (L.pref - pin_f) / ctx.sq_s)
    vs = _feasible(_lattice(R.pref, 0.0, ctx.fd_s, R.lo - ctx.D, R.hi + ctx.D, 1), v_lo,
                   None if v_hi is None else max(v_hi, v_lo), R.pref / ctx.fd_s)
    PL = pin_f + ns * ctx.sq_s
    PR = vs * ctx.fd_s
    ds = _deltas(ctx)
    cL = _side_cost(ctx, L, PL[:, None] + ds[None, :])          # (nL, nd)
    cR = _side_cost(ctx, R, PR[:, None] + ds[None, :])          # (nR, nd)
    order = np.where(PL[:, None] > PR[None, :] + 1e-9, 10 * _BIG, 0.0)  # (nL, nR)
    tot = cL[:, None, :] + cR[None, :, :] + order[:, :, None]
    i, j, k = np.unravel_index(int(np.argmin(tot)), tot.shape)
    n, v, d = int(ns[i]), int(vs[j]), float(ds[k])
    # sample-accurate refinement: the louder side lands on a quiet zero crossing
    if ctx.audio is not None and ctx.D > 0:
        tl, tr = PL[i] + d, PR[j] + d
        cl, cr = float(cL[i, k]), float(cR[j, k])
        side_t, side_p = (tl, PL[i]) if L.arr[ctx.m.idx(tl)] >= R.arr[ctx.m.idx(tr)] else (tr, PR[j])
        q = _quiet_point_local(ctx, side_t)
        d2 = q - side_p
        if abs(d2) <= ctx.D + 1e-12:
            nl = float(_side_cost(ctx, L, np.array([PL[i] + d2]))[0])
            nr = float(_side_cost(ctx, R, np.array([PR[j] + d2]))[0])
            if nl + nr <= cl + cr + 0.5 and nl < _BIG and nr < _BIG:
                d = float(d2)
    return n, v, d


def _quiet_point_local(ctx: _Ctx, t: float) -> float:
    """features.quiet_point on a slice around t (same answer, without touching
    the whole recording; the slice leaves room for its windows)."""
    sr, x = ctx.sr, ctx.audio
    c = int(round(t * sr))
    pad = int(round((ctx.prm.zc_radius_s + 0.01) * sr)) + 4
    k0 = max(0, c - pad)
    k1 = min(x.shape[0], c + pad)
    return k0 / sr + quiet_point(x[k0:k1], sr, t - k0 / sr, radius_s=ctx.prm.zc_radius_s)


def _solve_one(ctx: _Ctx, side: _Side, origin: float, step: float, k_lo: int, k_hi: int | None) -> int:
    """One outer edge (delta 0): the lattice point origin + k*step that costs least."""
    ks = _lattice(side.pref, origin, step, side.lo, side.hi, 1)
    ks = ks[ks >= k_lo]
    if k_hi is not None:
        ks = ks[ks <= k_hi]
    if ks.size == 0:
        return k_lo if k_hi is None else max(k_lo, min(k_lo, k_hi))
    c = _side_cost(ctx, side, origin + ks * step)
    return int(ks[int(np.argmin(c))])


# ---------------------------------------------------------------------------
# A pause asked for by hand (SeamAdjust.pause)
# ---------------------------------------------------------------------------
# It is the pause the cut leaves (Seam.pause), not a target for the automatic
# placement: the cut gets the pause nearest to it that both cut points on
# their frame grids allow (with the frames the same, every pause one frame
# apart), never on the far side of the pause it has without it and never more
# than half a frame past it. Which side gives or takes the frames is chosen
# by cost, as the automatic placement chooses. A pause side may use its whole
# room for it: from the decay after the speech and the pre-roll before it
# that every cut keeps (tail_min_s, lead_min_s: less than that clips the
# word where its detected edge is early), or a breath kept next to the speech,
# to the next breath or click that is removed, removed words, or the end of
# the clip. A cut next to a breath stays in its dip; a cut inside speech, one
# placed by hand in the editor and one next to a part without speech stay
# within the range the placement gives them. When that is not enough (no
# pause within half a frame of the asked one, or the pause got is as far as
# the cut goes that way and still short of it), the seam is flagged
# pause_limited and its evidence says which way and what stopped it on each
# side:
#   longer:  "breath", "click" (removed next to the quiet), "removed" (removed
#            words), "all" (the whole quiet up to the other words is kept),
#            "edge" (the start or end of the clip)
#   shorter: "words" (only the decay or pre-roll is left next to the words),
#            "kept" (at a breath kept next to the words)
#   either:  "tight" (a cut inside speech), "manual" (placed by hand in the
#            editor), "nonspeech" (next to a part without speech), "piece"
#            (the piece next to it would vanish)
_HAND_TOL = 2e-6  # s: pauses this close are the same pause
_HAND_SHORT = 1e-3  # s: at the end of what a cut allows, a pause short of the asked one by more is limited
_HAND_AT = 1e-3   # s: a side may always stay within this of where it is without the pause
_HAND_FRAMES = 40  # frames: the most a side moves from there in one go (beyond: placed anew for the pause)
_HAND_FIXED = {"free": "nonspeech", "pin": "manual", "tight": "tight"}


def _hand_contrib(ctx: _Ctx, bd: _Bd, T, piece: tuple[float, float], left: bool) -> np.ndarray:
    """One side's share of the pause at audio points T, measured exactly as the
    seam's pause is measured (_contrib_left / _contrib_right)."""
    m = ctx.m
    T = np.asarray(T, dtype=np.float64)
    side = bd.L if left else bd.R_
    if side is not None and side.mode == "free":
        if left:
            if not m.us.size:
                return np.maximum(0.0, T - piece[0])
            k = np.searchsorted(m.us, T, side="left") - 1
            e = np.minimum(m.ue[np.maximum(k, 0)], T)
            e = np.where((k < 0) | (e < piece[0]), piece[0], e)
            return np.maximum(0.0, T - e)
        if not m.us.size:
            return np.maximum(0.0, piece[1] - T)
        k = np.searchsorted(m.ue, T, side="right")
        s = np.maximum(m.us[np.minimum(k, m.us.size - 1)], T)
        s = np.where((k >= m.us.size) | (s > piece[1]), piece[1], s)
        return np.maximum(0.0, s - T)
    if left:
        return np.maximum(0.0, T - bd.eA) if bd.eA is not None else np.zeros(T.shape)
    return np.maximum(0.0, bd.sB - T) if bd.sB is not None else np.zeros(T.shape)


def _hand_side(side: _Side, at: float | None) -> _Side:
    """Where a pause asked for by hand may put one side of a seam (see above);
    with ``at`` (where it lies without that pause) it may always stay there and
    moving it is counted from there."""
    lo, hi = side.room if side.mode == "pause" and side.room is not None else (side.lo, side.hi)
    pref = side.pref
    if at is not None:
        lo, hi, pref = min(lo, at - _HAND_AT), max(hi, at + _HAND_AT), at
    return _Side(pref, lo, hi, side.mode, side.arr, side.guard, 0.0)


def _hand_pick(vals: np.ndarray, want: float, p0: float, half: float) -> float | None:
    """The pause to plan among those the seam can have: the nearest to the
    asked one, ties to the one nearer p0 (the pause without it); when none is
    within half a frame of it, the nearest one between p0 and it."""
    u = np.unique(np.round(vals, 6))
    near = u[np.abs(u - want) <= half + _HAND_TOL]
    if near.size:
        return float(min(near, key=lambda x: (abs(x - want), abs(x - p0))))
    way = 1.0 if want >= p0 else -1.0
    ok = u[((u - p0) * way >= -_HAND_TOL) & ((u - want) * way <= _HAND_TOL)]
    return float(ok[int(np.argmax(ok * way))]) if ok.size else None


def _hand_solve(ctx: _Ctx, cfg: _Bd, pin: Fraction, ns: np.ndarray, vs: np.ndarray, want: float, p0: float,
                pieces, at: tuple[float, float] | None) -> tuple[int, int, float, float, _Side, _Side, float] | None:
    """The frames (n, v, delta) and the pause of a seam placed as ``cfg`` whose
    pause is to be ``want``: of the points of the lattices ns × vs × deltas
    inside both sides' ranges, the cheapest of those that leave the pause
    _hand_pick takes. Also the two sides' ranges used and the pause furthest
    towards ``want`` among all. None: no such point."""
    L, R = _hand_side(cfg.L, None if at is None else at[0]), _hand_side(cfg.R_, None if at is None else at[1])
    if not ns.size or not vs.size:
        return None
    PL = np.array([float(pin + int(n) * ctx.sqF) for n in ns])
    PR = np.array([float(int(v) * ctx.fdF) for v in vs])
    ds = _deltas(ctx)
    TL, TR = PL[:, None] + ds[None, :], PR[:, None] + ds[None, :]
    cL, cR = _side_cost(ctx, L, TL), _side_cost(ctx, R, TR)
    gL = _hand_contrib(ctx, cfg, TL, pieces[0], True)
    gR = _hand_contrib(ctx, cfg, TR, pieces[1], False)
    pause = gL[:, None, :] + gR[None, :, :]
    ok = (cL < 0.5 * _BIG)[:, None, :] & (cR < 0.5 * _BIG)[None, :, :] & (PL[:, None] <= PR[None, :] + 1e-9)[:, :, None]
    if not ok.any():
        return None
    way = 1.0 if want >= p0 else -1.0
    ext = float(np.max(pause[ok] * way) * way)
    q = _hand_pick(pause[ok], want, p0, 0.5 * ctx.sq_s)
    if q is None:
        return None
    tot = np.where(ok & (np.abs(pause - q) <= _HAND_TOL), cL[:, None, :] + cR[None, :, :], np.inf)
    i, j, k = np.unravel_index(int(np.argmin(tot)), tot.shape)
    n, v, d = int(ns[i]), int(vs[j]), float(ds[k])
    # sample-accurate refinement as in _solve_seam, as long as the pause stays
    if ctx.audio is not None and ctx.D > 0:
        tl, tr = PL[i] + d, PR[j] + d
        side_t, side_p = (tl, PL[i]) if L.arr[ctx.m.idx(tl)] >= R.arr[ctx.m.idx(tr)] else (tr, PR[j])
        d2 = _quiet_point_local(ctx, side_t) - side_p
        if abs(d2) <= ctx.D + 1e-12:
            nl = float(_side_cost(ctx, L, np.array([PL[i] + d2]))[0])
            nr = float(_side_cost(ctx, R, np.array([PR[j] + d2]))[0])
            p2 = float(_hand_contrib(ctx, cfg, PL[i] + d2, pieces[0], True)
                       + _hand_contrib(ctx, cfg, PR[j] + d2, pieces[1], False))
            if nl + nr <= float(cL[i, k] + cR[j, k]) + 0.5 and max(nl, nr) < 0.5 * _BIG \
                    and abs(p2 - q) <= _HAND_TOL:
                d = float(d2)
    return n, v, d, float(pause[i, j, k]), L, R, ext


def _hand_limited(got: float, want: float, p0: float, ext: float, half: float) -> str | None:
    """Which way a pause asked for by hand is limited (None: it is not): when
    the pause got is not within half a frame of it, or is as far as the cut
    goes that way (ext) and still short of it."""
    way = 1.0 if want >= p0 else -1.0
    short = (want - got) * way
    if abs(got - want) > half + _HAND_TOL or (short > _HAND_SHORT and abs(got - ext) <= _HAND_TOL):
        return "longer" if want > got else "shorter"
    return None


def _hand_why(ctx: _Ctx, cfg: _Bd, way: str, n: int, v: int, d: float, pin: Fraction, bounds, L: _Side,
              R: _Side) -> dict:
    """What keeps each side of a seam from giving more pause that way (codes above)."""
    n_lo, n_hi, v_lo, v_hi = bounds
    longer = way == "longer"
    out = {}
    for left, side, rng in ((True, cfg.L, L), (False, cfg.R_, R)):
        out_ward = longer == left  # the left point moves later to lengthen, the right one earlier
        if left:
            k = n + (1 if out_ward else -1)
            t = float(pin + k * ctx.sqF) + d
            in_bounds = n_lo <= k <= n_hi
        else:
            k = v + (1 if out_ward else -1)
            t = float(k * ctx.fdF) + d
            in_bounds = k >= v_lo and (v_hi is None or k <= v_hi)
        if not in_bounds and rng.lo - ctx.D <= t <= rng.hi + ctx.D:
            out["left" if left else "right"] = "edge" if (left and longer and k > n_hi) else "piece"
        elif side.mode in _HAND_FIXED:
            out["left" if left else "right"] = _HAND_FIXED[side.mode]
        elif side.mode == "close":
            out["left" if left else "right"] = "breath" if longer else "words"
        else:
            out["left" if left else "right"] = side.why[1 if left == longer else 0] or ("edge" if longer else "words")
    return out


def _hand_pause(ctx: _Ctx, bd: _Bd, pin: Fraction, n_lo: int, n_hi: int, v_lo: int, v_hi: int | None,
                pieces) -> tuple[int, int, float, int]:
    """Frames (n, v, delta) of a seam whose pause was asked for by hand
    (bd.adj.pause), and the right piece's first frame in the plan without it.

    First the seam is solved as without it (bd.auto); from there the sides
    move by frames within their rooms (the placement stays as it is: the same
    breaths kept, the same room tone). Only when that leaves the pause limited
    (_hand_limited) is the seam placed for it from the start (bd as
    analysed with it as the target: another breath kept or dropped, room tone
    in place of a breath), and that placement is taken if it comes closer.
    The placement taken ends up in ``bd``, the outcome in ``bd.hand``."""
    A = bd.auto
    want = max(0.0, float(bd.adj.pause))
    half = 0.5 * ctx.sq_s
    bounds = (n_lo, n_hi, v_lo, v_hi)
    n0, v0, d0 = _solve_seam(ctx, pin, A.L, A.R_, n_hi, v_lo, v_hi, n_lo=n_lo)
    at = (float(pin + n0 * ctx.sqF) + d0, float(v0 * ctx.fdF) + d0)
    p0 = float(_hand_contrib(ctx, A, at[0], pieces[0], True) + _hand_contrib(ctx, A, at[1], pieces[1], False))
    n, v, d, got, cfg, ext = n0, v0, d0, p0, A, p0
    sides = (_hand_side(A.L, at[0]), _hand_side(A.R_, at[1]))
    if abs(want - p0) > _HAND_TOL:
        K = min(int(math.ceil(abs(want - p0) / ctx.sq_s)) + 2, _HAND_FRAMES)
        Kv = int(math.ceil(K * ctx.sq_s / ctx.fd_s)) + 1
        ns = np.arange(max(n_lo, n0 - K), min(n_hi, n0 + K) + 1)
        vs = np.arange(max(v_lo, v0 - Kv), (v0 + Kv if v_hi is None else min(v_hi, v0 + Kv)) + 1)
        r = _hand_solve(ctx, A, pin, ns, vs, want, p0, pieces, at)
        if r is not None:
            n, v, d, got = r[:4]
            sides, ext = r[4:6], r[6]
        if _hand_limited(got, want, p0, ext, half) and bd.L is not None and bd.R_ is not None:
            hL, hR = _hand_side(bd.L, None), _hand_side(bd.R_, None)
            pin_f = float(pin)
            ns = _lattice(hL.pref, pin_f, ctx.sq_s, hL.lo - ctx.D, hL.hi + ctx.D, 1)
            ns = ns[(ns >= n_lo) & (ns <= n_hi)]
            vs = _lattice(hR.pref, 0.0, ctx.fd_s, hR.lo - ctx.D, hR.hi + ctx.D, 1)
            vs = vs[(vs >= v_lo) & ((vs <= v_hi) if v_hi is not None else True)]
            r = _hand_solve(ctx, bd, pin, ns, vs, want, p0, pieces, None)
            way = 1.0 if want >= p0 else -1.0
            if r is not None and (r[3] - p0) * way >= -_HAND_TOL and (r[3] - want) * way <= half + _HAND_TOL \
                    and abs(r[3] - want) < abs(got - want) - _HAND_TOL:
                n, v, d, got = r[:4]
                sides, cfg, ext = r[4:6], bd, r[6]
    if abs(got - p0) <= _HAND_TOL:  # no other pause to be had: the cut exactly as without it
        n, v, d, got, cfg = n0, v0, d0, p0, A
    if cfg is A:  # the placement without the asked pause, moved by frames
        bd.L, bd.R_, bd.flags, bd.patch, bd.ev = A.L, A.R_, set(A.flags), A.patch, dict(A.ev)
    way = _hand_limited(got, want, p0, ext, half)
    bd.hand = {"asked": want, "automatic": round(p0, 6), "pause": round(got, 6), "limited": way,
               "placed": "as without it" if cfg is A else "for it"}
    if way:
        bd.hand["why"] = _hand_why(ctx, cfg, way, n, v, d, pin, bounds, *sides)
    bd.ev["pause_by_hand"] = bd.hand
    return n, v, d, v0


# ---------------------------------------------------------------------------
# Measurements on the result: crossfade room, pause, edges, score
# ---------------------------------------------------------------------------
def _room_after(m: _Map, t: float, limit: float) -> float:
    """Seconds of non-hard material from t forward (up to limit)."""
    i = m.idx(t)
    j = min(m.n, i + int(limit / m.hop) + 2)
    h = np.flatnonzero(m.hard[i:j])
    if h.size == 0:
        return limit
    return max(0.0, min(limit, m.edge(i + int(h[0])) - t))


def _room_before(m: _Map, t: float, limit: float) -> float:
    i = m.idx(t)
    j = max(0, i - int(limit / m.hop) - 2)
    h = np.flatnonzero(m.hard[j:i + 1])
    if h.size == 0:
        return limit
    return max(0.0, min(limit, t - m.edge(j + int(h[-1]) + 1)))


def _mean_db(v: np.ndarray) -> float:
    if v.size == 0:
        return -_INF
    return float(10.0 * np.log10(np.mean(np.power(10.0, v / 10.0)) + 1e-12))


def _edge_db(m: _Map, t0: float, t1: float) -> float:
    a, b = m.idx(t0), m.idx(t1)
    if b < a:
        a, b = b, a
    return _mean_db(m.ex[a:b + 1])


def _voice_level(m: _Map, spans: list[tuple[float, float]], prm: PlanParams) -> tuple[float, float] | None:
    """The voice's level (dB, as level_db) in the kept audio spans (source s,
    not overlapping) and how much speech it is measured on (s): the power mean
    of their speech frames, which the loud vowels decide (the decay at the end
    of a sentence and the attack at the start of the next hardly move it).
    None, no verdict, with less than level_min_speech_s of speech."""
    k, p = 0, 0.0
    for t0, t1 in spans:
        a, b = m.idx(t0), m.idx(t1) + 1
        if b > a:
            k += int(m.vn[b] - m.vn[a])
            p += float(m.vp[b] - m.vp[a])
    if k == 0 or k * m.hop < prm.level_min_speech_s - 1e-9:
        return None
    return _db_of(p / k), k * m.hop


def _edge_level(m: _Map, segs: list[Segment], speech_pieces: list[bool], k: int, u: float, head: bool,
                prm: PlanParams) -> tuple[float, float] | None:
    """The voice's level next to a clip's edge for a junction (_voice_level):
    over level_window_s of the clip's kept audio, counted from its speech
    nearest to the edge (u, in segs[k]) inwards, through as many of its kept
    pieces as that takes (what is heard before / after the join). Pieces
    without words add their length but not their sound."""
    left, spans = prm.level_window_s, []
    while 0 <= k < len(segs) and left > 1e-9:
        sg = segs[k]
        a, b = (u, min(sg.a_out, u + left)) if head else (max(sg.a_in, u - left), u)
        if b > a:
            if speech_pieces[k]:
                spans.append((a, b))
            left -= b - a
        k += 1 if head else -1
        if 0 <= k < len(segs):
            u = segs[k].a_in if head else segs[k].a_out
    return _voice_level(m, spans, prm)


def _seam_levels(ctx: _Ctx, bd: _Bd, left_in: float, right_out: float) -> tuple[tuple | None, tuple | None]:
    """The voice's level before and after a seam (_voice_level), each over
    level_window_s of the audio kept next to it, counted from the speech
    nearest to the seam and never beyond the other end of its piece (left_in:
    where the left piece's sound starts, right_out: where the right one's
    ends). A side without speech (a part without words) gives no verdict."""
    prm, m, w = ctx.prm, ctx.m, ctx.prm.level_window_s
    la = lb = None
    if bd.eA is not None and bd.L is not None and bd.L.mode != "free":
        la = _voice_level(m, [(max(left_in, bd.eA - w), bd.eA)], prm)
    if bd.sB is not None and bd.R_ is not None and bd.R_.mode != "free":
        lb = _voice_level(m, [(bd.sB, min(right_out, bd.sB + w))], prm)
    return la, lb


def _level_jump(la: tuple | None, lb: tuple | None, prm: PlanParams) -> float | None:
    """The part of the score a step in the voice's level leaves (None: no
    step to flag); la, lb: _voice_level before and after. Measured on little
    speech (a word or two) a side is one word's loudness: only a larger step
    counts there."""
    if la is None or lb is None:
        return None
    d = abs(la[0] - lb[0])
    sure = min(la[1], lb[1]) >= prm.level_sure_speech_s - 1e-9
    if d <= (prm.level_jump_db if sure else prm.level_jump_short_db):
        return None
    return max(0.6, 1.0 - (d - prm.level_jump_db) / 20.0)


def _inside_breath(m: _Map, t: float) -> bool:
    for b in m.breaths:
        if b.start + 1e-3 < t < b.end - 1e-3:
            return True
    return False


def _score(ctx: _Ctx, bd: _Bd, a_out: float, a_in: float, xf: float, pause: float,
           short_pieces: tuple[bool, bool], outer: tuple[float, float]) -> tuple[float, dict]:
    """The seam's score (its parts in the dict) and the flags that go with
    it; outer: where the left piece's sound starts and the right one's ends."""
    prm, m = ctx.prm, ctx.m
    comp: dict[str, float] = {}
    s = 1.0
    if bd.tightL or bd.tightR:
        comp["tight"] = prm.score_tight
        if "no_valley" in bd.flags:
            comp["no_valley"] = prm.score_no_valley
    # what the result contains around the join: the kept side (15 ms, but not
    # the kept speech itself: a cut close to a word is judged by the material
    # between the two) and the dropped material the crossfade reaches into
    worst = -_INF
    reach = xf / 2
    if bd.L is not None and bd.L.mode != "tight":
        t0 = a_out - 0.015
        if bd.L.mode in ("pause", "close") and bd.eA is not None:
            t0 = min(max(t0, bd.eA), a_out)
        worst = max(worst, _edge_db(m, t0, a_out), _edge_db(m, a_out, a_out + reach))
    if bd.R_ is not None and bd.R_.mode != "tight":
        t1 = a_in + 0.015
        if bd.R_.mode in ("pause", "close") and bd.sB is not None:
            t1 = max(min(t1, bd.sB - 1e-6), a_in)
        worst = max(worst, _edge_db(m, a_in, t1), _edge_db(m, a_in - reach, a_in))
    if worst > prm.quiet_db:
        comp["edge"] = 1.0 - min(0.7, (worst - prm.quiet_db) / prm.edge_penalty_db)
        if bd.L is not None and bd.L.mode == "free" or bd.R_ is not None and bd.R_.mode == "free":
            if worst > prm.quiet_db + 6.0:
                bd.flags.add("no_quiet")
    free = (bd.L is not None and bd.L.mode == "free") or (bd.R_ is not None and bd.R_.mode == "free")
    # (a pause next to a part without words is not judged, unless a breath the seam was told to
    # remove was cut off at the transition and left it short)
    cut_short = bd.cut_stuck and pause < prm.short_pause_frac * bd.target
    if bd.target > 0 and (not free or cut_short) and not (bd.tightL and bd.tightR):
        err = abs(pause - bd.target) - 1.5 * ctx.sq_s
        if err > 0:
            comp["pause"] = max(0.6, 1.0 - 0.5 * err / max(bd.target, 0.05))
        if pause < prm.short_pause_frac * bd.target:
            bd.flags.add("short_pause")
    if bd.kind == "seam":
        la, lb = _seam_levels(ctx, bd, *outer)
        bd.ev["level"] = {"before": la and la[0], "after": lb and lb[0],
                          "speech_s": [la and la[1], lb and lb[1]]}
        part = _level_jump(la, lb, prm)
        if part is not None:
            bd.flags.add("level_jump")
            comp["level_jump"] = part
    if any(short_pieces):
        bd.flags.add("choppy")
        comp["choppy"] = 0.85
    if "breath_kept" in bd.flags and bd.breaths == "remove":
        comp["breath_kept"] = 0.9
    if (bd.L is not None and _inside_breath(m, a_out)) or (bd.R_ is not None and _inside_breath(m, a_in)):
        bd.flags.add("breath_cut")
        comp["breath_cut"] = 0.4
    tol = 0.002
    clipped = False
    if bd.L is not None and bd.L.mode != "tight" and bd.eA is not None and not free and a_out < bd.eA - tol:
        clipped = True
    if bd.R_ is not None and bd.R_.mode != "tight" and bd.sB is not None and not free and a_in > bd.sB + tol:
        clipped = True
    if bd.L is not None and bd.L.mode in ("pin",) and m.speech[m.idx(a_out)]:
        clipped = True
    if bd.R_ is not None and bd.R_.mode in ("pin",) and m.speech[m.idx(a_in)]:
        clipped = True
    if clipped:
        bd.flags.add("clipped")
        comp["clipped"] = 0.3
    leak = False
    if bd.L is not None and bd.rS is not None and not bd.tightL and a_out + xf / 2 > bd.rS + tol:
        leak = True
    if bd.R_ is not None and bd.rE is not None and not bd.tightR and a_in - xf / 2 < bd.rE - tol:
        leak = True
    if leak:
        bd.flags.add("leak")
        comp["leak"] = 0.4
    if "no_quiet" in bd.flags:
        comp["no_quiet"] = 0.7
    for v in comp.values():
        s *= v
    return round(float(min(max(s, 0.0), 1.0)), 3), comp


def _xfade(ctx: _Ctx, bd: _Bd, a_out: float, a_in: float) -> float:
    prm, m = ctx.prm, ctx.m
    if bd.tightL or bd.tightR:
        return prm.xfade_tight_s
    cap = prm.xfade_room_s
    rooms = [_room_after(m, a_out, cap), _room_before(m, a_in, cap)]
    if bd.L is not None and bd.L.mode != "free":
        rooms.append(_room_before(m, a_out, cap))
    if bd.R_ is not None and bd.R_.mode != "free":
        rooms.append(_room_after(m, a_in, cap))
    if bd.rS is not None:
        rooms.append(max(0.0, bd.rS - a_out))
    if bd.rE is not None:
        rooms.append(max(0.0, a_in - bd.rE))
    if bd.L is not None and bd.L.mode in ("pause", "close") and bd.eA is not None:
        rooms.append(max(0.0, a_out - bd.eA))
    if bd.R_ is not None and bd.R_.mode in ("pause", "close") and bd.sB is not None:
        rooms.append(max(0.0, bd.sB - a_in))
    x = min(cap, 2.0 * min(rooms))
    return round(max(x, prm.xfade_min_s), 6)


def _contrib_left(ctx: _Ctx, bd: _Bd, a_out: float, piece: tuple[float, float]) -> float:
    if bd.L is not None and bd.L.mode == "free":
        e = _last_speech_end(ctx.m, a_out)
        e = piece[0] if e is None or e < piece[0] else e
        return max(0.0, a_out - e)
    return max(0.0, a_out - bd.eA) if bd.eA is not None else 0.0


def _contrib_right(ctx: _Ctx, bd: _Bd, a_in: float, piece: tuple[float, float]) -> float:
    if bd.R_ is not None and bd.R_.mode == "free":
        s = _first_speech_start(ctx.m, a_in)
        s = piece[1] if s is None or s > piece[1] else s
        return max(0.0, s - a_in)
    return max(0.0, bd.sB - a_in) if bd.sB is not None else 0.0


def _context_text(ctx: _Ctx, t: float, before: bool, k: int = 4, kept_only: bool = True) -> str | None:
    ws = ctx.all_words
    if not ws:
        return None
    if before:
        i = bisect_right(ctx.mids, t)
        sel = [j for j in range(i - 1, -1, -1) if not (kept_only and ctx.word_removed[j])][:k][::-1]
    else:
        i = bisect_left(ctx.mids, t)
        sel = [j for j in range(i, len(ws)) if not (kept_only and ctx.word_removed[j])][:k]
    txt = "".join(ws[j].text for j in sel).strip()
    return txt or None


# ---------------------------------------------------------------------------
# Plan one clip
# ---------------------------------------------------------------------------
@dataclass
class _EdgeInfo:
    """What a reel needs to join this clip to its neighbours."""

    t: float                 # the outer audio point (s): first a_in / last a_out
    speech: float | None     # nearest kept speech start (head) / end (tail), source s
    room: float              # usable non-speech material beyond the edge (s)
    level: tuple | None      # the voice's level next to the edge and its speech, s (_edge_level; None: no verdict)
    target: float            # this clip's sentence target
    gap: float = 0.0         # kept audio between that speech and the edge, s (its share of a junction's pause)
    # for a junction pause asked for by hand (_junction_frames):
    span: tuple[float, float] = (0.0, 0.0)  # source s the edge may move between (t included; _edge_span)
    why: tuple[str, str] = ("", "")         # what stops it at each end of span (the codes of _hand_why)
    frames: tuple = ()       # head: (v, v_min, v_cap, fd) for _head_move; tail: (n, n_max) of its last piece


@dataclass
class _ClipResult:
    plan: ClipPlan
    head: _EdgeInfo | None
    tail: _EdgeInfo | None
    used: set
    evidence: dict
    targets: dict


def _head_move(frames: tuple, right_frames: int, seq_fd: Fd) -> int:
    """A clip's first frame once a junction adjustment moved its start by
    right_frames timeline frames (frames: _EdgeInfo.frames of its head): on its
    own grid, never before its window nor into the last frame of its piece."""
    v0, v_min, v_cap, fd = frames
    fdF = Fraction(*fd)
    t = float(v0 * fdF + right_frames * Fraction(*seq_fd))
    return min(max(v_min, int(round(t / float(fdF)))), v_cap)


def _edge_span(ctx: _Ctx, bd: _Bd | None, seg: Segment, speech: float | None, tail: bool, lo_lim: float,
               hi_lim: float) -> dict:
    """``span`` and ``why`` of a clip edge (see _EdgeInfo). Outward the edge may
    move over the quiet beyond the speech as far as a pause side's room
    reaches (a cut next to a breath: its dip; any other side stays); inward
    down to the decay or pre-roll a junction keeps (tail_min_s / lead_min_s:
    its crossfade is long, and the words of another clip follow) or a breath
    kept next to the speech; never past [lo_lim, hi_lim], the window or media
    and one frame of its piece."""
    prm = ctx.prm
    t = seg.a_out if tail else seg.a_in
    side = None if bd is None else (bd.L if tail else bd.R_)
    k_out, k_in = (1, 0) if tail else (0, 1)
    if side is None:
        out_t, out_why = t, "edge"
    elif side.mode == "pause" and side.room is not None:
        out_t, out_why = side.room[k_out], side.why[k_out]
    elif side.mode == "close":
        out_t, out_why = (side.hi if tail else side.lo), "breath"
    else:
        out_t, out_why = t, _HAND_FIXED.get(side.mode, "edge")
    if tail and out_t >= hi_lim:
        out_t, out_why = hi_lim, "edge"
    if not tail and out_t <= lo_lim:
        out_t, out_why = lo_lim, "edge"
    if speech is not None and seg.a_in < speech < seg.a_out:
        in_t, in_why = (speech + prm.tail_min_s, "words") if tail else (speech - prm.lead_min_s, "words")
        if side is not None and side.mode == "pause" and side.room is not None and side.why[k_in] == "kept" \
                and (side.room[k_in] > in_t if tail else side.room[k_in] < in_t):
            in_t, in_why = side.room[k_in], "kept"
    else:
        in_t, in_why = (lo_lim, "piece") if tail else (hi_lim, "piece")
    if tail and in_t < lo_lim:
        in_t, in_why = lo_lim, "piece"
    if not tail and in_t > hi_lim:
        in_t, in_why = hi_lim, "piece"
    if tail:
        return {"span": (min(in_t, t), max(out_t, t)), "why": (in_why, out_why)}
    return {"span": (min(out_t, t), max(in_t, t)), "why": (out_why, in_why)}


def _hollow(bds: list[_Bd], j: int) -> bool:
    """Do the divisions on both sides of piece j leave it no speech: the kept
    speech it would start with (left boundary's sB) lies after the kept speech
    it would end with (right boundary's eA)?"""
    left = next((bd for bd in bds if bd.rp == j), None)
    right = next((bd for bd in bds if bd.lp == j), None)
    if left is None or right is None or left.sB is None or right.eA is None:
        return False
    return right.eA < left.sB - 1e-9


def _plan(project: Project, feats: Features, params: PlanParams, fd: Fd, seq_fd: Fd | None,
          n_frames: int | None, audio: np.ndarray | None, adjust: dict | None,
          head_adj: SeamAdjust | None = None, tail_adj: SeamAdjust | None = None,
          explain: bool = False) -> _ClipResult:
    seq_fd = tuple(seq_fd or fd)
    ctx = _Ctx(project, feats, params, fd, seq_fd, n_frames, audio, explain)
    prm, m = ctx.prm, ctx.m
    adjust = adjust or {}
    used: set = set()
    raw = [(max(s, ctx.lo), min(e, ctx.hi)) for s, e in project_kept(ctx.project)]
    raw = [(s, e) for s, e in raw if e - s > 1e-9]
    targets, tinfo = _targets(ctx)
    empty = ClipPlan(ctx.clip_id, ctx.fd, ctx.seq_fd, [], [],
                     {"kinds": {k: 0 for k in P.SEAM_KINDS}, "n_review": 0, "removed_s": round(ctx.hi - ctx.lo, 4),
                      "output_s": 0.0, "input_s": round(ctx.hi - ctx.lo, 4), "targets": tinfo, "flags": {},
                      "dropped_pieces": 0, "unused_adjust": []})
    if not raw:
        return _ClipResult(empty, None, None, used, {}, targets)
    # drop short kept pieces without speech (they become part of one cut). The
    # first and last piece count too: an automatic silence cut leaves its
    # padding at the clip's start and end, a few frames of picture before the
    # jump to the first word (or after the last one).
    sp = [ctx.piece_has_speech(s, e) for s, e in raw]
    for _ in range(len(raw) + 1):
        drop = [(not sp[i]) and (e - s) < prm.merge_nonspeech_max_s
                and not ctx.pinned(s) and not ctx.pinned(e) for i, (s, e) in enumerate(raw)]
        if len(raw) == 1 or all(drop):
            drop = [False] * len(raw)
        kept_i = [i for i, d in enumerate(drop) if not d]
        pieces = [raw[i] for i in kept_i]
        speech_pieces = [sp[i] for i in kept_i]
        # boundaries (only the last pass's seams count as using an adjustment)
        bds: list[_Bd] = []
        used = set()
        if pieces[0][0] > ctx.lo + prm.manual_tol_s:
            bds.append(_Bd("head", ctx.lo, pieces[0][0], None, 0, adj=head_adj))
        for j in range(len(pieces) - 1):
            a, b = pieces[j][1], pieces[j + 1][0]
            key = P.cut_key(ctx.clip_id, a, b)
            adj = adjust.get(key)
            if adj is not None:
                used.add(key)
            bds.append(_Bd("seam", a, b, j, j + 1, key=key, adj=adj))
        if pieces[-1][1] < ctx.hi - prm.manual_tol_s:
            bds.append(_Bd("tail", pieces[-1][1], ctx.hi, len(pieces) - 1, None, adj=tail_adj))
        for bd in bds:
            _analyse(ctx, bd, pieces, targets, speech_pieces)
            if bd.kind == "seam" and bd.adj is not None and bd.adj.pause is not None:
                # a pause asked for by hand starts from the seam as it is without it
                bd.auto = _Bd(bd.kind, bd.a, bd.b, bd.lp, bd.rp, key=bd.key, adj=replace(bd.adj, pause=None))
                _analyse(ctx, bd.auto, pieces, targets, speech_pieces)
        # a piece whose speech all belongs to what is cut on either side (the
        # kept speech would end before it starts) holds nothing to keep
        hollow = [j for j in range(len(pieces)) if speech_pieces[j] and _hollow(bds, j)]
        if not hollow:
            break
        for j in hollow:
            sp[kept_i[j]] = False

    # ---- frames, left to right ----
    seams_bd = [bd for bd in bds if bd.kind == "seam"]
    head_bd = bds[0] if bds and bds[0].kind == "head" else None
    tail_bd = bds[-1] if bds and bds[-1].kind == "tail" else None
    fdF, sqF = ctx.fdF, ctx.sqF
    v_min = int(math.ceil(ctx.lo / ctx.fd_s - 1e-9))
    media_frames = ctx.n_frames
    hi_lim = ctx.hi

    def p_out_max_n(v: int) -> int:
        """Largest n keeping p_out inside the window and the media."""
        return int(math.floor((Fraction(hi_lim).limit_denominator(10 ** 9) - v * fdF) / sqF + Fraction(1, 10 ** 9)))

    # planned end of each piece (for clamps): the next seam's left preference
    # (as without a pause asked for by hand: that pause changes no other cut)
    planned_end = []
    for j in range(len(pieces)):
        if j < len(seams_bd):
            sb = seams_bd[j].auto or seams_bd[j]
            planned_end.append(sb.L.pref if sb.L else pieces[j][1])
        elif tail_bd is not None and tail_bd.L is not None:
            planned_end.append(tail_bd.L.pref)
        else:
            planned_end.append(hi_lim)
    # head
    if head_bd is not None and head_bd.R_ is not None:
        side = head_bd.R_
        side = replace(side, lo=max(side.lo, ctx.lo), hi=max(min(side.hi, planned_end[0] - ctx.sq_s), ctx.lo))
        v0 = _solve_one(ctx, side, 0.0, ctx.fd_s, v_min, None)
    else:
        v0 = v_min
    v_cap = max(v_min, int(math.floor((planned_end[0] - ctx.sq_s) / ctx.fd_s + 1e-9)))
    head_frames = (v0, v_min, v_cap, ctx.fd)
    v_first = v0
    if head_adj is not None and head_adj.right_frames:  # a junction adjustment moves the clip's start
        v0 = _head_move(head_frames, head_adj.right_frames, ctx.seq_fd)
    segs: list[Segment] = []
    seams: list[Seam] = []
    evidence: dict = {}
    v_cur = v0
    # Where the piece starting at v_cur starts without the changes made by hand
    # at the cut before it. On the clip's own grid (the timeline's frame rate)
    # a cut's frames lie on the same lattice whatever its piece's start, so it
    # is solved from there: a change at one cut leaves the next cut exactly as
    # it was, to the last bit of its sub-frame offset.
    v_ref = v_first
    same_grid = fdF == sqF
    deltas: list[float] = []
    ns: list[int] = []
    vins: list[int] = [v0]
    for j, bd in enumerate(seams_bd):
        vr = v_ref if same_grid else v_cur
        pin = vr * fdF
        n_max = p_out_max_n(vr)
        n_lo = 1 + v_cur - vr
        v_hi = int(math.floor((min(planned_end[j + 1], hi_lim) - ctx.sq_s) / ctx.fd_s + 1e-9))
        v_hi = max(v_hi, v_cur + 1)
        if bd.auto is not None:
            n, v, d, v_auto = _hand_pause(ctx, bd, pin, n_lo, max(n_max, n_lo), v_cur + 1, v_hi,
                                          (pieces[j], pieces[j + 1]))
        else:
            n, v, d = _solve_seam(ctx, pin, bd.L, bd.R_, n_max, v_cur + 1, v_hi, n_lo=n_lo)
            v_auto = v
        n += vr - v_cur
        pin = v_cur * fdF
        n_max = p_out_max_n(v_cur)
        orig = (n, v)
        adj = bd.adj
        if adj is not None and adj.left_frames:
            n = n + int(adj.left_frames)
        if adj is not None and adj.right_frames:
            t = float(v * fdF + int(adj.right_frames) * sqF)
            v = int(math.floor(t / ctx.fd_s + 0.5))
        if adj is not None and (adj.left_frames or adj.right_frames):
            # clamps: pieces stay non-empty, inside the window/media, and never overlap
            n = max(1, min(n, n_max))
            v = max(v, v_min)
            v = min(v, v_hi)
            if pin + n * sqF > v * fdF:
                if adj.right_frames and not adj.left_frames:
                    v = int(math.ceil((pin + n * sqF) / fdF))
                    if v > v_hi:
                        v = v_hi
                        n = max(1, int(math.floor((v * fdF - pin) / sqF)))
                else:
                    n = max(1, int(math.floor((v * fdF - pin) / sqF)))
                    if pin + n * sqF > v * fdF:
                        v = int(math.ceil((pin + n * sqF) / fdF))
            bd.ev["adjust_clamped"] = (n - orig[0] != (adj.left_frames or 0)) or (
                v != orig[1] and adj.right_frames == 0)
        ns.append(n)
        deltas.append(d)
        vins.append(v)
        v_cur, v_ref = v, v_auto
    # tail
    vr = v_ref if same_grid else v_cur
    n_lo = 1 + v_cur - vr
    pin = vr * fdF
    n_max = p_out_max_n(vr)
    if tail_bd is not None and tail_bd.L is not None:
        side = tail_bd.L
        side = replace(side, hi=min(side.hi, hi_lim), lo=min(side.lo, hi_lim))
        n_last = _solve_one(ctx, side, float(pin), ctx.sq_s, n_lo, max(n_lo, n_max))
    else:
        n_last = max(n_lo, n_max)
    n_last += vr - v_cur
    n_max = p_out_max_n(v_cur)
    tail_frames = (n_last, max(1, n_max))
    if tail_adj is not None and tail_adj.left_frames:  # a junction adjustment moves the clip's end
        n_last = max(1, min(n_last + int(tail_adj.left_frames), max(1, n_max)))
    ns.append(n_last)

    # ---- segments ----
    for j in range(len(pieces)):
        seg = Segment(ctx.clip_id, vins[j], ns[j], 0.0, 0.0, float(pieces[j][0]), float(pieces[j][1]))
        seg.a_in = P.p_in(seg, ctx.fd)
        seg.a_out = P.p_out(seg, ctx.fd, ctx.seq_fd)
        segs.append(seg)
    for j, d in enumerate(deltas):
        segs[j].a_out = P.p_out(segs[j], ctx.fd, ctx.seq_fd) + d
        segs[j + 1].a_in = P.p_in(segs[j + 1], ctx.fd) + d

    # ---- seams: crossfade, pause, flags, score ----
    for j, bd in enumerate(seams_bd):
        L, R = segs[j], segs[j + 1]
        a_out, a_in = L.a_out, R.a_in
        xf = _xfade(ctx, bd, a_out, a_in)
        pause = _contrib_left(ctx, bd, a_out, pieces[j]) + _contrib_right(ctx, bd, a_in, pieces[j + 1])
        if bd.adj is not None and not bd.adj.is_empty():
            bd.flags.add("adjusted")
        if bd.hand is not None and bd.hand["limited"]:
            bd.flags.add("pause_limited")
        # room tone where it is heard (a cut moved by hand can leave a patch in the removed part)
        patches = [replace(q, pieces=[list(pc) for pc in q.pieces]) for q in bd.patch
                   if L.a_in <= q.start and q.end <= R.a_out
                   and (q.start < a_out + 0.5 * xf or q.end > a_in - 0.5 * xf)]
        if patches:
            bd.flags.add("room_tone")
        short = (L.n * ctx.sq_s < prm.choppy_s and speech_pieces[j],
                 R.n * ctx.sq_s < prm.choppy_s and speech_pieces[j + 1])
        score, comp = _score(ctx, bd, a_out, a_in, xf, pause, short, (L.a_in, R.a_out))
        kind = "tight" if (bd.tightL or bd.tightR) else "pause"
        rem_txt = "".join(w.text for w in bd.R).strip() or None
        if rem_txt and len(rem_txt) > 80:
            rem_txt = rem_txt[:77] + "…"
        seam = Seam(left=j, kind=kind, delta=round(deltas[j], 9), xfade=xf, pause=round(pause, 4),
                    target_pause=round(bd.target, 4), score=score, flags=sorted(bd.flags),
                    removed_s=round(max(0.0, a_in - a_out), 4),
                    left_text=_context_text(ctx, a_out, True), right_text=_context_text(ctx, a_in, False),
                    removed_text=rem_txt, key=bd.key, patches=patches)
        seams.append(seam)
        if explain:
            evidence[bd.key] = _evidence(ctx, bd, seam, L, R, comp)

    # ---- clip edges for a reel ----
    head = tail = None
    if segs:
        first, last = segs[0], segs[-1]
        # the kept speech nearest each clip edge (possibly in an inner piece:
        # the outer pieces can be room tone only) and the kept audio before/after it
        # (and the voice's level next to it: _edge_level)
        s0, gap_h, lv_h = None, 0.0, None
        for k, sg in enumerate(segs):
            u = _first_speech_start(m, sg.a_in)
            if u is not None and u < sg.a_out:
                s0, gap_h = u, (u - sg.a_in) + sum(x.a_out - x.a_in for x in segs[:k])
                lv_h = _edge_level(m, segs, speech_pieces, k, u, True, prm)
                break
        e1, gap_t, lv_t = None, 0.0, None
        for k in range(len(segs) - 1, -1, -1):
            sg = segs[k]
            u = _last_speech_end(m, sg.a_out)
            if u is not None and u > sg.a_in:
                e1, gap_t = u, (sg.a_out - u) + sum(x.a_out - x.a_in for x in segs[k + 1:])
                lv_t = _edge_level(m, segs, speech_pieces, k, u, False, prm)
                break
        room_h = _room_before(m, first.a_in, prm.xfade_junction_s)
        if head_bd is None:  # nothing before the window start belongs to this clip
            room_h = min(room_h, max(0.0, first.a_in - ctx.lo)) if ctx.lo > 0 else 0.0
        room_t = _room_after(m, last.a_out, prm.xfade_junction_s)
        room_t = min(room_t, max(0.0, min(ctx.media_end, feats.duration) - last.a_out))
        if tail_bd is None:
            room_t = min(room_t, max(0.0, ctx.hi - last.a_out)) if ctx.hi < min(ctx.media_end, feats.duration) \
                else 0.0
        if head_bd is not None and head_bd.rE is not None:
            room_h = min(room_h, max(0.0, first.a_in - head_bd.rE))
        if tail_bd is not None and tail_bd.rS is not None:
            room_t = min(room_t, max(0.0, tail_bd.rS - last.a_out))
        head = _EdgeInfo(first.a_in, s0, room_h, lv_h, targets["sentence"], gap_h, frames=head_frames,
                         **_edge_span(ctx, head_bd, first, s0, False, v_min * ctx.fd_s, v_cap * ctx.fd_s))
        tail = _EdgeInfo(last.a_out, e1, room_t, lv_t, targets["sentence"], gap_t, frames=tail_frames,
                         **_edge_span(ctx, tail_bd, last, e1, True, last.a_out - (last.n - 1) * ctx.sq_s,
                                      last.a_out + (tail_frames[1] - last.n) * ctx.sq_s))
    stats = _stats(ctx, segs, seams, len(raw) - len(pieces), tinfo)
    limits = {bd.key: _limit(bd.hand) for bd in seams_bd if bd.hand is not None and bd.hand["limited"]}
    if limits:
        stats["pause_limits"] = limits
    plan = ClipPlan(ctx.clip_id, ctx.fd, ctx.seq_fd, segs, seams, stats)
    if explain:
        evidence["_clip"] = {"pieces": pieces, "dropped": [list(p) for p, d in zip(raw, drop) if d],
                             "head": head_bd.ev if head_bd else None, "tail": tail_bd.ev if tail_bd else None}
    return _ClipResult(plan, head, tail, used, evidence, targets)


def _limit(hand: dict) -> dict:
    """A pause asked for by hand that the cut could not get, for the plan's
    statistics (``stats["pause_limits"]`` by seam key): which way it is
    limited, the pause it got instead (the limit that way), the pause asked
    for and what stopped each side (the codes of _hand_why)."""
    return {"way": hand["limited"], "pause": round(hand["pause"], 4), "asked": round(hand["asked"], 4),
            "why": dict(hand.get("why") or {})}


def _stats(ctx: _Ctx, segs: list[Segment], seams: list[Seam], dropped: int, tinfo: dict) -> dict:
    kinds = {k: 0 for k in P.SEAM_KINDS}
    flags: dict[str, int] = {}
    for s in seams:
        kinds[s.kind] = kinds.get(s.kind, 0) + 1
        for fl in s.flags:
            flags[fl] = flags.get(fl, 0) + 1
    out_s = sum(s.n for s in segs) * ctx.sq_s
    inp = ctx.hi - ctx.lo
    return {"kinds": kinds, "n_review": sum(1 for s in seams if s.score < ctx.prm.review_below),
            "removed_s": round(inp - out_s, 4), "output_s": round(out_s, 4), "input_s": round(inp, 4),
            "targets": tinfo, "flags": flags, "dropped_pieces": dropped, "unused_adjust": []}


def _r(x):
    if x is None:
        return None
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    return x


def _evidence(ctx: _Ctx, bd: _Bd, seam: Seam, L: Segment, R: Segment, comp: dict) -> dict:
    m = ctx.m
    t0 = (bd.eA if bd.eA is not None else bd.a) - 1.0
    t1 = (bd.sB if bd.sB is not None else bd.b) + 1.0
    k0, k1 = int(np.searchsorted(m.ue, t0)), int(np.searchsorted(m.us, t1))
    ev = dict(bd.ev)
    ev.update(
        key=bd.key, kind=seam.kind, flags=seam.flags, score=seam.score, score_parts=comp,
        units=[[float(m.us[k]), float(m.ue[k])] for k in range(k0, k1)],
        breaths=[[b.start, b.end, b.confidence] for b in m.breaths if b.end > t0 and b.start < t1],
        obstacles=[list(o) for o in m.obs if o[1] > t0 and o[0] < t1],
        target=bd.target, cls=bd.cls, breath_mode=bd.breaths,
        sides={"left": None if bd.L is None else {"mode": bd.L.mode, "pref": bd.L.pref, "lo": bd.L.lo, "hi": bd.L.hi},
               "right": None if bd.R_ is None else {"mode": bd.R_.mode, "pref": bd.R_.pref, "lo": bd.R_.lo,
                                                    "hi": bd.R_.hi}},
        chosen={"a_out": L.a_out, "a_in": R.a_in, "p_out": P.p_out(L, ctx.fd, ctx.seq_fd), "p_in": P.p_in(R, ctx.fd),
                "delta": seam.delta, "xfade": seam.xfade, "pause": seam.pause,
                "patches": [[p.start, p.end, p.tone, p.fade_in, p.fade_out] + ([p.pieces] if p.pieces else [])
                            for p in seam.patches],
                "edge_db": {"out_kept": _edge_db(m, L.a_out - 0.015, L.a_out),
                            "out_dropped": _edge_db(m, L.a_out, L.a_out + 0.03),
                            "in_kept": _edge_db(m, R.a_in, R.a_in + 0.015),
                            "in_dropped": _edge_db(m, R.a_in - 0.03, R.a_in)}},
    )
    return _r(ev)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
@dataclass
class ClipInput:
    """One clip of a reel (``seq_fd`` of the reel = the first clip's ``fd``)."""

    project: Project
    feats: Features
    fd: Fd
    n_frames: int | None = None
    audio: np.ndarray | None = None


def plan_clip(project: Project, feats: Features, params: PlanParams, *, fd: Fd, seq_fd: Fd | None = None,
              n_frames: int | None = None, audio: np.ndarray | None = None,
              adjust: dict[str, SeamAdjust] | None = None) -> ClipPlan:
    """Edit plan of one clip on its own. ``fd``: the clip's frame duration
    (num, den) seconds; ``seq_fd``: the timeline's (default ``fd``);
    ``n_frames``: video frames in the source (default: from the duration);
    ``audio``: the samples ``feats`` were computed from (enables zero-crossing
    refinement); ``adjust``: user changes by ``Seam.key``."""
    res = _plan(project, feats, params, fd, seq_fd, n_frames, audio, adjust)
    res.plan.stats["unused_adjust"] = sorted(set(adjust or {}) - res.used)
    return res.plan


def plan_reel(clips: list[ClipInput], params: PlanParams, *,
              adjust: dict[str, SeamAdjust] | None = None) -> EditPlan:
    """Plan every clip (timeline grid = the first clip's) and join them with
    ``junction`` seams (delta 0, pause from the sentence targets, a longer
    crossfade where material allows)."""
    adjust = adjust or {}
    if not clips:
        return EditPlan([], [], {}, (1, 30), params, {
            "kinds": {k: 0 for k in P.SEAM_KINDS}, "n_review": 0, "removed_s": 0.0, "output_s": 0.0,
            "input_s": 0.0, "flags": {}, "clips": {}, "unused_adjust": sorted(adjust)})
    seq_fd = tuple(clips[0].fd)
    used: set = set()
    ids = [c.project.id for c in clips]
    # junction adjustments reach the clip edges they move; a pause asked for
    # by hand is not planned into the clips (below)
    head_adj: dict[int, SeamAdjust] = {}
    tail_adj: dict[int, SeamAdjust] = {}
    for i in range(len(clips) - 1):
        k = P.junction_key(ids[i], ids[i + 1])
        if k in adjust:
            ad = adjust[k]
            hand = ad.pause is not None
            tail_adj[i] = SeamAdjust(left_frames=0 if hand else ad.left_frames, breaths=ad.breaths)
            head_adj[i + 1] = SeamAdjust(right_frames=0 if hand else ad.right_frames, breaths=ad.breaths)
    results: list[_ClipResult] = []
    for i, c in enumerate(clips):
        r = _plan(c.project, c.feats, params, c.fd, seq_fd, c.n_frames, c.audio, adjust,
                  head_adj=head_adj.get(i), tail_adj=tail_adj.get(i))
        used |= r.used
        results.append(r)
    # A junction pause asked for by hand: the two clip edges, as planned
    # without it, move by whole frames until the pause is the asked one (left
    # to right, so that each clip is measured as the junction before it left it),
    # then the frames asked for move them further.
    sq_s = P.frame_s(seq_fd)
    hands: dict[int, dict] = {}
    for i in range(len(clips) - 1):
        ad = adjust.get(P.junction_key(ids[i], ids[i + 1]))
        if ad is None or ad.pause is None:
            continue
        kL, rf, hands[i] = _junction_frames(results[i].tail, results[i + 1].head, max(0.0, float(ad.pause)),
                                            params, seq_fd)
        tail_adj[i] = SeamAdjust(left_frames=ad.left_frames + kL, breaths=ad.breaths)
        head_adj[i + 1] = SeamAdjust(right_frames=ad.right_frames + rf, breaths=ad.breaths)
        for j in (i, i + 1):
            c = clips[j]
            results[j] = _plan(c.project, c.feats, params, c.fd, seq_fd, c.n_frames, c.audio, adjust,
                               head_adj=head_adj.get(j), tail_adj=tail_adj.get(j))
    segs: list[Segment] = []
    seams: list[Seam] = []
    fds: dict[str, Fd] = {}
    limits: dict[str, dict] = {}
    prev: tuple[int, _ClipResult, str] | None = None
    for i, r in enumerate(results):
        fds[r.plan.clip_id] = tuple(r.plan.fd)
        limits.update(r.plan.stats.get("pause_limits", {}))
        if not r.plan.segments:
            continue
        off = len(segs)
        if prev is not None:
            pi, pr, pid = prev
            key = P.junction_key(pid, r.plan.clip_id)
            ad = adjust.get(key)
            if ad is not None:
                used.add(key)
            hand = hands.get(pi) if pi == i - 1 else None
            seams.append(_junction(pr, r, off - 1, key, ad, params, sq_s, hand))
            if hand is not None and hand["limited"]:
                limits[key] = _limit(hand)
        segs += r.plan.segments
        for s in r.plan.seams:
            seams.append(replace(s, left=s.left + off))
        prev = (i, r, r.plan.clip_id)
    kinds = {k: 0 for k in P.SEAM_KINDS}
    flags: dict[str, int] = {}
    for s in seams:
        kinds[s.kind] += 1
        for fl in s.flags:
            flags[fl] = flags.get(fl, 0) + 1
    out_s = sum(s.n for s in segs) * sq_s
    inp = sum(r.plan.stats.get("input_s", 0.0) for r in results)
    stats = {"kinds": kinds, "n_review": sum(1 for s in seams if s.score < params.review_below),
             "removed_s": round(inp - out_s, 4), "output_s": round(out_s, 4), "input_s": round(inp, 4),
             "flags": flags, "clips": {r.plan.clip_id: r.plan.stats for r in results},
             "unused_adjust": sorted(set(adjust) - used)}
    if limits:
        stats["pause_limits"] = limits
    return EditPlan(segs, seams, fds, seq_fd, params, stats)


def _junction_pause(ta: _EdgeInfo | None, hb: _EdgeInfo | None) -> float:
    """A junction's pause: the kept audio between the last speech of one clip
    and the first of the next."""
    pause = 0.0
    if ta is not None and ta.speech is not None:
        pause += max(0.0, ta.gap)
    if hb is not None and hb.speech is not None:
        pause += max(0.0, hb.gap)
    return pause


def _junction_frames(ta: _EdgeInfo | None, hb: _EdgeInfo | None, want: float, prm: PlanParams,
                     seq_fd: Fd) -> tuple[int, int, dict]:
    """Timeline frames to move the end of the left clip by (left_frames) and
    the start of the right one (right_frames) for a junction pause asked for by
    hand, and the outcome as _hand_pause records it for a seam.

    Each edge moves within its span (_EdgeInfo), so the pause takes every value
    their frames allow there; the one taken is the nearest to the asked pause
    (_hand_pick). Of the moves that give it, one that leaves the start of a
    clip of another frame rate than the timeline's where it is (moving it
    moves the frame lattice of its first piece, and with it the cut after that
    piece by under a frame), then the one that splits the change closest to
    tail_share, then the smallest."""
    sq = P.frame_s(seq_fd)
    p0 = _junction_pause(ta, hb)
    K = min(int(math.ceil(abs(want - p0) / sq)) + 2, _HAND_FRAMES * 4)
    left = [(0, 0.0)]
    if ta is not None and ta.speech is not None and ta.frames:
        n, n_max = ta.frames
        left = [(k, k * sq) for k in range(-K, K + 1)
                if k == 0 or (1 <= n + k <= n_max and ta.span[0] - 1e-6 <= ta.t + k * sq <= ta.span[1] + 1e-6)]
    right = [(0, 0.0)]
    other_grid = False
    if hb is not None and hb.speech is not None and hb.frames:
        fd = hb.frames[3]
        other_grid = Fraction(*fd) != Fraction(*seq_fd)
        seen: dict[int, int] = {hb.frames[0]: 0}
        for rf in sorted(range(-K, K + 1), key=abs):
            v = _head_move(hb.frames, rf, seq_fd)
            if v not in seen and hb.span[0] - 1e-6 <= P.frames_s(v, fd) <= hb.span[1] + 1e-6:
                seen[v] = rf
        right = [(rf, hb.t - P.frames_s(v, fd)) for v, rf in seen.items()]
    dL = np.array([x[1] for x in left])
    dR = np.array([x[1] for x in right])
    tot = p0 + dL[:, None] + dR[None, :]
    q = _hand_pick(tot.ravel(), want, p0, 0.5 * sq)
    if q is None:
        q = p0
    ch = q - p0
    i0, j0 = left.index((0, 0.0)), right.index((0, 0.0))
    best = min(((other_grid and right[j][0] != 0, abs(dL[i] - prm.tail_share * ch),
                 abs(left[i][0]) + abs(right[j][0]), i, j)
                for i in range(len(left)) for j in range(len(right)) if abs(tot[i, j] - q) <= _HAND_TOL),
               default=(None, None, None, i0, j0))
    i, j = best[3], best[4]
    got = float(tot[i, j])
    way = 1.0 if want >= p0 else -1.0
    limited = _hand_limited(got, want, p0, float(np.max(tot * way) * way), 0.5 * sq)
    hand = {"asked": want, "automatic": round(p0, 6), "pause": round(got, 6), "limited": limited,
            "placed": "as without it"}
    if limited:
        longer = limited == "longer"
        hand["why"] = {"left": ta.why[1 if longer else 0] if ta is not None and ta.speech is not None
                       else "nonspeech",
                       "right": hb.why[0 if longer else 1] if hb is not None and hb.speech is not None
                       else "nonspeech"}
    return left[i][0], right[j][0], hand


def _junction(a: _ClipResult, b: _ClipResult, left: int, key: str, ad: SeamAdjust | None,
              prm: PlanParams, sq_s: float, hand: dict | None = None) -> Seam:
    """The seam between two clips; ``hand``: the outcome of a pause asked for by
    hand there (_junction_frames)."""
    ta, hb = a.tail, b.head
    flags = []
    pause = _junction_pause(ta, hb)
    if hand is not None and hand["limited"]:
        flags.append("pause_limited")
    target = ad.pause if (ad is not None and ad.pause is not None) else \
        prm.tail_share * (ta.target if ta else 0.0) + (1 - prm.tail_share) * (hb.target if hb else 0.0)
    xf = min(prm.xfade_junction_s, 2 * (ta.room if ta else 0.0), 2 * (hb.room if hb else 0.0))
    comp = 1.0
    part = _level_jump(ta.level if ta else None, hb.level if hb else None, prm)
    if part is not None:
        flags.append("level_jump")
        comp *= part
    if ta and hb and ta.speech is not None and hb.speech is not None:
        err = abs(pause - target) - 1.5 * sq_s
        if err > 0:
            comp *= max(0.6, 1.0 - 0.5 * err / max(target, 0.05))
        if pause < prm.short_pause_frac * target:
            flags.append("short_pause")
    if xf < prm.xfade_min_s:
        flags.append("no_material")
        comp *= 0.9
    if ad is not None and not ad.is_empty():
        flags.append("adjusted")
    return Seam(left=left, kind="junction", delta=0.0, xfade=round(max(xf, 0.0), 6), pause=round(pause, 4),
                target_pause=round(target, 4), score=round(comp, 3), flags=sorted(flags), removed_s=0.0,
                left_text=None, right_text=None, removed_text=None, key=key)


def explain_seam(project: Project, feats: Features, params: PlanParams, seam: str | int, *, fd: Fd,
                 seq_fd: Fd | None = None, n_frames: int | None = None, audio: np.ndarray | None = None,
                 adjust: dict[str, SeamAdjust] | None = None) -> dict:
    """The evidence behind one seam of ``plan_clip`` (by key or index): hints,
    speech units, breaths and other obstacles nearby, the zones, the rooms
    (stages) considered, the target, each side's preferred point and allowed
    range, the chosen points, crossfade, edge levels and the score's parts."""
    res = _plan(project, feats, params, fd, seq_fd, n_frames, audio, adjust, explain=True)
    seams = res.plan.seams
    if isinstance(seam, int):
        key = seams[seam].key
    else:
        key = seam
    if key not in res.evidence:
        raise KeyError(f"no seam {seam!r} in this plan")
    out = dict(res.evidence[key])
    out["clip"] = res.evidence.get("_clip")
    out["targets"] = res.plan.stats.get("targets")
    return out


def plan_targets(project: Project, feats: Features, params: PlanParams) -> dict:
    """The clip's pause targets (seconds by class) and where they came from."""
    ctx = _Ctx(project, feats, params, (1, 30), (1, 30), None, None)
    return _targets(ctx)[1]
