"""Is a long stretch without speech dead air, or does it have sound in it?

Dead air is a stretch where nothing happens: room tone, hiss, hum, the odd
cough, creak or click. It is cut like a pause. A stretch with sound in it
(music, laughter, a demo, typing: anything clearly louder than the room for a
good part of it) is b-roll and handled like before.

Everything is measured against the clip's own sound (`engine.features`), so
neither the recording level nor the room matters:

* a frame has sound when, median-smoothed over 25 ms, it lies at least
  SOUND_ABOVE_FLOOR_DB over the clip's local noise floor (in the speech band or
  above 2.5 kHz, whichever is more) and no more than SOUND_BELOW_SPEECH_DB under
  the clip's speech level. Frames inside a detected breath do not count;
* the stretch, minus EDGE_S at each end (speech fading out, a breath before the
  next word), is cut into BLOCK_S blocks. A block has sound when BLOCK_SOUND_S
  of it has (one keystroke or one hand clap is enough), or when its median
  level lies STEADY_ABOVE_FLOOR_DB over the clip's typical noise floor (the
  median of the local floor over the whole clip) and no more than
  SOUND_BELOW_SPEECH_DB under the speech level: the local floor follows a
  steady sound (a fan, a running machine, a held chord) within a second or
  two, the clip's typical floor does not. A room that is only a few dB louder
  between takes (a camera's gain riding up in the pauses) stays quiet;
* the stretch is b-roll when at least BROLL_SHARE of its blocks have sound, or
  when sound goes on without a break (single quiet blocks bridged) for at least
  the b-roll length. One cough in ten seconds of room fills one or two blocks
  out of forty and changes nothing;
* speech the speech detector missed must never be cut as dead air. Quiet
  speech can sit only a few dB over the floor, too faint to count as sound, but
  it is voiced: runs of voiced frames (VOICED_RUN_S or longer,
  VOICED_ABOVE_FLOOR_DB over the floor), gathered into clusters (runs less
  than CLUSTER_GAP_S apart), are speech evidence when a cluster holds
  VOICED_TOTAL_S of voicing. Evidence anywhere in the stretch (minus
  VOICED_EDGE_S next to the detected speech, where a word fades) makes it not
  dead air. Room noise, hum and hiss give no such runs; a squeak or a single
  "mm" gives too little. Music is voiced too, which is fine: it is not dead
  air either. In adaptive mode the cut rules (`cuts.classify`) look for this
  evidence first: it stops the trimming of a clip's head and tail, and in a
  long gap it is kept with a lead-in and lead-out while the rest of the gap
  on either side is judged on its own.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .engine.breaths import _median_smooth, excess_db, find_breaths
from .engine.features import Features, mask_runs

log = logging.getLogger(__name__)

SOUND_ABOVE_FLOOR_DB = 9.0  # a frame has sound this far over the local floor ...
SOUND_BELOW_SPEECH_DB = 30.0  # ... and no further than this under the speech level
SMOOTH_FRAMES = 5  # median over this many frames (25 ms) before any test
BLOCK_S = 0.25  # the stretch is judged in blocks of this length
BLOCK_SOUND_S = 0.010  # a block has sound when this much of it has, or when
STEADY_ABOVE_FLOOR_DB = 12.0  # its median level is this far over the clip's typical floor
BROLL_SHARE = 0.5  # b-roll when this share of the blocks has sound ...
BRIDGE_BLOCKS = 1  # ... or sound runs on (holes up to this many blocks bridged) for the b-roll length
EDGE_S = 0.30  # not judged for sound at each end of the stretch (at most a quarter of it)
VOICED_MIN = 0.6  # voiced frames (median voicing) ...
VOICED_ABOVE_FLOOR_DB = 3.0  # ... at least this far over the floor ...
VOICED_RUN_S = 0.05  # ... in runs at least this long ...
CLUSTER_GAP_S = 0.5  # ... gathered into clusters (runs closer than this) ...
VOICED_TOTAL_S = 0.15  # ... are speech evidence when a cluster holds this much voicing
VOICED_EDGE_S = 0.15  # no evidence looked for this close to the detected speech
MIN_MEASURED = 0.5  # judged only when the audio covers this share of the stretch


@dataclass(frozen=True)
class StretchSound:
    """What a stretch holds: `sound_share` of its blocks have sound, the longest
    run of sound is `sound_run_s`, and `voiced_s` of it is speech evidence."""

    sound_share: float
    sound_run_s: float
    voiced_s: float
    dead_air: bool


class SoundMeter:
    """Frame-wise sound and voicing of one clip, ready for many stretches
    (about 2 bytes per millisecond of audio; the measurements themselves are
    not kept)."""

    def __init__(self, f: Features):
        self.hop = f.hop_s
        self.n = n = f.n
        self.duration = f.duration
        self._vr_start = np.zeros(0, dtype=np.int64)
        self._vr_end = np.zeros(0, dtype=np.int64)
        if n == 0:
            self._sound = np.zeros(1, dtype=np.int32)
            self._level = np.zeros(0, dtype=np.float32)
            self._steady_db = 0.0
            return
        ex = excess_db(f)
        lv = _median_smooth(f.level_db.astype(np.float64), SMOOTH_FRAMES)
        sound = (ex >= SOUND_ABOVE_FLOOR_DB) & (lv >= f.speech_db - SOUND_BELOW_SPEECH_DB)
        for b in find_breaths(f):
            sound[f.index(b.start): f.index(b.end) + 1] = False
        self._sound = np.concatenate(([0], np.cumsum(sound, dtype=np.int32)))
        self._level = lv.astype(np.float32)
        self._steady_db = max(
            float(np.median(f.floor_db)) + STEADY_ABOVE_FLOOR_DB,
            f.speech_db - SOUND_BELOW_SPEECH_DB,
        )
        vm = _median_smooth(f.voicing.astype(np.float64), SMOOTH_FRAMES)
        voiced = (vm >= VOICED_MIN) & (
            (f.level_db - f.floor_db).astype(np.float64) >= VOICED_ABOVE_FLOOR_DB
        )
        starts, ends = mask_runs(voiced)
        long_ = (ends - starts) >= max(1, int(round(VOICED_RUN_S / f.hop_s)))
        self._vr_start, self._vr_end = starts[long_], ends[long_]

    def _frames(self, t0: float, t1: float) -> tuple[int, int]:
        """Frames whose centres lie in [t0, t1)."""
        hop = self.hop
        a = int(np.ceil(t0 / hop - 1e-9))
        b = int(np.ceil(t1 / hop - 1e-9))
        return max(a, 0), min(max(b, a, 0), self.n)

    def _edge(self, i: int) -> float:
        """Left edge (s) of frame `i`, clamped to the audio."""
        return float(min(max((i - 0.5) * self.hop, 0.0), self.duration))

    def _clusters(self, t0: float, t1: float) -> list[tuple[float, float, float]]:
        """(start, end, voiced seconds) of the clusters of voiced runs inside
        [t0, t1] that are speech evidence."""
        if t1 <= t0:
            return []
        a, b = self._frames(t0, t1)
        i = int(np.searchsorted(self._vr_end, a, side="right"))
        j = int(np.searchsorted(self._vr_start, b, side="left"))
        gap = int(round(CLUSTER_GAP_S / self.hop))
        cl: list[list[int]] = []
        for k in range(i, j):
            s, e = max(int(self._vr_start[k]), a), min(int(self._vr_end[k]), b)
            if e <= s:
                continue
            if cl and s - cl[-1][1] <= gap:
                cl[-1][1] = e
                cl[-1][2] += e - s
            else:
                cl.append([s, e, e - s])
        need = VOICED_TOTAL_S / self.hop - 1e-9
        return [(self._edge(s), self._edge(e), v * self.hop) for s, e, v in cl if v >= need]

    def speech_evidence(
        self, start: float, end: float, *, speech_before: bool, speech_after: bool
    ) -> list[tuple[float, float]]:
        """Spans of [start, end] that hold voiced material enough to be speech
        (see the module docstring). `speech_before` / `speech_after`: detected
        speech touches that end of the stretch, so the VOICED_EDGE_S next to it
        (the word fading in or out) is not looked at."""
        m = min(VOICED_EDGE_S, (end - start) / 4)
        t0 = start + (m if speech_before else 0.0)
        t1 = end - (m if speech_after else 0.0)
        return [(s, e) for s, e, _v in self._clusters(t0, t1)]

    def measure(self, start: float, end: float, run_min_s: float) -> StretchSound | None:
        """How much sound and voice the stretch [start, end] between two bits
        of detected speech has; None when the clip's audio does not cover
        enough of it to tell."""
        d = end - start
        if d <= 0 or self.n == 0:
            return None
        m = min(EDGE_S, d / 4)
        a, b = self._frames(start + m, end - m)
        want = (d - 2 * m) / self.hop
        if want <= 0 or (b - a) < MIN_MEASURED * want:
            return None
        blk = max(1, int(round(BLOCK_S / self.hop)))
        need = max(1, int(round(BLOCK_SOUND_S / self.hop)))
        bounds = [[s, min(s + blk, b)] for s in range(a, b, blk)]
        if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < blk // 2:
            bounds[-2][1] = bounds.pop()[1]  # a short last bit joins the block before it
        has = [
            bool(
                (self._sound[e] - self._sound[s]) >= need
                or float(np.median(self._level[s:e])) >= self._steady_db
            )
            for s, e in bounds
        ]
        share = sum(has) / len(has) if has else 0.0
        run_s = _longest_run(has, BRIDGE_BLOCKS) * BLOCK_S

        mv = min(VOICED_EDGE_S, d / 4)
        voiced_s = sum(v for _s, _e, v in self._clusters(start + mv, end - mv))

        sound = share >= BROLL_SHARE or run_s >= run_min_s
        return StretchSound(
            sound_share=round(share, 3),
            sound_run_s=round(run_s, 3),
            voiced_s=round(voiced_s, 3),
            dead_air=not (sound or voiced_s > 0),
        )

    def dead_air(self, start: float, end: float, run_min_s: float) -> bool | None:
        """True: quiet (cut it); False: it has sound or voice in it (b-roll);
        None: not measured (the caller falls back to its length alone)."""
        m = self.measure(start, end, run_min_s)
        return None if m is None else m.dead_air


METERS_MAX = 64  # clips whose meter is kept (a reel-wide slider move re-uses them)
_meters: OrderedDict[str, tuple[tuple[int, int], SoundMeter]] = OrderedDict()
_meters_lock = threading.Lock()


def meter_for(audio: Path) -> SoundMeter | None:
    """The meter of a clip's analysis WAV, or None when the WAV cannot be read
    or measured (the clip's long gaps are then judged by length alone, its
    edges by the detected speech alone). The measurements are the planner's
    (`planning.clip_features`: kept beside the WAV and in memory, usually taken
    while the reel is processed); halves of a split clip share one WAV and so
    one meter."""
    from . import planning  # late: keeps this module free of the planner's imports

    try:
        real = Path(audio).resolve()
        st = real.stat()
        stamp = (st.st_size, st.st_mtime_ns)
        key = str(real)
        with _meters_lock:
            hit = _meters.get(key)
            if hit is not None and hit[0] == stamp:
                _meters.move_to_end(key)
                return hit[1]
        feats, _samples = planning.clip_features(real)
        meter = SoundMeter(feats)
    except Exception as exc:  # noqa: BLE001 — any failure: fall back to the length rule
        log.warning("no sound measurements for %s: %s", audio, exc)
        return None
    with _meters_lock:
        _meters[key] = (stamp, meter)
        _meters.move_to_end(key)
        while len(_meters) > METERS_MAX:
            _meters.popitem(last=False)
    return meter


def _longest_run(has: list[bool], bridge: int) -> int:
    """Longest run of True blocks, counting holes of up to `bridge` blocks
    between two True blocks as part of the run."""
    best = 0
    run_start: int | None = None
    last_true = -1
    for i, h in enumerate(has):
        if not h:
            continue
        if run_start is None or i - last_true - 1 > bridge:
            run_start = i
        last_true = i
        best = max(best, last_true - run_start + 1)
    return best
