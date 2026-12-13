"""Shorts: the valuable moments of a reel as vertical 9:16 clips with subtitles.

("Clip" already means a source video in kitcut, so these are "shorts".)

A short is a stretch of the finished video, attached to the footage
--------------------------------------------------------------------
It is stored as two moments of source clips, `start {clip_id, t}` and
`end {clip_id, t}` (source seconds, like an overlay's `at`), so it stays on
the same words when the cuts change. On the current edit plan it resolves to
finished frames `f0 .. f1-1` (`Layout.resolve`):

* the start moves forward to the next kept moment when its own was cut, the
  end backward to the last kept moment (`start_moved` / `end_moved` say so);
* start and end may lie in different clips; a moment that lies outside its
  clip's window after a split is found in the other half (any clip of the
  reel made from the same original whose window holds it), also after the
  halves were merged again;
* when its clip is not part of the video, when the clips were reordered so
  that its end comes before its start, or when nothing (or less than a
  second) is left between them, the short is `hidden` with the reason. It is
  never deleted for it: changing the edit back shows it again.

Everything lives in a sidecar next to the reel, `media/reels/<reel_id>.shorts.
json` (no top-level "id"/"name": `storage.list_reels` skips it,
`storage.delete_reel` removes it with the reel):

    settings   {"min_s", "max_s", "count"}   count null: about one per two
               minutes of video, 3 to 10
    shorts     [{id, title, hook, why, score, origin "claude"|"manual",
                 edited, start, end, crop_x, subtitles, language,
                 created_at, updated_at, render}]
    proposal   what the last proposal did (when, how many, warnings, Claude)

Proposals (`propose`)
---------------------
The finished video's words (`subtitles.output_words` on the plan: removed
words and cut-away words are not in it) are grouped into sentences where the
subtitle code finds sentence ends (`subtitles.classify_boundaries`); a
"sentence" over MAX_SENTENCE_S (speech recognition without punctuation) is
split at its best clause boundary or pause. Claude gets them numbered with
their times and names the first and last sentence of each moment, with a
title, a hook (both in the video's language), why it works and a score.
Everything is checked; what fails is left out and said in the warnings.

One request for a whole video: a 20-minute video is about 3,000 words, about
15,000 tokens with numbers and times, a small part of what Claude reads at
once, and seeing the whole video is what lets it judge "understandable
without the rest" and rank moments against each other. Only a transcript over
MAX_REQUEST_WORDS words (about 80 minutes of speech) is split, into the fewest
equal parts at sentence boundaries, each asked for its share of the moments.

Overlapping proposals are allowed (a good 25 s moment inside a good 50 s one
are two different posts); identical ranges are not (on frames, also against
the shorts that are kept). Proposing again keeps the shorts the user edited
or added and replaces the other proposals. Without Claude nothing is
proposed: there is no guessing fallback.

The edges of a proposed short (`snap_frames`): LEAD_S before the first word,
TAIL_S after the last, each at most half the gap to the neighbouring word, on
whole frames, never cutting into the first or last word.
* LEAD_S = 0.25 s: speech recognition places word starts up to about 0.1 s
  off, and the fade-in needs a moment of room tone; more than a quarter of a
  second of silence would waste the first moment, where viewers decide to
  stay.
* TAIL_S = 0.5 s: the last word's decay and a beat for the thought to land
  (and before Instagram loops the clip back to its start); the fade-out lies
  in it. More would be dead air.

The render (`render_short`)
---------------------------
The planned frames f0 .. f1-1 filling 9:16 (`fit="cover"`, `cover_x` =
the short's `crop_x`), the finished sound of exactly that range with a
raised-cosine fade at both ends (FADE_IN_S = 20 ms: removes the click of
starting inside a waveform, shorter than any lead; FADE_OUT_S = 100 ms: the
room tone eases out instead of stopping dead, inside the tail), the overlays
on screen during the range (an "over" overlay keeps its place on the picture:
moved and scaled with the crop; left out, with a note, when its centre falls
outside the part the short shows), and the subtitles (SHORT_RULES,
SHORT_STYLE: big lines of about 20 characters, one or two at a time, in the
lower third above where the apps draw their captions and buttons).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import llm, planning, reeltext, sources, storage, subtitle_store, subtitles
from .engine import audio_io, render, video_render
from .models import Project
from .subtitle_translate import LANG_NAMES, lang_name

VERSION = 1
LOCK = threading.RLock()  # every read-modify-write of a shorts sidecar

DEFAULT_SETTINGS = {"min_s": 15.0, "max_s": 60.0, "count": None}
SETTING_LIMITS = {"min_s": (3.0, 120.0), "max_s": (5.0, 180.0), "count": (1, 20)}
MIN_SPREAD_S = 5.0  # max_s at least this much above min_s
COUNT_MIN, COUNT_MAX = 3, 10  # the automatic count: about one per SECONDS_PER_SHORT of video
SECONDS_PER_SHORT = 120.0
MAX_SHORT_S = 180.0  # Instagram Reels are at most three minutes long
MIN_SHOWN_S = 1.0  # less than this left after the cuts: hidden

LEAD_S = 0.25  # before the first word (see the module docstring)
TAIL_S = 0.5  # after the last word
FADE_IN_S = 0.02
FADE_OUT_S = 0.10
EDGE_TOL = Fraction(1, 100_000)  # seconds: a stored moment this close to a piece's edge is on it

MAX_REQUEST_WORDS = 12_000  # a longer transcript is sent in parts
MAX_SENTENCE_S = 15.0  # a longer "sentence" is split at a clause boundary or a pause
MIN_SENTENCE_PIECE_S = 3.0
REQUEST_TIMEOUT_S = 900
TITLE_CHARS, HOOK_CHARS, WHY_CHARS = 100, 300, 400

QUALITIES = planning.VIDEO_QUALITIES
SIZE_LIMITS = (16, 4096)

# Subtitles for a phone held upright: short lines, one or two at a time,
# changing without a blank frame between them (as captions in short videos
# do), read a little faster than in a long video (the viewer listens too).
SHORT_RULES = subtitles.CueRules(
    max_lines=2, max_chars=20, min_duration=0.7, max_duration=3.5, max_cps=20.0,
    min_gap_frames=0, lead_s=0.08, linger_s=0.2, chain_gap_s=0.4, pause_s=0.5,
)
# a translated cue wrapped for this shape, before it is shown two lines at a time
_PART_RULES = replace(SHORT_RULES, max_lines=12)
# Chosen by rendering 1080x1920 frames (busy and near-white pictures, long
# Turkish words) and looking at them: 86 px bold white letters with an 8 px
# black outline and a soft shadow, readable on any picture without a box. The
# bottom of the text lies 28 % of the height above the bottom edge, so one or
# two lines sit between about 63 % and 72 % of the height: in the lower third,
# above where Instagram, TikTok and YouTube draw the caption, the account name
# and the buttons. A line of 20 characters ("değiştirebileceğiniz") is about
# 700 px wide, clear of the column of buttons on the right.
SHORT_STYLE = video_render.SubtitleStyle(
    font="Helvetica Neue", size=0.045, bold=True, colour="#FFFFFF", bottom_margin=0.28, side_margin=0.09,
    outline=0.0042, outline_colour="#000000", shadow=0.003, shadow_colour="#000000", shadow_alpha=0.5,
)

HIDDEN_START_CLIP = "the clip it starts in is not part of the video"
HIDDEN_END_CLIP = "the clip it ends in is not part of the video"
HIDDEN_ORDER = "its end now comes before its start: the clips were reordered"
HIDDEN_CUT = "everything between its start and its end was cut"
HIDDEN_SHORT = "less than a second of it is left after the cuts"

ProgressFn = Callable[[float, str], None]


class ShortsError(ValueError):
    """A request that cannot be done; the message is for the user."""


class Cancelled(RuntimeError):
    pass


# ---- sidecar -----------------------------------------------------------------------------------


def sidecar_path(reel_id: str) -> Path:
    return reeltext.sidecar_path(reel_id, "shorts")


def _empty() -> dict:
    return {"version": VERSION, "settings": dict(DEFAULT_SETTINGS), "shorts": [], "proposal": None}


def _good_moment(m: Any) -> bool:
    return isinstance(m, dict) and isinstance(m.get("clip_id"), str) and isinstance(m.get("t"), (int, float)) \
        and not isinstance(m.get("t"), bool) and math.isfinite(m["t"])


def load(reel_id: str) -> dict:
    """The sidecar (an empty one when it is missing or unreadable; shorts that
    are not well-formed are dropped)."""
    data = reeltext.read_json(sidecar_path(reel_id))
    out = _empty()
    if not isinstance(data, dict):
        return out
    s = data.get("settings")
    if isinstance(s, dict):
        try:
            out["settings"] = _checked_settings({**DEFAULT_SETTINGS, **{k: s[k] for k in DEFAULT_SETTINGS if k in s}})
        except ShortsError:
            pass
    shorts = data.get("shorts")
    if isinstance(shorts, list):
        out["shorts"] = [x for x in shorts if isinstance(x, dict) and isinstance(x.get("id"), str)
                         and _good_moment(x.get("start")) and _good_moment(x.get("end"))]
    if isinstance(data.get("proposal"), dict):
        out["proposal"] = data["proposal"]
    return out


def save(reel_id: str, data: dict) -> None:
    for k in ("id", "name"):
        data.pop(k, None)
    reeltext.write_json_atomic(sidecar_path(reel_id), data)


def _require_reel(reel_id: str):
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise KeyError(f"reel {reel_id} not found")
    return reel


# ---- settings ----------------------------------------------------------------------------------


def _number(name: str, v: Any, integer: bool = False) -> float | int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ShortsError(f"{name} must be a number")
    if integer and not float(v).is_integer():
        raise ShortsError(f"{name} must be a whole number")
    lo, hi = SETTING_LIMITS[name]
    if not lo <= v <= hi:
        raise ShortsError(f"{name} must be between {lo:g} and {hi:g}")
    return int(v) if integer else float(v)


def _checked_settings(s: dict) -> dict:
    out = {"min_s": _number("min_s", s["min_s"]), "max_s": _number("max_s", s["max_s"]),
           "count": None if s["count"] is None else _number("count", s["count"], integer=True)}
    if out["max_s"] < out["min_s"] + MIN_SPREAD_S:
        raise ShortsError(f"max_s must be at least {MIN_SPREAD_S:g} s more than min_s")
    return out


def update_settings(reel_id: str, changes: dict) -> dict:
    """Change the stored settings (partial; `count: None` = automatic).
    Raises ShortsError on bad values, KeyError for an unknown reel."""
    _require_reel(reel_id)
    unknown = set(changes) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ShortsError(f"unknown setting {sorted(unknown)[0]!r}")
    with LOCK:
        data = load(reel_id)
        data["settings"] = _checked_settings({**data["settings"], **changes})
        save(reel_id, data)
        return data["settings"]


def auto_count(duration_s: float) -> int:
    """How many moments to ask for by default: about one per two minutes."""
    return int(min(COUNT_MAX, max(COUNT_MIN, round(duration_s / SECONDS_PER_SHORT))))


def effective_count(settings: dict, duration_s: float) -> int:
    return settings["count"] if settings.get("count") is not None else auto_count(duration_s)


# ---- the finished video's timeline -----------------------------------------------------------------


def _snap_down(x: Fraction) -> int:
    """The frame on screen at frame position `x` (a stored moment rounded to
    the microsecond is put back on the frame it came from)."""
    r = round(x)
    return int(r) if abs(x - r) < Fraction(1, 1000) else math.floor(x)


def _snap_up(x: Fraction) -> int:
    r = round(x)
    return int(r) if abs(x - r) < Fraction(1, 1000) else math.ceil(x)


def _original(clip_id: str) -> str | None:
    src = storage.find_source(clip_id)
    return None if src is None else os.path.realpath(src)


@dataclass
class _Piece:
    clip_id: str
    src: Fraction  # source seconds of its first frame
    n: int  # timeline frames
    f: int  # its first finished frame

    def end(self, sd: Fraction) -> Fraction:
        return self.src + self.n * sd


class Layout:
    """Where the plan's pieces lie in the finished video, exactly (frames and
    fractions of seconds), for attaching shorts to the footage and resolving
    them again."""

    def __init__(self, rp: planning.ReelPlan):
        plan = rp.plan
        self.rp = rp
        self.sd = Fraction(*plan.seq_fd)
        self.pieces: list[_Piece] = []
        self.by_clip: dict[str, list[_Piece]] = {}
        f = 0
        for s in plan.segments:
            p = _Piece(s.clip_id, int(s.v_in) * Fraction(*plan.fds[s.clip_id]), int(s.n), f)
            self.pieces.append(p)
            self.by_clip.setdefault(s.clip_id, []).append(p)
            f += int(s.n)
        self.total = f
        self.starts = [p.f for p in self.pieces]
        self.clips: dict[str, Project] = {p.id: p for p in rp.clips}
        self.order = {p.id: i for i, p in enumerate(rp.clips)}
        self._originals: dict[str, str | None] = {}

    @property
    def duration(self) -> float:
        return float(self.total * self.sd)

    def original(self, clip_id: str) -> str | None:
        if clip_id not in self._originals:
            self._originals[clip_id] = _original(clip_id)
        return self._originals[clip_id]

    # -- frames -> moments ------------------------------------------------------
    def start_moment(self, f0: int) -> dict:
        """The source moment shown at finished frame `f0` (0 <= f0 < total)."""
        p = self.pieces[bisect.bisect_right(self.starts, f0) - 1]
        return self._moment(p, p.src + (f0 - p.f) * self.sd)

    def end_moment(self, f1: int) -> dict:
        """The source moment where finished frame `f1 - 1` ends (0 < f1 <= total)."""
        p = self.pieces[bisect.bisect_left(self.starts, f1) - 1]
        return self._moment(p, p.src + (f1 - p.f) * self.sd)

    def _moment(self, p: _Piece, t: Fraction) -> dict:
        return {"clip_id": p.clip_id, "t": round(float(t), 6), "source": self.original(p.clip_id)}

    # -- moments -> frames -------------------------------------------------------
    def _locate(self, m: dict, end: bool) -> str | None:
        """The planned clip a moment lies in: its own, or (after a split, also
        after the halves were merged again) the clip made from the same
        original whose window holds it."""
        cid, t = m["clip_id"], float(m["t"])

        def holds(p: Project) -> bool:
            lo, hi = p.src_in, (math.inf if p.src_out is None else p.src_out)
            return lo < t <= hi if end else lo <= t < hi

        own = self.clips.get(cid)
        if own is not None and holds(own):
            return cid
        src = self.original(cid) if own is not None else m.get("source")
        if src:
            for p in self.clips.values():
                if p.id != cid and holds(p) and self.original(p.id) == src:
                    return p.id
        return cid if own is not None else None

    def forward(self, cid: str, t: Fraction) -> tuple[Fraction, bool]:
        """Frame position of source moment `t` of a clip, or of the next kept
        moment when it was cut (True)."""
        mine = self.by_clip.get(cid, [])
        for p in mine:
            if t < p.end(self.sd) - EDGE_TOL:
                if t >= p.src - EDGE_TOL:
                    return p.f + max(Fraction(0), t - p.src) / self.sd, False
                return Fraction(p.f), True
        if mine:  # after every kept part of its clip: where the next clip starts
            return Fraction(mine[-1].f + mine[-1].n), True
        pos = self.order[cid]  # nothing of its clip is kept
        later = [p.f for p in self.pieces if self.order[p.clip_id] > pos]
        return Fraction(later[0] if later else self.total), True

    def backward(self, cid: str, t: Fraction) -> tuple[Fraction, bool]:
        """Frame position of source moment `t` of a clip, or of the last kept
        moment before it when it was cut (True)."""
        mine = self.by_clip.get(cid, [])
        for p in reversed(mine):
            if t > p.src + EDGE_TOL:
                if t <= p.end(self.sd) + EDGE_TOL:
                    return p.f + min(Fraction(p.n), (t - p.src) / self.sd), False
                return Fraction(p.f + p.n), True
        if mine:
            return Fraction(mine[0].f), True
        pos = self.order[cid]
        earlier = [p.f + p.n for p in self.pieces if self.order[p.clip_id] < pos]
        return Fraction(earlier[-1] if earlier else 0), True

    def resolve(self, short: dict) -> dict:
        """{"frames": (f0, f1) | None, "hidden": reason | None, "start_moved",
        "end_moved"} of a stored short on this plan."""
        out: dict[str, Any] = {"frames": None, "hidden": None, "start_moved": False, "end_moved": False}
        a = self._locate(short["start"], end=False)
        b = self._locate(short["end"], end=True)
        if a is None:
            out["hidden"] = HIDDEN_START_CLIP
            return out
        if b is None:
            out["hidden"] = HIDDEN_END_CLIP
            return out
        if self.order[a] > self.order[b]:
            out["hidden"] = HIDDEN_ORDER
            return out
        x0, out["start_moved"] = self.forward(a, Fraction(short["start"]["t"]))
        x1, out["end_moved"] = self.backward(b, Fraction(short["end"]["t"]))
        f0, f1 = _snap_down(x0), _snap_up(x1)
        if f1 <= f0:
            out["hidden"] = HIDDEN_CUT
        elif (f1 - f0) * self.sd < MIN_SHOWN_S:
            out["hidden"] = HIDDEN_SHORT
        else:
            out["frames"] = (f0, f1)
        return out

    def frame_of(self, seconds: Any, what: str) -> int:
        """A time of the finished video given by the user, on the nearest frame."""
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
            raise ShortsError(f"{what} must be a number of seconds")
        f = int(round(Fraction(seconds) / self.sd))
        if f < 0 or f > self.total:
            raise ShortsError(f"{what} {seconds:g} s lies outside the video (0 to {self.duration:.2f} s)")
        return f

    def range_tag(self, f0: int, f1: int) -> str:
        """Changes when what the range shows or plays changes (the pieces
        around it, their joins), not with edits elsewhere in the video."""
        plan = self.rp.plan
        h = hashlib.sha1()
        used = [i for i, p in enumerate(self.pieces) if p.f < f1 + 1 and p.f + p.n > f0 - 1]
        if used:
            lo, hi = max(used[0] - 1, 0), min(used[-1] + 1, len(self.pieces) - 1)
            for i in range(lo, hi + 1):
                s = plan.segments[i]
                h.update(repr((s.clip_id, s.v_in, s.n, s.a_in, s.a_out, self.pieces[i].f - f0,
                               tuple(plan.fds[s.clip_id]))).encode())
            for m in plan.seams:
                if lo <= m.left < hi:
                    h.update(repr((m.left - lo, m.delta, m.xfade)).encode())
                    for q in m.patches:  # room tone changes the sound without moving a cut
                        h.update(repr((q.clip_id, q.start, q.end, q.tone, q.fade_in, q.fade_out, q.pieces,
                                       q.join)).encode())
        h.update(repr((tuple(plan.seq_fd), f1 - f0)).encode())
        return h.hexdigest()[:16]


# ---- words and sentences of the finished video --------------------------------------------------------


def video_words(rp: planning.ReelPlan) -> list[subtitles.SubWord]:
    """The words heard in the finished video, in playing order, with their
    times in it (removed words and words the cuts took out are not there)."""
    return subtitles.output_words(rp.clips, subtitles.pieces_from_plan(rp.plan))


def spoken_language(rp: planning.ReelPlan) -> str:
    return subtitle_store.spoken_language(rp.clips)


@dataclass
class Sentence:
    number: int  # from 1, as Claude sees it
    first: int  # index of its first word
    last: int  # index of its last word (inclusive)
    start: float  # finished-video seconds
    end: float
    text: str


def _join(words: list[subtitles.SubWord]) -> str:
    return " ".join(w.text for w in words)


def _split_long(words: list[subtitles.SubWord], bds: list, a: int, b: int) -> list[tuple[int, int]]:
    """A run of words without a sentence end that lasts over MAX_SENTENCE_S
    (speech recognition without punctuation) is cut at its best boundary: a
    clause end, a Turkish clause suffix, a conjunction, else the longest
    pause; pieces stay at least MIN_SENTENCE_PIECE_S long."""
    if words[b].end - words[a].start <= MAX_SENTENCE_S:
        return [(a, b)]
    best: tuple[tuple, int] | None = None
    for k in range(a + 1, b + 1):  # the boundary before word k
        left, right = words[k - 1].end - words[a].start, words[b].end - words[k].start
        if min(left, right) < MIN_SENTENCE_PIECE_S:
            continue
        bd = bds[k]
        rank = 0 if bd.clause else 1 if bd.soft else 2 if bd.conj else 3
        key = (rank, -(words[k].start - words[k - 1].end), abs(left - right))
        if best is None or key < best[0]:
            best = (key, k)
    if best is None:
        return [(a, b)]
    k = best[1]
    return _split_long(words, bds, a, k - 1) + _split_long(words, bds, k, b)


def sentences(words: list[subtitles.SubWord], lang: str) -> list[Sentence]:
    """The words grouped into sentences where the subtitle code finds
    sentence ends (`subtitles.classify_boundaries`), numbered from 1."""
    if not words:
        return []
    texts = [w.text for w in words]
    bds = subtitles.classify_boundaries(texts, [w.lang or lang for w in words])
    runs, a = [], 0
    for k in range(1, len(words)):
        if bds[k].sentence:
            runs.append((a, k - 1))
            a = k
    runs.append((a, len(words) - 1))
    out: list[Sentence] = []
    for a, b in runs:
        for x, y in _split_long(words, bds, a, b):
            out.append(Sentence(len(out) + 1, x, y, words[x].start, words[y].end, _join(words[x:y + 1])))
    return out


def _clock(t: float) -> str:
    t = round(max(0.0, t), 1)
    m, s = divmod(t, 60.0)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:04.1f}" if h else f"{m}:{s:04.1f}"


def transcript_lines(sents: list[Sentence]) -> list[str]:
    return [f"[{s.number}] {_clock(s.start)}-{_clock(s.end)} {s.text}" for s in sents]


def snap_frames(words: list[subtitles.SubWord], i0: int, i1: int, sd: Fraction, total: int) -> tuple[int, int]:
    """Frames [f0, f1) of a short from word i0 to word i1 (see the module
    docstring: lead and tail, never into the neighbouring words, never cutting
    the first or last word)."""
    fd = float(sd)
    s, e = words[i0].start, words[i1].end
    lo = words[i0 - 1].end if i0 > 0 else None
    hi = words[i1 + 1].start if i1 + 1 < len(words) else None
    start = s - (LEAD_S if lo is None else min(LEAD_S, max(0.0, s - lo) / 2))
    end = e + (TAIL_S if hi is None else min(TAIL_S, max(0.0, hi - e) / 2))
    f0 = math.floor(start / fd + 1e-9)
    if lo is not None:
        f0 = max(f0, math.ceil(lo / fd - 1e-9))
    f0 = max(0, min(f0, math.floor(s / fd + 1e-9)))
    f1 = math.ceil(end / fd - 1e-9)
    if hi is not None:
        f1 = min(f1, math.floor(hi / fd + 1e-9))
    f1 = min(total, max(f1, math.ceil(e / fd - 1e-9)))
    return f0, max(f1, f0 + 1)


def _in_range(words: list[subtitles.SubWord], t0: float, t1: float) -> list[subtitles.SubWord]:
    return [w for w in words if t0 <= (w.start + w.end) / 2 < t1]


# ---- what the interface gets ---------------------------------------------------------------------------


def _f(x: Fraction | float) -> float:
    return round(float(x), 6)


def _number_shorts(rows: list[dict]) -> None:
    """Rows in playing order (hidden ones last); `number` counts the shown ones."""
    rows.sort(key=lambda r: (r["frames"] is None, r["frames"] or (0, 0), r.get("created_at") or 0.0))
    n = 0
    for r in rows:
        if r["frames"] is not None:
            n += 1
            r["number"] = n
        else:
            r["number"] = None


def _overlay_key(rows: list[dict], f0: int, f1: int, sd: Fraction) -> list:
    t0, t1 = float(f0 * sd), float(f1 * sd)
    return [(r["id"], r["out_start"], r["out_end"], r["mode"], r["x"], r["y"], r["w"], r["volume"], r["duck_db"],
             r["loop"], r["resolved"]["asset_in"]) for r in rows
            if r["hidden"] is None and r["out_start"] < t1 and r["out_end"] > t0]


def render_key(layout: Layout, short: dict, f0: int, f1: int, text: str, overlay_rows: list[dict],
               spoken: str) -> str:
    """What a rendered file of the short depends on (apart from the render's
    options and a translation's text)."""
    raw = json.dumps([layout.range_tag(f0, f1), short.get("crop_x", 0.5), bool(short.get("subtitles", True)),
                      short.get("language") or spoken, short.get("title") or "", text,
                      _overlay_key(overlay_rows, f0, f1, layout.sd)], ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _row(layout: Layout, short: dict, words: list[subtitles.SubWord], overlay_rows: list[dict], spoken: str) -> dict:
    res = layout.resolve(short)
    row = {k: v for k, v in short.items() if k != "render"}
    row["start"] = {k: v for k, v in short["start"].items() if k != "source"}
    row["end"] = {k: v for k, v in short["end"].items() if k != "source"}
    row.update(hidden=res["hidden"], start_moved=res["start_moved"], end_moved=res["end_moved"],
               language=short.get("language") or spoken, language_auto=short.get("language") is None)
    row.update(frames=None, out_start=None, out_end=None, duration=None, text="")
    key = None
    if res["frames"] is not None:
        f0, f1 = res["frames"]
        t0, t1 = f0 * layout.sd, f1 * layout.sd
        inside = _in_range(words, float(t0), float(t1))
        row.update(frames=[f0, f1], out_start=_f(t0), out_end=_f(t1), duration=_f(t1 - t0), text=_join(inside))
        key = render_key(layout, short, f0, f1, row["text"], overlay_rows, spoken)
    done = short.get("render")
    if isinstance(done, dict):
        exists = bool(done.get("video")) and Path(done["video"]).is_file()
        row["render"] = {**done, "exists": exists, "up_to_date": exists and key is not None and done.get("key") == key}
    else:
        row["render"] = None
    return row


def rows(rp: planning.ReelPlan, data: dict) -> list[dict]:
    """Every stored short as the interface shows it, in playing order."""
    layout = Layout(rp)
    words = video_words(rp)
    ov = planning.overlay_rows(rp)
    spoken = spoken_language(rp)
    out = [_row(layout, s, words, ov, spoken) for s in data["shorts"]]
    _number_shorts(out)
    return out


def payload(reel_id: str) -> dict:
    """Settings, the shorts in playing order with what they resolve to on the
    current plan, and the last proposal. KeyError for an unknown reel,
    `planning.PlanError` when the reel cannot be planned."""
    rp = planning.build(reel_id)
    data = load(reel_id)
    layout = Layout(rp)
    shown = rows(rp, data)
    return {
        "reel_id": reel_id,
        "settings": data["settings"],
        "count": {"auto": auto_count(layout.duration), "effective": effective_count(data["settings"], layout.duration)},
        "duration": _f(layout.duration),
        "frame": list(rp.plan.seq_fd),
        "tag": rp.tag,
        "spoken": spoken_language(rp),
        "shorts": shown,
        "hidden": sum(1 for r in shown if r["hidden"] is not None),
        "proposal": data["proposal"],
        "folder": str(planning.export_folder(rp.reel) / "shorts"),
    }


# ---- proposals from Claude -------------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an experienced social media video editor. You choose moments of a finished talking-head YouTube video to post on their own as short vertical videos (Instagram Reels, YouTube Shorts, TikTok). The speaker talks mostly Turkish, sometimes English.

INPUT
- The transcript of the finished video as numbered sentences: "[12] 3:05.2-3:09.8 text". The times are where the sentence starts and ends in the video. Refer to sentences only by their numbers.
- The text comes from speech recognition: expect misspellings, wrong word boundaries and odd punctuation. Judge by meaning.

A GOOD MOMENT
- is one complete thought: a tip, an explanation, a short story, a strong opinion, a surprising fact, a comparison, a mistake to avoid. It has a beginning and an end and stops on a natural conclusion, not in the middle of an idea.
- opens with a hook: its first sentence makes someone who is scrolling stop and listen (a question, a bold or surprising claim, a promise, a problem the viewer has). Start at that sentence, not at a weak lead-in before it.
- is understandable without the rest of the video. Its first sentences must not depend on something said before ("as I said", "this one", "o yüzden", "bunu da", "ikincisi"). If the start points back, start earlier where the thought really begins, or choose another moment.
- does not need the picture to be understood ("as you can see here").
- is not a greeting or channel intro, a call to subscribe or comment, a sponsor read, the video's outro or small talk.

RULES
- A moment is a run of whole sentences: give the number of its first and of its last sentence.
- Keep to the length limits of the request.
- Moments may overlap when each one really works on its own, but never give the same range twice.
- Fewer strong moments are better than many weak ones.

OUTPUT
Return "shorts", a list ordered from the best moment to the weakest, each {first, last, title, hook, why, score}:
- first, last: sentence numbers (inclusive).
- title: a short title for the post, in the language of the video, at most 60 characters.
- hook: the first line of the post's caption, in the language of the video, at most 120 characters, written so that people want to watch. Do not just repeat the first sentence.
- why: one sentence in English: why this moment works on its own.
- score: 0 to 1, how well it works as a short of its own. 0.9 or more: excellent. 0.6 to 0.8: good. Below 0.5: weak."""

TASK_PROMPT = """\
{part}Choose the {count} best moments of this video for short vertical videos (fewer if fewer really work on their own). Each moment must last between {min_s:g} and {max_span:g} seconds, measured from the start time of its first sentence to the end time of its last sentence. Use only sentence numbers from {lo} to {hi}. Write the titles and hooks in {language}."""

SCHEMA: dict = {
    "type": "object",
    "properties": {
        "shorts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "first": {"type": "integer", "minimum": 1},
                    "last": {"type": "integer", "minimum": 1},
                    "title": {"type": "string"},
                    "hook": {"type": "string"},
                    "why": {"type": "string"},
                    "score": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["first", "last", "title", "hook", "why", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["shorts"],
    "additionalProperties": False,
}


@dataclass
class Part:
    """Sentences [lo, hi] (numbers) sent in one request."""

    lo: int
    hi: int
    count: int
    index: int = 0
    parts: int = 1


def make_parts(sents: list[Sentence], count: int, max_words: int | None = None) -> list[Part]:
    """One part for any normal video; a transcript over `max_words` words
    (MAX_REQUEST_WORDS) is cut at sentence boundaries into the fewest parts of
    about equal length, each asked for its share of the moments (at least one)."""
    max_words = max_words or MAX_REQUEST_WORDS
    sizes = [s.last - s.first + 1 for s in sents]
    total = sum(sizes)
    n = max(1, math.ceil(total / max_words))
    if n == 1:
        return [Part(1, len(sents), count)]
    bounds, acc, k = [], 0, 1
    for i, size in enumerate(sizes):
        acc += size
        if k < n and acc >= total * k / n and i + 1 < len(sizes):
            bounds.append(i + 1)
            k += 1
    edges = [0] + bounds + [len(sents)]
    out = []
    for j in range(len(edges) - 1):
        words = sum(sizes[edges[j]:edges[j + 1]])
        out.append(Part(edges[j] + 1, edges[j + 1], max(1, round(count * words / total)), j, len(edges) - 1))
    return out


def claude_problem() -> str | None:
    """Why Claude cannot be asked at all (nothing is run to find out), or None."""
    if not llm.enabled():
        return "Claude is turned off for kitcut (KITCUT_LLM=off)"
    if llm.find_cli() is None:
        return "Claude Code is not installed (no `claude` command found)"
    return None


def validate_answer(data: Any, part: Part) -> tuple[list[dict], list[str]]:
    """Claude's moments that are well-formed, and a note on each one that is
    not (sentence numbers are Claude's)."""
    if not isinstance(data, dict) or not isinstance(data.get("shorts"), list):
        return [], ["the answer had no list of moments"]
    ok: list[dict] = []
    bad: list[str] = []
    for k, item in enumerate(data["shorts"], 1):
        if not isinstance(item, dict):
            bad.append(f"moment {k} is not an object")
            continue
        a, b = reeltext.as_int(item.get("first")), reeltext.as_int(item.get("last"))
        if a is None or b is None:
            bad.append(f"moment {k}: sentence numbers {item.get('first')!r} to {item.get('last')!r} "
                       "are not whole numbers")
            continue
        if a > b:
            bad.append(f"moment {k}: sentences {a} to {b} are in the wrong order")
            continue
        if a < part.lo or b > part.hi:
            bad.append(f"moment {k}: sentences {a} to {b} are outside {part.lo} to {part.hi}")
            continue
        title = reeltext.one_line(item.get("title"), TITLE_CHARS)
        hook = reeltext.one_line(item.get("hook"), HOOK_CHARS)
        if not title or not hook:
            bad.append(f"moment {k} (sentences {a} to {b}) has no {'title' if not title else 'hook'}")
            continue
        score = item.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            bad.append(f"moment {k} (sentences {a} to {b}): score {score!r} is not a number")
            continue
        ok.append({"first": a, "last": b, "title": title, "hook": hook,
                   "why": reeltext.one_line(item.get("why"), WHY_CHARS),
                   "score": round(min(1.0, max(0.0, float(score))), 3)})
    return ok, bad


def _new_id() -> str:
    return "sh_" + uuid.uuid4().hex[:10]


def new_short(start: dict, end: dict, *, title: str, hook: str = "", why: str = "", score: float | None = None,
              origin: str = "manual", crop_x: float = 0.5, subtitles_on: bool = True,
              language: str | None = None) -> dict:
    now = time.time()
    return {"id": _new_id(), "title": title, "hook": hook, "why": why, "score": score, "origin": origin,
            "edited": False, "start": start, "end": end, "crop_x": crop_x, "subtitles": subtitles_on,
            "language": language, "created_at": now, "updated_at": now, "render": None}


def propose(reel_id: str, *, progress: ProgressFn | None = None,
            is_cancelled: Callable[[], bool] | None = None) -> dict:
    """Ask Claude for the moments of the finished video that work on their own
    as short vertical videos and store them: shorts the user edited or added
    stay, the earlier proposals are replaced. Without Claude, or without any
    usable answer, nothing changes. Returns what was done (also stored as the
    sidecar's `proposal`). Raises `Cancelled` when stopped (nothing changes),
    KeyError for an unknown reel, `planning.PlanError` when it cannot be
    planned."""
    progress = progress or (lambda v, m="": None)
    cancelled = is_cancelled or (lambda: False)

    def check() -> None:
        if cancelled():
            raise Cancelled("proposing shorts was stopped")

    check()
    progress(0.02, "reading the finished video")
    _require_reel(reel_id)
    rp = planning.build(reel_id)
    layout = Layout(rp)
    words = video_words(rp)
    spoken = spoken_language(rp)
    sents = sentences(words, spoken)
    settings = load(reel_id)["settings"]
    count = effective_count(settings, layout.duration)
    min_s, max_s = settings["min_s"], settings["max_s"]
    max_span = round(max(min_s + 1.0, max_s - 1.0), 1)  # the lead and the tail come on top
    summary: dict[str, Any] = {
        "at": time.time(), "settings": dict(settings), "asked": count, "sentences": len(sents), "words": len(words),
        "duration": _f(layout.duration), "parts": 0, "proposed": 0, "replaced": 0, "kept": 0, "warnings": [],
        "rejected": [], "llm": {"used": False, "error": None},
    }

    def finish(note: str | None) -> dict:
        if note:
            summary["warnings"].insert(0, note)
        with LOCK:
            data = load(reel_id)
            data["proposal"] = summary
            save(reel_id, data)
        progress(1.0, summary["warnings"][0] if summary["warnings"] else f"{summary['proposed']} shorts proposed")
        return summary

    if not words:
        return finish("There are no words in the finished video: transcribe the videos first. Nothing was proposed.")
    problem = claude_problem()
    if problem is not None:
        summary["llm"]["error"] = problem
        return finish(f"Claude was not used ({problem}); nothing was proposed.")

    parts = make_parts(sents, count)
    summary["parts"] = len(parts)
    text = "\n".join(transcript_lines(sents))
    by_number = {s.number: s for s in sents}
    head = (f"TRANSCRIPT of the finished video ({_clock(layout.duration)} long, {len(sents)} sentences, "
            f"{lang_name(spoken)}):")

    def request(i: int, part: Part) -> tuple[str, str]:
        where = "" if part.parts == 1 else f"This is part {part.index + 1} of {part.parts} of the video. "
        prompt = TASK_PROMPT.format(part=where, count=part.count, min_s=min_s, max_span=max_span, lo=part.lo,
                                    hi=part.hi, language=lang_name(spoken))
        lines = text.splitlines()[part.lo - 1:part.hi]
        return prompt, head + "\n" + "\n".join(lines)

    try:
        payloads, info = reeltext.run_chunks(
            parts, request=request, system=SYSTEM_PROMPT, schema=SCHEMA,
            validate=lambda data, part: validate_answer(data, part),
            progress=lambda v, m: progress(0.05 + 0.85 * v, m), cancelled=cancelled, name="proposing shorts",
            timeout_s=REQUEST_TIMEOUT_S)
    except reeltext.Cancelled:
        raise Cancelled("proposing shorts was stopped") from None
    summary["llm"] = {k: info.get(k) for k in ("used", "error", "chunks", "chunks_ok", "chunks_failed", "errors",
                                               "usage", "cost_usd_estimate", "duration_s", "models", "model_fallback")}
    summary["rejected"] = list(info.get("rejected_items") or [])
    if len(parts) == 1:
        summary["rejected"] = [r.split(": ", 1)[1] if r.startswith("part 1: ") else r for r in summary["rejected"]]
    check()
    if not info.get("used"):
        error = str(info.get("error") or "no answer")
        if len(parts) == 1 and error.startswith("part 1: "):
            error = error[len("part 1: "):]
        return finish(f"Claude was not used ({error}); nothing was proposed.")
    if info.get("chunks_failed"):
        summary["warnings"].append(f"{info['chunks_failed']} of {info['chunks']} parts of the video got no answer "
                                   "from Claude; their moments are missing.")

    found = sorted((c for i in sorted(payloads) for c in payloads[i]), key=lambda c: -c["score"])
    fresh: list[tuple[tuple[int, int], dict]] = []
    seen: dict[tuple[int, int], str] = {}
    for c in found:
        first, last = by_number[c["first"]], by_number[c["last"]]
        f0, f1 = snap_frames(words, first.first, last.last, layout.sd, layout.total)
        length = float((f1 - f0) * layout.sd)
        what = f"“{c['title']}” (sentences {c['first']} to {c['last']}, {length:.1f} s)"
        if length > max_s + 1e-6:
            summary["rejected"].append(f"{what} is longer than {max_s:g} s")
            continue
        if length < min_s - 1e-6:
            summary["rejected"].append(f"{what} is shorter than {min_s:g} s")
            continue
        if (f0, f1) in seen:
            summary["rejected"].append(f"{what} is the same range as “{seen[(f0, f1)]}”")
            continue
        seen[(f0, f1)] = c["title"]
        short = new_short(layout.start_moment(f0), layout.end_moment(f1), title=c["title"], hook=c["hook"],
                          why=c["why"], score=c["score"], origin="claude")
        fresh.append(((f0, f1), short))
    check()
    now = Layout(planning.build(reel_id))  # the plan as it is now: the user may have changed it meanwhile
    with LOCK:
        data = load(reel_id)
        keep = [s for s in data["shorts"] if s.get("edited") or s.get("origin") == "manual"]
        taken = {}
        for s in keep:
            res = now.resolve(s)
            if res["frames"] is not None:
                taken[tuple(res["frames"])] = s.get("title") or "a short"
        added = []
        for frames, short in fresh:
            res = now.resolve(short)
            got = tuple(res["frames"]) if res["frames"] is not None else frames
            if got in taken:
                summary["rejected"].append(f"“{short['title']}” is the same range as your short “{taken[got]}”")
                continue
            added.append(short)
        if len(added) > count:
            summary["warnings"].append(f"Claude proposed {len(added)} usable moments; the {count} best were kept.")
            added = added[:count]
        if summary["rejected"]:
            summary["warnings"].append(
                f"{len(summary['rejected'])} of Claude's moments were left out: "
                + "; ".join(summary["rejected"][:5]) + ("; …" if len(summary["rejected"]) > 5 else ""))
        if not added:  # the earlier proposals stay rather than nothing
            summary["kept"] = len(data["shorts"])
            summary["warnings"].insert(0, "Claude proposed no usable moments; the shorts were left as they were.")
        else:
            summary.update(proposed=len(added), kept=len(keep), replaced=len(data["shorts"]) - len(keep))
            data["shorts"] = keep + added
        data["proposal"] = summary
        save(reel_id, data)
    progress(1.0, f"{summary['proposed']} shorts proposed" if summary["proposed"] else summary["warnings"][0])
    return summary


# ---- shorts made and changed by hand --------------------------------------------------------------------


def _find(data: dict, short_id: str) -> dict:
    for s in data["shorts"]:
        if s["id"] == short_id:
            return s
    raise KeyError(f"short {short_id} not found")


def _title(value: Any) -> str:
    if not isinstance(value, str):
        raise ShortsError("title must be text")
    return reeltext.one_line(value, TITLE_CHARS)


def _hook(value: Any) -> str:
    if not isinstance(value, str):
        raise ShortsError("hook must be text")
    return reeltext.one_line(value, HOOK_CHARS)


def _crop(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 <= value <= 1.0:
        raise ShortsError("crop_x must be a number from 0 (the left edge) to 1 (the right edge)")
    return float(value)


def _language(value: Any) -> str | None:
    if value is None:
        return None
    code = value.strip().lower() if isinstance(value, str) else None
    if code not in LANG_NAMES:
        raise ShortsError(f"unknown subtitle language {value!r} (known: {', '.join(sorted(LANG_NAMES))})")
    return code


def _range(layout: Layout, start: Any, end: Any) -> tuple[int, int]:
    f0, f1 = layout.frame_of(start, "start"), layout.frame_of(end, "end")
    if f1 <= f0:
        raise ShortsError("the end of a short must come after its start")
    length = (f1 - f0) * layout.sd
    if length < MIN_SHOWN_S:
        raise ShortsError(f"a short must be at least {MIN_SHOWN_S:g} s long")
    if length > MAX_SHORT_S:
        raise ShortsError(f"a short can be at most {MAX_SHORT_S:g} s long (Instagram's limit for a reel)")
    return f0, f1


def _default_title(words: list[subtitles.SubWord], t0: float, t1: float) -> str:
    inside = _in_range(words, t0, t1)
    text = " ".join(w.text for w in inside[:6]).strip(" ,;:")
    return reeltext.one_line(text, 60) or "Short"


def _one_row(rp: planning.ReelPlan, data: dict, short_id: str) -> dict:
    return next(r for r in rows(rp, data) if r["id"] == short_id)


def create_short(reel_id: str, fields: dict) -> dict:
    """A short from a range of the finished video (`start`, `end`: seconds of
    the current plan), with optional title, hook, crop_x, subtitles,
    language. Returns its row."""
    _require_reel(reel_id)
    rp = planning.build(reel_id)
    layout = Layout(rp)
    if layout.total == 0:
        raise ShortsError("there is nothing in the video yet: process the videos first")
    f0, f1 = _range(layout, fields.get("start"), fields.get("end"))
    title = _title(fields["title"]) if fields.get("title") is not None else ""
    if not title:
        title = _default_title(video_words(rp), float(f0 * layout.sd), float(f1 * layout.sd))
    short = new_short(layout.start_moment(f0), layout.end_moment(f1), title=title,
                      hook=_hook(fields["hook"]) if fields.get("hook") is not None else "",
                      crop_x=_crop(fields["crop_x"]) if fields.get("crop_x") is not None else 0.5,
                      subtitles_on=fields.get("subtitles") is not False,
                      language=_language(fields.get("language")))
    with LOCK:
        data = load(reel_id)
        data["shorts"].append(short)
        save(reel_id, data)
    return _one_row(rp, data, short["id"])


EDITABLE = ("title", "hook", "start", "end", "crop_x", "subtitles", "language")


def update_short(reel_id: str, short_id: str, changes: dict) -> dict:
    """Change a short (any of EDITABLE; `start`/`end` in seconds of the
    current plan, one of them alone keeps the other where it is now;
    `language: None` goes back to the spoken language). The short is marked
    `edited`: a new proposal never replaces it. Returns its row."""
    unknown = set(changes) - set(EDITABLE)
    if unknown:
        raise ShortsError(f"{sorted(unknown)[0]!r} cannot be changed")
    _require_reel(reel_id)
    rp = planning.build(reel_id)
    layout = Layout(rp)
    with LOCK:
        data = load(reel_id)
        short = _find(data, short_id)
        new = dict(short)
        if "title" in changes:
            new["title"] = _title(changes["title"] if changes["title"] is not None else "")
        if "hook" in changes:
            new["hook"] = _hook(changes["hook"] if changes["hook"] is not None else "")
        if "crop_x" in changes:
            new["crop_x"] = _crop(changes["crop_x"])
        if "subtitles" in changes:
            if not isinstance(changes["subtitles"], bool):
                raise ShortsError("subtitles must be true or false")
            new["subtitles"] = changes["subtitles"]
        if "language" in changes:
            new["language"] = _language(changes["language"])
        if "start" in changes or "end" in changes:
            now = layout.resolve(short)["frames"]
            if now is None and not ("start" in changes and "end" in changes):
                raise ShortsError("this short is hidden on the current edit: give both its start and its end")
            start = changes["start"] if "start" in changes else float(now[0] * layout.sd)
            end = changes["end"] if "end" in changes else float(now[1] * layout.sd)
            f0, f1 = _range(layout, start, end)
            new["start"], new["end"] = layout.start_moment(f0), layout.end_moment(f1)
        if changes:
            new["edited"] = True
            new["updated_at"] = time.time()
        short.clear()
        short.update(new)
        save(reel_id, data)
    return _one_row(rp, data, short_id)


def delete_short(reel_id: str, short_id: str) -> None:
    """Forget a short (a file rendered from it stays where it is)."""
    _require_reel(reel_id)
    with LOCK:
        data = load(reel_id)
        _find(data, short_id)
        data["shorts"] = [s for s in data["shorts"] if s["id"] != short_id]
        save(reel_id, data)


# ---- the render ----------------------------------------------------------------------------------------------


def _fade(n: int, start: int, total: int, fade_in: int, fade_out: int) -> np.ndarray:
    """Gains of samples [start, start + n) of a sound `total` long: raised
    cosine from 0 over the first `fade_in` samples and to 0 over the last
    `fade_out`."""
    k = np.arange(start, start + n, dtype=np.float64)
    g = np.ones(n)
    if fade_in > 0:
        m = k < fade_in
        g[m] = 0.5 * (1.0 - np.cos(np.pi * (k[m] + 0.5) / fade_in))
    if fade_out > 0:
        m = k >= total - fade_out
        g[m] *= 0.5 * (1.0 - np.cos(np.pi * (total - k[m] - 0.5) / fade_out))
    return g


def fade_lengths(sr: int, total: int) -> tuple[int, int]:
    """Samples of the fade-in and the fade-out of a sound `total` samples long
    (each at most a quarter of it)."""
    return (min(int(round(FADE_IN_S * sr)), total // 4), min(int(round(FADE_OUT_S * sr)), total // 4))


def sample_range(sd: Fraction, f0: int, f1: int, sr: int) -> tuple[int, int]:
    """Samples [k0, k1) of the finished sound under frames f0 .. f1-1 (the
    renderer's window rule)."""
    return round(f0 * sd * sr), round(f1 * sd * sr)


def write_sound(rp: planning.ReelPlan, snd: planning.ReelSound, f0: int, f1: int, path: Path,
                block_s: float = 30.0) -> dict:
    """The finished sound under frames f0 .. f1-1 with a fade at both ends,
    as a 24-bit WAV (exactly the renderer's length for that range)."""
    sr = snd.sr
    k0, k1 = sample_range(Fraction(*rp.plan.seq_fd), f0, f1, sr)
    total = k1 - k0
    fi, fo = fade_lengths(sr, total)
    peak, clipped = 0.0, 0
    block = max(1, int(round(block_s * sr)))
    try:
        with audio_io.WavWriter(path, sr, snd.channels, bits=24, frames=total) as w:
            for a in range(k0, k1, block):
                b = min(a + block, k1)
                y = render.render(rp.plan, snd, t0=a / sr, t1=b / sr).astype(np.float64)
                y *= _fade(b - a, a - k0, total, fi, fo)[:, None]
                if y.size:
                    peak = max(peak, float(np.abs(y).max()))
                clipped += w.write(y)
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    return {"samples": total, "sample_rate": sr, "fade_in_s": fi / sr, "fade_out_s": fo / sr,
            "peak_db": float(20.0 * np.log10(peak)) if peak > 0 else float("-inf"), "clipped": clipped}


def _parts(text: str, lang: str) -> list[list[str]]:
    """A translated cue's text in pieces of at most two short lines."""
    lines = subtitles.wrap(text, _PART_RULES, lang)
    if len(lines) <= SHORT_RULES.max_lines:
        return [lines]
    groups = [lines[i:i + SHORT_RULES.max_lines] for i in range(0, len(lines), SHORT_RULES.max_lines)]
    return [subtitles.wrap(" ".join(g), SHORT_RULES, lang) for g in groups]


def short_cues(rp: planning.ReelPlan, words: list[subtitles.SubWord], lang: str, spoken: str, f0: int, f1: int
               ) -> tuple[list[video_render.BurnCue], list[str]]:
    """The subtitles of frames f0 .. f1-1 for drawing into the short (times
    in seconds of the whole finished video, as the renderer takes them), and
    notes on what is missing. In the spoken language they are made from the
    words in the range with their own times; in another language from that
    language's stored cues, each wrapped for this shape and shown in parts
    where it needs more than two lines."""
    sd = Fraction(*rp.plan.seq_fd)
    t0, t1 = float(f0 * sd), float(f1 * sd)
    if lang == spoken:
        inside = [replace(w, start=max(w.start, t0), end=min(w.end, t1)) for w in _in_range(words, t0, t1)]
        cues = subtitles.build_cues(inside, SHORT_RULES, spoken, frame_s=float(sd), timeline_end=t1)
        out = []
        for c in cues:  # (the lead of the first cue may reach back before the short)
            a, b = max(c.start, t0), min(c.end, t1)
            if c.lines and b > a:
                out.append(video_render.BurnCue(a, b, tuple(c.lines)))
        return out, []
    subs = planning.timed_subtitles(rp)
    track = ((subs or {}).get("tracks") or {}).get(lang)
    if track is None:
        raise planning.PlanError(f"there are no {lang_name(lang)} subtitles to put into the short: build them first")
    out: list[video_render.BurnCue] = []
    missing = 0
    for c in track.get("cues") or []:
        if c["end"] <= t0 or c["start"] >= t1:
            continue
        text = " ".join((c.get("text") or " ".join(c.get("lines") or [])).split())
        if not text:
            missing += "untranslated" in (c.get("flags") or [])
            continue
        a = max(f0, math.ceil(Fraction(c["start"]) / sd - Fraction(1, 100)))
        b = min(f1, math.ceil(Fraction(c["end"]) / sd - Fraction(1, 100)))
        if b - a < 2:
            continue
        parts = _parts(text, lang)
        sizes = [max(1, len(" ".join(p))) for p in parts]
        acc, edges = 0, [a]
        for size in sizes[:-1]:
            acc += size
            edges.append(min(b - (len(parts) - len(edges)), max(edges[-1] + 1, a + round((b - a) * acc / sum(sizes)))))
        edges.append(b)
        for p, x, y in zip(parts, edges, edges[1:], strict=False):
            if y > x:
                out.append(video_render.BurnCue(float(x * sd), float(y * sd), tuple(p)))
    notes = []
    if missing:
        notes.append(f"{missing} {lang_name(lang)} subtitles of this short are not translated yet and are missing")
    return out, notes


def short_overlays(rp: planning.ReelPlan, f0: int, f1: int, crop_x: float, width: int, height: int,
                   wide: tuple[int, int]) -> tuple[list[video_render.Overlay], list[str]]:
    """The reel's overlays on screen during frames f0 .. f1-1, for the
    renderer, and a sentence about each one that is left out or cut off.

    `wide`: the finished video's own frame size, on which the overlays were
    placed. An "over" overlay keeps its place on the picture: its centre and
    width move and scale with the crop of the wide picture into width x
    height (`video_render._fit`, the renderer's own rule); it is left out
    when its centre falls outside the part the short shows. A "full" overlay
    covers the short's whole frame. An overlay that runs on past the short
    ends with it (its sound gets the renderer's short edge there); one that
    started before the short starts with it, unless it loops (where its loop
    would be is the renderer's to work out)."""
    sd = Fraction(*rp.plan.seq_fd)
    t0, t1 = f0 * sd, f1 * sd
    geo = video_render._fit(wide[0], wide[1], width, height, "cover", crop_x, 0.5)
    cx, cy = geo.crop or (0, 0)
    shown: list[video_render.Overlay] = []
    notes: list[str] = []
    for row in planning.overlay_rows(rp):
        if row["hidden"] is not None or row["out_start"] is None:
            continue
        a = Fraction(row["out_start"])
        b = Fraction(row["out_end"])
        if not (a < t1 and b > t0) or b <= a:
            continue
        name = row["asset"]["name"] if row["asset"] is not None else "an overlay"
        path = storage.find_asset_source(row["asset_id"])
        if path is None or not path.exists():
            notes.append(f"“{name}” is not in the short: {planning.HIDDEN_NO_ASSET}")
            continue
        start, media = a, Fraction(row["resolved"]["asset_in"])
        if a < t0 and not row["loop"]:
            media += t0 - a
            start = t0
        end = min(b, t1)
        x, y, w = row["x"], row["y"], row["w"]
        if row["mode"] == "over":
            x = float((Fraction(row["x"]) * geo.scale_w - cx) / width)
            y = float((Fraction(row["y"]) * geo.scale_h - cy) / height)
            w = float(Fraction(row["w"]) * geo.scale_w / width)
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                notes.append(f"“{name}” is not in the short: it lies outside the part of the picture the short shows "
                             "(move the crop to show it)")
                continue
            asset = row["asset"] or {}
            aspect = (asset.get("height") or 0) / asset["width"] if asset.get("width") else 0.0
            h = w * width * aspect / height
            if x - w / 2 < 0 or x + w / 2 > 1 or y - h / 2 < 0 or y + h / 2 > 1:
                notes.append(f"“{name}” is cut off at the edge of the short's picture")
        shown.append(video_render.Overlay(
            path=path, start_s=float(start), duration_s=float(end - start), media_start_s=float(media),
            mode=row["mode"], x=x, y=y, w=w, volume=row["volume"], duck_db=row["duck_db"], loop=row["loop"]))
    return shown, notes


SOUND_MARGIN_S = 2.0  # far more than a join moves its sound or crossfades


def _needed_clips(layout: Layout, f0: int, f1: int) -> tuple[list[str], list[str]]:
    """(clips whose picture the range shows, clips whose sound it may read:
    those and the neighbours a join's sound shift or crossfade reaches into)."""
    used = [i for i, p in enumerate(layout.pieces) if p.f < f1 and p.f + p.n > f0]
    picture = list(dict.fromkeys(layout.pieces[i].clip_id for i in used))
    m = math.ceil(SOUND_MARGIN_S / layout.sd)
    near = [i for i, p in enumerate(layout.pieces) if p.f < f1 + m and p.f + p.n > f0 - m]
    lo, hi = max(min(near) - 1, 0), min(max(near) + 1, len(layout.pieces) - 1)
    sound = list(dict.fromkeys(layout.pieces[i].clip_id for i in range(lo, hi + 1)))
    return picture, sound


def clear_leftovers() -> None:
    """Remove what a render that was killed left half-written in the shorts
    folders (called at startup, when nothing is being rendered)."""
    root = planning.export_root()
    if not root.is_dir():
        return
    for folder in root.iterdir():
        shorts = folder / "shorts"
        if folder.is_symlink() or not shorts.is_dir() or shorts.is_symlink():
            continue
        for f in list(shorts.iterdir()):
            # the same names as in the reel's export folder (planning.clear_export_leftovers)
            if not planning._EXPORT_LEFTOVERS.match(f.name):
                continue
            try:
                if f.is_dir() and not f.is_symlink():
                    shutil.rmtree(f, ignore_errors=True)
                else:
                    f.unlink()
            except OSError:
                pass


def file_name(number: int, title: str) -> str:
    return f"{number:02d} {planning.safe_filename(title or 'Short', 'Short')}.mp4"


def render_short(reel_id: str, short_id: str, *, quality: str = "high", width: int = 1080, height: int = 1920,
                 progress: ProgressFn | None = None, is_cancelled: Callable[[], bool] | None = None) -> dict:
    """Render one short as `<reel export folder>/shorts/<NN> <title>.mp4`: the
    planned frames of its range filling width x height (9:16 by default) as
    its `crop_x` says, the finished sound of exactly that range faded in and
    out, the overlays on screen during it, and its subtitles when they are on.

    The originals the range needs have to be reachable. `is_cancelled()` is
    asked all the while; once it says yes the work stops, nothing is left
    behind and `planning.ExportStopped` is raised. An earlier file of the
    short stays as it is until the new one is complete (and is removed then
    when the new one has another name). Returns where the file is, its
    length and size, what was left out, and the title and hook to paste."""
    if quality not in QUALITIES:
        raise planning.PlanError(f"unknown video quality {quality!r}")
    for name, v in (("width", width), ("height", height)):
        if isinstance(v, bool) or not isinstance(v, int) or not SIZE_LIMITS[0] <= v <= SIZE_LIMITS[1]:
            raise planning.PlanError(f"{name} must be a whole number of pixels from {SIZE_LIMITS[0]} to "
                                     f"{SIZE_LIMITS[1]}")

    def tell(fraction: float, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    def step(fraction: float, message: str) -> None:
        if is_cancelled is not None and is_cancelled():
            raise planning.ExportStopped("the render was stopped")
        tell(fraction, message)

    step(0.01, "planning the cuts")
    rp = planning.build(reel_id, subframe_audio=True, extract=True)
    layout = Layout(rp)
    data = load(reel_id)
    short = _find(data, short_id)
    title = short.get("title") or "Short"
    res = layout.resolve(short)
    if res["frames"] is None:
        raise planning.PlanError(f"“{title}” cannot be rendered: {res['hidden']}")
    f0, f1 = res["frames"]
    picture, sound_clips = _needed_clips(layout, f0, f1)
    originals: dict[str, Path] = {}
    for p in rp.clips:  # the renderer is given every clip; it reads the ones it shows and the first one
        src = storage.find_source(p.id)
        originals[p.id] = src if src is not None else storage.project_dir(p.id) / "source"
    first = rp.plan.segments[0].clip_id
    for cid in picture + ([first] if first not in picture else []):
        p = layout.clips[cid]
        src = storage.find_source(cid)
        if src is None:
            raise planning.PlanError(f"“{p.name}” has no source file")
        if not src.exists():
            raise sources.SourceError(
                status_code=409, detail=f"{sources.MISSING} to render “{p.name}” ({sources.link_target(src)})")

    spoken = spoken_language(rp)
    words = video_words(rp)
    lang = short.get("language") or spoken
    cues, sub_notes = short_cues(rp, words, lang, spoken, f0, f1) if short.get("subtitles", True) else ([], [])
    try:  # the finished video's own frame size (the first clip's, as the export renders it): where overlays sit
        wide_media = video_render._probe_media(originals[first])
    except (video_render.VideoRenderError, OSError, ValueError) as exc:
        raise planning.PlanError(f"“{layout.clips[first].name}” cannot be read: {exc}") from exc
    overlays, ov_notes = short_overlays(rp, f0, f1, float(short.get("crop_x", 0.5)), width, height,
                                        (wide_media.disp_w, wide_media.disp_h))

    rows_now = rows(rp, data)
    row = next(r for r in rows_now if r["id"] == short_id)
    number = row["number"]
    folder = planning.export_folder(rp.reel) / "shorts"
    out = folder / file_name(number, title)
    made = [d for d in (folder, *folder.parents) if not d.exists()]  # (removed again when it fails)
    soundtrack: Path | None = None
    ok = False
    try:
        with planning.ReelSound([layout.clips[c] for c in sound_clips], draft=False) as snd:
            # first, so that a sound that cannot be decoded is reported before anything is written
            snd.prepare(lambda f, m: step(0.02 + 0.08 * f, m))
            step(0.1, "rendering the sound")
            folder.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".", suffix=".sound.wav", dir=folder)
            os.close(fd)
            soundtrack = Path(name)
            sound_info = write_sound(rp, snd, f0, f1, soundtrack)
        step(0.15, "starting the video")
        try:
            report = video_render.render_video(
                rp.plan, originals, soundtrack, out,
                options=video_render.VideoOptions(width=width, height=height, fit="cover",
                                                  cover_x=float(short.get("crop_x", 0.5)), quality=quality),
                frames=(f0, f1), subtitles=cues, style=SHORT_STYLE, overlays=overlays,
                progress=lambda f, m: tell(0.15 + 0.83 * f, m[:1].lower() + m[1:]),
                is_cancelled=is_cancelled)
        except video_render.VideoRenderCancelled:
            raise planning.ExportStopped("the render was stopped") from None
        except video_render.VideoRenderError as exc:
            raise planning.PlanError(str(exc)) from exc
        except ValueError as exc:
            raise planning.PlanError(f"the short cannot be rendered: {exc}") from exc
        ok = True
    finally:
        if soundtrack is not None:
            soundtrack.unlink(missing_ok=True)
        if not ok:
            for d in made:  # folders made for this render, when nothing else is in them
                try:
                    d.rmdir()
                except OSError:
                    pass

    result = {
        "short_id": short_id,
        "number": number,
        "title": title,
        "hook": short.get("hook") or "",
        "folder": str(folder),
        "video": str(report.path),
        "file_name": report.path.name,
        "out_start": row["out_start"],
        "out_end": row["out_end"],
        "duration": _f(report.duration_s),
        "frames": report.frames,
        "width": report.width,
        "height": report.height,
        "fps": _f(Fraction(report.fps)),
        "size_bytes": report.path.stat().st_size,
        "quality": quality,
        "encoder": report.encoder,
        "elapsed": round(report.elapsed_s, 1),
        "crop_x": float(short.get("crop_x", 0.5)),
        "subtitles": lang if short.get("subtitles", True) else None,
        "cues": len(cues),
        "overlays": len(overlays),
        "left_out": ov_notes + sub_notes,
        "warnings": [{"code": "render", "message": m} for m in report.warnings],
        "fade_in_s": round(sound_info["fade_in_s"], 4),
        "fade_out_s": round(sound_info["fade_out_s"], 4),
        "peak_db": None if sound_info["peak_db"] == float("-inf") else round(sound_info["peak_db"], 1),
        "clipped": sound_info["clipped"],
        "rendered_at": time.time(),
        "key": render_key(layout, short, f0, f1, row["text"], planning.overlay_rows(rp), spoken),
        "tag": rp.tag,
    }
    with LOCK:
        data = load(reel_id)
        stored = next((s for s in data["shorts"] if s["id"] == short_id), None)
        before = (stored or short).get("render") or {}
        old = before.get("video")
        others = {(s.get("render") or {}).get("video") for s in data["shorts"] if s["id"] != short_id}
        if old and old != result["video"] and old not in others:
            try:
                old_path = Path(old)
                if old_path.parent == folder and old_path.suffix == ".mp4":
                    old_path.unlink(missing_ok=True)
            except OSError:
                pass
        for s in data["shorts"]:  # another short whose file had this name: that file is this one now
            if s["id"] != short_id and (s.get("render") or {}).get("video") == result["video"]:
                s["render"] = None
        if stored is not None:
            stored["render"] = result
        save(reel_id, data)
    tell(1.0, "done")
    return result


def render_all(reel_id: str, *, ids: list[str] | None = None, only_stale: bool = False, quality: str = "high",
               width: int = 1080, height: int = 1920, progress: ProgressFn | None = None,
               is_cancelled: Callable[[], bool] | None = None,
               on_step: Callable[[dict], None] | None = None) -> dict:
    """The shorts that are not hidden, one after the other, in playing order:
    all of them, or the ones named by `ids`; with `only_stale`, only those
    without an up-to-date file. A short that cannot be rendered is reported
    and the others go on; stopping stops all (the shorts already done stay).

    `on_step` is told where the run is, before each short, while it renders
    and at the end: {"ids": the shorts of the run, "index": the one being
    rendered (their number once all are done), "rendered": ids done,
    "failed": [{id, title, error}], "progress" and "message": of the short
    being rendered}."""
    rp = planning.build(reel_id)
    todo = rows(rp, load(reel_id))
    if ids is not None:
        asked = set(ids)
        todo = [r for r in todo if r["id"] in asked]
    shown = [r for r in todo if r["hidden"] is None]
    if only_stale:
        shown = [r for r in shown if not (r["render"] and r["render"]["exists"] and r["render"]["up_to_date"])]
    run_ids = [r["id"] for r in shown]
    done: list[dict] = []
    failed: list[dict] = []

    def step(index: int, f: float = 0.0, m: str = "") -> None:
        if on_step is not None:
            on_step({"ids": run_ids, "index": index, "rendered": [d["short_id"] for d in done],
                     "failed": list(failed), "progress": f, "message": m})

    for k, r in enumerate(shown):
        if is_cancelled is not None and is_cancelled():
            raise planning.ExportStopped("the render was stopped")

        def sub(f: float, m: str, k=k, r=r) -> None:
            step(k, f, m)
            if progress is not None:
                progress((k + f) / len(shown), f"{k + 1}/{len(shown)} “{r['title']}”: {m}")

        sub(0.0, "starting")
        try:
            done.append(render_short(reel_id, r["id"], quality=quality, width=width, height=height, progress=sub,
                                     is_cancelled=is_cancelled))
        except planning.ExportStopped:
            raise
        except (planning.PlanError, ShortsError, KeyError, sources.SourceError) as exc:
            msg = str(exc.detail) if isinstance(exc, sources.SourceError) else (
                str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc))
            failed.append({"id": r["id"], "title": r["title"], "error": msg})
        except Exception as exc:  # noqa: BLE001 - anything else (a full disk, ...): this short failed, the rest go on
            failed.append({"id": r["id"], "title": r["title"], "error": str(exc) or type(exc).__name__})
    step(len(shown), 1.0)
    if progress is not None:
        progress(1.0, f"{len(done)} shorts rendered" + (f", {len(failed)} failed" if failed else ""))
    return {"rendered": done, "failed": failed,
            "skipped": [{"id": r["id"], "title": r["title"], "reason": r["hidden"]} for r in todo if r["hidden"]]}


__all__ = [
    "Layout",
    "ShortsError",
    "Cancelled",
    "create_short",
    "delete_short",
    "load",
    "payload",
    "propose",
    "render_all",
    "render_short",
    "update_settings",
    "update_short",
]
