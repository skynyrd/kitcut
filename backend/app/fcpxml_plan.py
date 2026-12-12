"""Final Cut Pro export driven by the edit plan (``engine/plan.py``).

The older export (``fcpxml.build_reel_fcpxml``) cuts picture and sound together
on the frame nearest to each kept boundary, with hard audio joins. This one
writes what the edit plan decided: which frames every piece shows, where its
sound changes over and how long the crossfade at each join (seam) is, so that
what Final Cut plays needs no repair by hand.

Time in FCPXML (what this module relies on)
-------------------------------------------
* ``offset`` places an item on its parent's timeline. For a spine clip that
  is sequence time; it is a running sum of whole timeline frames here.
* ``start`` is the clip's own (local) time at its first frame. For an
  ``asset-clip`` local time is the asset's media time: the asset starts at
  the source's timecode (``t0`` frames), so source second ``x`` is local time
  ``t0 * fd + x``. ``duration`` is the length on the timeline (clips play at
  1x, so it is the same length in local time).
* A local time ``x`` of a clip plays at timeline position
  ``offset + (x - start)``.
* ``audioStart`` / ``audioDuration`` give the range of the clip's audio
  component in that same local time. The DTD says only "use 'audioStart' and
  'audioDuration' to define J/L cuts (i.e., split edits) on composite A/V
  clips"; together with the comment that ``start`` "defines a local timeline
  to schedule contained and anchored items", that makes the audio play on the
  timeline from ``offset + (audioStart - start)`` for ``audioDuration``:
  audio that starts before ``start`` is heard before the clip's picture (under
  the previous clip, a J cut), audio that ends after ``start + duration`` is
  heard after it (an L cut). Absent, they equal ``start`` / ``duration``.
  Where the audio of neighbouring spine clips overlaps, both play (that is
  what a split edit is), so two overlapping, faded sounds are a crossfade.
* Fades are ``adjust-volume > param name="amount" > fadeIn / fadeOut``, each
  with a ``duration``; ``adjust-volume`` must come before any connected item
  inside the clip. A fade is taken to run from the start (fadeIn) or to the
  end (fadeOut) of the clip's audio, i.e. of the audioStart/audioDuration
  range when there is one. The ``type`` written is ``easeIn`` for fade-ins and
  ``easeOut`` for fade-outs: these are the DTD's own defaults, written out so
  that no version's different default can change them. As far as can be told
  without Final Cut they are its default fade shape (+3 dB, equal power),
  which keeps the loudness steady when two different stretches of sound are
  crossfaded and makes the dip of a fade out / fade in pair as short as it can
  be; the import kit (``tools/fcp_import_kit.py``) asks which shape Final Cut
  shows.
* A connected clip (``lane`` not 0) is a child of a spine clip; its ``offset``
  is in the parent's *local* time, so a connected clip that begins at the
  parent's first frame has ``offset = parent start``. Its own ``start`` is
  its source time.

Times are exact fractions everywhere. Picture times are whole frames of the
timeline grid (``plan.seq_fd``: offsets, durations) or of the clip's own grid
(``start``). Sound times that fall between frames (the plan's ``delta``, the
crossfade overlap, fade lengths) are whole samples of the timeline's audio
rate, measured from the frame cut they belong to, and one rounded ``delta``
is used for both sides of a seam so that the two sounds meet exactly.

Sound
-----
``audio="clips"`` (default): every piece plays its own source sound, which
stays editable in Final Cut.

* ``fades=True, split_edits=False``: the sound is cut with the picture (the
  plan was made with ``subframe_audio=False``; a seam whose ``delta`` is not 0
  is exported at the picture cut and reported in the warnings, unless it
  carries a transition, which replaces the join anyway). Each side of a seam
  gets a fade of ``xfade / 2`` (at least 1 ms, at most half the piece).
* ``split_edits=True``: the audio seam sits at picture cut + ``delta``; each
  piece's sound runs ``xfade / 2`` past it on both sides and fades over the
  ``xfade`` they overlap, so the two sounds crossfade exactly as the plan
  says. Without fades there is no overlap (two unfaded sounds would just play
  on top of each other): the sound is cut hard at picture cut + ``delta``.
* ``fades=False, split_edits=False``: plain cuts, as the older export.

``audio="rendered"``: every spine piece is picture only (``srcEnable="video"``)
and carries one connected clip (lane -1) of the soundtrack kitcut rendered
from the same plan, covering exactly that piece's range on the timeline. The
soundtrack is as long as the plan's timeline, so piece ``i``'s stretch ends
at the plan position of the piece's planned end and starts at that of its
first frame shown; neighbouring pieces play it without gap or overlap, and
moving a piece in Final Cut moves its sound with it.

Subtitles and transitions
-------------------------
As in the older export: titles (or captions) hang off the pieces they overlap
on the timeline grid, clamped inside their piece; a Slide transition with its
audio crossfade and the swipe sound go at clip junctions (unless the junction
was switched off) and at cuts the user opted in, with half the transition
trimmed off both pieces so that the transition slides over kept material. A
subtitle overlaps a piece where its words overlap the piece's planned
picture; with the older export's cut points this gives the same titles,
except that with mixed frame rates a title running over a piece's edge now
ends exactly on it. A seam with a transition gets no fades and no split edit:
the transition crossfades the sound itself.

Given the reel's built subtitles of one language (``titles``), every cue is
one title instead: its lines as the title's text, from the timeline frame
that shows the cue's first frame to the one where it ends. A time of the plan
is placed through the piece that shows it: where no transition trims a piece
that is the same time, and each transition, which trims half its length from
both pieces, moves what follows it earlier by what it trims; a cue time on
trimmed frames goes to the cut. The title hangs off the piece that shows its
first frame. A cue that runs over a cut into the next piece stays one title
reaching past its parent's end (a connected item may; it moves with the
piece it starts in) rather than two titles split at the cut: it is on screen
once, for its whole time, and is edited in one place. Titles never overlap
in their lane: the placing keeps the cues' order, and a cue that would start
before the one before it has ended starts when that one ends. A cue without
text (not translated yet) and one that lies entirely on trimmed frames are
left out and counted in a warning.

Which cut a seam inside one clip belongs to differs from the older export in
one case. The older export gives a seam the transition of an opted-in cut
only when the kept interval ends exactly where that cut starts. Here the seam
takes it when the cut starts anywhere in the removed gap between the two
pieces' kept intervals. So when removed words swallow the start of an
opted-in cut (say words removed from 4.131 to 5.355 s around a cut from 4.166
to 4.313 s), the older export drops the transition and this one keeps it, as
the user asked for a transition at that point of the edit.

A piece starts on its clip's frame grid and lasts whole timeline frames. With
mixed frame rates the first in point that the half-transition before a piece
allows does not always let it end on its planned cut: whole timeline frames
from there may stop up to a frame short. The end of a piece is a planned seam
(where the next piece's picture and sound take over), so it is kept and the
head under the transition gives instead: the piece takes the first in point
on its grid, at or after the half-transition, from which it ends on the
planned cut (less half of a following transition) to within 1 ms, looking at
most 0.25 s and a third of the piece further in. Where the grids are
multiples of a common step (25 fps footage on a 30 fps timeline: 5 frames of
1/25 s are 6 of 1/30 s) this is exact; for nearly equal rates (29.97 on 30)
the first in point already ends a tenth of a millisecond off. When no in point
within reach fits (24 fps footage on a 25 fps timeline needs a whole second),
the piece keeps the first in point, ends on the last whole timeline frame
before its cut, and a ``transition_shift`` warning says how much it loses.

In "rendered" mode the spine pieces have no sound for that crossfade to work
on, so the soundtrack pieces do it: the outgoing piece's soundtrack continues
half a transition past its cut (exactly the frames its picture still shows
inside the transition, so it stays in sync) and fades out there while the
incoming piece's soundtrack fades in over its first half-transition. The
soundtrack under the trimmed frames is otherwise skipped, as the picture
skips them. Over that half-transition two soundtrack pieces overlap on the
timeline (Final Cut may draw one a lane lower); the swipe sound moves to lane
-2 so as not to sit on the soundtrack's lane. Each soundtrack piece is placed
by its end, the plan position of its piece's planned end, so that the pieces
on both sides of every seam without a transition abut exactly; it is in sync
with its picture to within the 1 ms the piece's end may be off (by the
amount a ``transition_shift`` warning gives, if any).

Known and guessed
-----------------
From Apple's DTD (1.10) and its comments: the attributes and element order
used here, the fade types and their defaults, that audioStart/audioDuration
make J/L cuts, that an anchored item's offset is in its parent's timeline,
that a transition overlaps the end of one item and the start of the next.
Not stated there and so still to be confirmed in Final Cut (the import kit
asks): that audioStart/audioDuration are in the clip's local time like
``start`` (the reading above), that fades are measured from the edges of the
split audio, which fade curve easeIn/easeOut are, whether sub-frame audio
times survive the import or are moved onto frames, and how picture-only
pieces with connected soundtrack pieces behave when edited.

Warnings
--------
``export_reel_from_plan`` returns the document and a list of
``ExportWarning``: ``delta_not_expressed`` (seams whose sub-frame offset this
mode cannot write), ``fade_clamped`` (crossfades longer than half a piece
allows), ``past_media_end`` (pieces shortened to the last video frame),
``audio_past_media`` (split sound cut at the media's edge),
``transition_shift`` (pieces after a transition that end before their planned
cut, with how much each loses), ``soundtrack_length`` (the soundtrack is
not as long as the timeline), ``subtitles_without_text`` and
``subtitles_on_trimmed_frames`` (cues left out, see above).
"""
from __future__ import annotations

import bisect
import math
import struct
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

from . import fcpxml as fx
from . import ffmpeg_utils
from .engine import plan as P
from .fcpxml import (
    AUDIO_XFADE_UID,
    SLIDE_EFFECT_UID,
    TRANSITION_FRAMES,
    ClipGrid,
    _frame_s,
    _nearest,
    _render_asset_clip,
    _render_sfx_child,
    _render_transition,
    _segment_text,
    _seq_audio_rate,
    _subtitle_lines,
    _subtitle_piece,
    _tf,
    _to_frames,
    clip_grid,
    escape,
)
from .models import Project, Reel

__all__ = [
    "ClipGrid",
    "ExportOptions",
    "ExportWarning",
    "PlanExport",
    "TitleCue",
    "TitleTrack",
    "build_reel_fcpxml_from_plan",
    "clip_grid",
    "export_reel_from_plan",
]

AUDIO_MODES = ("clips", "rendered")
MIN_FADE_S = Fraction(1, 1000)  # shortest fade written: below this a fade is a click itself
SOUNDTRACK_LANE = -1
DELTA_EPS = 1e-9  # a seam's delta counts as non-zero above this (seconds)
# A cut the user opted into a transition for marks the seam whose removed gap
# (between the two pieces' kept intervals) it begins in, with this much slack
# in seconds; the older export matched the kept end to the cut start the same way.
CUT_MATCH_EPS = 1e-4
# A piece after a transition may start this much later than the transition
# needs (and never more than a third of the piece) so that it can still end on
# its planned cut; it then ends within END_TOL of it.
MAX_HEAD_SHIFT = Fraction(1, 4)
END_TOL = Fraction(1, 1000)


@dataclass(frozen=True)
class ExportOptions:
    # "clips": each piece plays its own source sound (stays editable in Final Cut);
    # "rendered": picture-only pieces + kitcut's rendered soundtrack attached piece by piece
    audio: str = "clips"
    fades: bool = True            # audio fade-out/fade-in at each seam ("clips" mode)
    split_edits: bool = False     # "clips" mode: express delta and the crossfade overlap with audioStart/audioDuration
    subtitle_mode: str = "title"  # as in the older export ("title" or captions)
    transitions: bool = True      # Slide + swipe sound at clip junctions and opted-in cuts
    version: str = "1.9"          # root version attribute to declare


DEFAULT_OPTIONS = ExportOptions()


@dataclass
class ExportWarning:
    """Something the export could not do exactly as the plan says.

    ``code`` is stable for programs. ``items`` are indices into ``plan.seams``
    for ``delta_not_expressed`` and ``fade_clamped``, into ``plan.segments``
    for ``past_media_end``, ``audio_past_media`` and ``transition_shift``,
    empty otherwise. ``amounts`` go with ``items`` for ``transition_shift``:
    how many seconds before its planned cut each piece's picture ends."""

    code: str
    message: str
    items: list[int] = field(default_factory=list)
    amounts: list[float] = field(default_factory=list)

    def __str__(self) -> str:
        return self.message


@dataclass
class PlanExport:
    xml: str
    warnings: list[ExportWarning]
    titles: int = 0  # subtitle items written (titles or captions)


@dataclass(frozen=True)
class TitleCue:
    """One subtitle, shown from ``start`` to ``end`` (seconds of the plan's
    timeline, which is the finished video's). No lines: no text yet."""

    start: Fraction
    end: Fraction
    lines: tuple[str, ...]


@dataclass(frozen=True)
class TitleTrack:
    """The subtitles of one language, in order, to write as titles."""

    lang: str
    cues: tuple[TitleCue, ...] = ()


def build_reel_fcpxml_from_plan(
    reel: Reel,
    clips: list[tuple[Project, Path]],
    plan: P.EditPlan,
    options: ExportOptions = DEFAULT_OPTIONS,
    *,
    soundtrack: Path | None = None,
    titles: TitleTrack | None = None,
) -> str:
    """The FCPXML document for ``plan`` (see ``export_reel_from_plan`` for the
    warnings)."""
    return export_reel_from_plan(reel, clips, plan, options, soundtrack=soundtrack, titles=titles).xml


# ── small exact helpers ─────────────────────────────────────────────────────

def _ts(t: Fraction) -> str:
    """Exact seconds -> FCPXML time ('3/50s', '4s')."""
    t = Fraction(t)
    return f"{t.numerator}s" if t.denominator == 1 else f"{t.numerator}/{t.denominator}s"


def _round_to(x: Fraction, rate: int) -> Fraction:
    """Nearest whole sample (half up, like the frame rounding)."""
    return Fraction(_nearest(Fraction(x) * rate), rate)


def _floor_to(x: Fraction, rate: int) -> Fraction:
    return Fraction(math.floor(Fraction(x) * rate), rate)


def _ceil_to(x: Fraction, rate: int) -> Fraction:
    return Fraction(math.ceil(Fraction(x) * rate), rate)


def _fade_xml(fade_in: Fraction, fade_out: Fraction) -> str:
    inner = []
    if fade_in > 0:
        inner.append(f'                <fadeIn type="easeIn" duration="{_ts(fade_in)}"/>')
    if fade_out > 0:
        inner.append(f'                <fadeOut type="easeOut" duration="{_ts(fade_out)}"/>')
    return (
        "            <adjust-volume>\n"
        '              <param name="amount">\n'
        + "\n".join(inner)
        + "\n              </param>\n"
        "            </adjust-volume>"
    )


def _wav_info(path: Path) -> tuple[int, int, int] | None:
    """(sample rate, channels, samples) from a RIFF/WAVE header, or None.

    Reads the chunks itself so that float and extensible WAVs work too."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            rate = channels = block = None
            while True:
                ch = f.read(8)
                if len(ch) < 8:
                    return None
                cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
                if cid == b"fmt ":
                    body = f.read(size)
                    _fmt, channels, rate, _bps, block = struct.unpack("<HHIIH", body[:14])
                    if size % 2:
                        f.read(1)
                elif cid == b"data":
                    if not rate or not block:
                        return None
                    return rate, channels, size // block
                else:
                    f.seek(size + (size % 2), 1)
    except (OSError, struct.error):
        return None


def _soundtrack_meta(path: Path) -> tuple[int, int, Fraction | None]:
    """(rate, channels, exact duration or None) of the rendered soundtrack."""
    info = _wav_info(path)
    if info:
        rate, channels, n = info
        return rate, channels, Fraction(n, rate)
    meta = ffmpeg_utils.probe(path)
    rate = meta.get("audio_rate") or 48000
    dur = meta.get("duration")
    return rate, 2, (Fraction(dur) if dur else None)


class _Subs:
    """A clip's transcript segments, searchable by source time."""

    def __init__(self, project: Project):
        order = sorted(range(len(project.segments)), key=lambda i: project.segments[i].start)
        self.segs = project.segments
        self.order = order
        self.starts = [project.segments[i].start for i in order]
        run, self.max_end = float("-inf"), []
        for i in order:
            run = max(run, project.segments[i].end)
            self.max_end.append(run)

    def overlapping(self, lo: Fraction, hi: Fraction) -> list[int]:
        """Indices (in the project's own order) of segments that may overlap
        [lo, hi] (a superset; callers check exactly)."""
        j = bisect.bisect_left(self.starts, float(hi) + 1e-9)
        out = []
        lo_f = float(lo) - 1e-9
        while j > 0 and self.max_end[j - 1] > lo_f:
            j -= 1
            out.append(self.order[j])
        out.sort()
        return out


def _trim_for_transitions(*, head: Fraction, end: Fraction, cd: Fraction, sd: Fraction,
                          reach: Fraction, last: Fraction) -> tuple[int, int, Fraction]:
    """First source frame (clip grid) and length (timeline frames) of a piece
    that may show nothing before ``head`` and should end at ``end`` (source
    seconds), and how much earlier than ``end`` it ends when that cannot be
    done (0 when it can).

    A piece starts on its clip's frame grid and lasts whole timeline frames.
    Its end is a planned seam, where the next piece's picture and sound take
    over, so it is the end that is kept; where a transition covers the head,
    the head gives. The first in point at or after ``head`` from which whole
    timeline frames reach ``end`` to within END_TOL is taken, looking at most
    ``reach`` further in, and the piece may not reach past ``last`` (the media
    the next transition still needs). On equal grids, and whenever no
    transition precedes the piece, the very first in point is exact. When no
    in point fits, the piece starts at the first one and ends on the last
    whole timeline frame before ``end``."""
    first = math.ceil(head / cd)
    f = first
    while f == first or f * cd - head <= reach:
        rest = end - f * cd
        length = math.floor(rest / sd + Fraction(1, 2))
        if length >= 1 and abs(rest - length * sd) <= END_TOL and f * cd + length * sd <= last:
            return f, length, Fraction(0)
        f += 1
    length = max(1, math.floor((end - first * cd) / sd))
    return first, length, end - first * cd - length * sd


@dataclass
class _Piece:
    """One spine clip as exported (after transition trims)."""

    k: int                 # segment index
    clip_idx: int
    grid: ClipGrid
    in_f: int              # first source frame shown (clip grid, without t0)
    length: int            # timeline frames
    pos: int               # timeline offset, frames
    plan_pos: Fraction     # plan timeline position of the segment's first frame (before trims), seconds
    p_in: Fraction         # the segment's untrimmed picture, source seconds
    p_out: Fraction
    name: str
    children: list[str] = field(default_factory=list)
    attrs: str = ""


def export_reel_from_plan(
    reel: Reel,
    clips: list[tuple[Project, Path]],
    plan: P.EditPlan,
    options: ExportOptions = DEFAULT_OPTIONS,
    *,
    soundtrack: Path | None = None,
    titles: TitleTrack | None = None,
) -> PlanExport:
    """Write ``plan`` as one Final Cut project (see the module docstring).

    ``clips`` are the reel's clips in reel order with their source files; the
    first one sets the timeline's frame grid and audio rate, as in the older
    export. ``titles``: one title per cue of these subtitles (none for an
    empty track); left out, the titles are the clips' transcript segments, as
    in the older export. Raises ``ValueError`` when the plan does not fit these clips (an
    unknown clip, another frame grid than ``clip_grid`` gives, a broken plan,
    a piece entirely past its media) or when "rendered" mode has no
    soundtrack. Everything that is exported but not exactly as planned is
    listed in the returned warnings."""
    if not clips:
        raise ValueError("reel has no videos to export")
    if not plan.segments:
        raise ValueError("the edit plan has no pieces")
    if options.audio not in AUDIO_MODES:
        raise ValueError(f"unknown audio mode {options.audio!r}")
    rendered = options.audio == "rendered"
    if rendered and soundtrack is None:
        raise ValueError('audio="rendered" needs the rendered soundtrack')

    warnings: list[ExportWarning] = []
    grids = [clip_grid(c, src) for c, src in clips]
    by_id = {c.id: i for i, (c, _src) in enumerate(clips)}
    seq_fd = grids[0].fd
    if tuple(plan.seq_fd) != seq_fd:
        raise ValueError(f"plan timeline grid {plan.seq_fd} is not the reel's {seq_fd}")
    for s in plan.segments:
        if s.clip_id not in by_id:
            raise ValueError(f"plan uses clip {s.clip_id!r}, which is not in the reel")
    for cid in {s.clip_id for s in plan.segments}:
        if tuple(plan.fds.get(cid, ())) != grids[by_id[cid]].fd:
            raise ValueError(f"plan frame grid of clip {cid!r} is not {grids[by_id[cid]].fd}")
    bad = P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd, plan.params)
    if bad:
        raise ValueError("edit plan is not sound: " + "; ".join(bad[:5]))

    segs = plan.segments
    nseg = len(segs)
    sd = _frame_s(seq_fd)
    seq_audio_rate = clips[0][0].audio_rate or 48000
    rate = int(seq_audio_rate)
    use_title = options.subtitle_mode == "title"
    seam_after: dict[int, tuple[int, P.Seam]] = {m.left: (j, m) for j, m in enumerate(plan.seams)}

    # ── which seams carry a transition (same rules as the older export) ──
    half = TRANSITION_FRAMES // 2
    trans = [False] * max(0, nseg - 1)  # trans[i]: transition between segs i and i+1
    if options.transitions:
        disabled = set(reel.disabled_junctions)
        for i in range(nseg - 1):
            a, b = segs[i], segs[i + 1]
            # enough frames that each piece can give a half-transition handle and stay > 0
            if a.n < 2 * TRANSITION_FRAMES or b.n < 2 * TRANSITION_FRAMES:
                continue
            if a.clip_id != b.clip_id:  # clip junction: on unless switched off
                trans[i] = a.clip_id not in disabled
            else:  # cut inside a clip: only when the user opted in on a cut in this gap
                # The gap is what was removed between the two kept intervals the
                # pieces came from; pieces of one kept interval have none.
                gap_lo, gap_hi = a.src_end, b.src_start
                if gap_hi + CUT_MATCH_EPS < gap_lo:
                    continue
                clip = clips[by_id[a.clip_id]][0]
                trans[i] = any(
                    c.transition and gap_lo - CUT_MATCH_EPS <= c.start <= gap_hi + CUT_MATCH_EPS
                    for c in clip.cuts
                )

    # ── pieces on the timeline ──
    pieces: list[_Piece] = []
    pos = 0
    plan_pos = Fraction(0)
    jcount: dict[int, int] = {}
    past_end: list[int] = []
    shifted: list[tuple[int, Fraction]] = []  # (segment, how much earlier than planned it ends)
    for k, seg in enumerate(segs):
        ci = by_id[seg.clip_id]
        g = grids[ci]
        cd = _frame_s(g.fd)
        n = seg.n
        in_s0 = seg.v_in * cd
        media_end = g.n_frames * cd
        if in_s0 + n * sd > media_end:  # never reach past the last real frame
            n = math.floor((media_end - in_s0) / sd)
            if n <= 0:
                raise ValueError(f"segment {k} starts at or after the last frame of {seg.clip_id!r}")
            past_end.append(k)
        out_s0 = in_s0 + n * sd
        tl = half if k > 0 and trans[k - 1] else 0
        tr = half if k < nseg - 1 and trans[k] else 0
        # Transition handles: half a transition comes off each side that has
        # one. Without a transition on the left this is exact on any grids.
        in_f, length, short = _trim_for_transitions(
            head=in_s0 + tl * sd, end=out_s0 - tr * sd, cd=cd, sd=sd,
            reach=min(MAX_HEAD_SHIFT, n * sd / 3), last=media_end - tr * sd)
        if short:
            shifted.append((k, short))
        jn = jcount.get(ci, 0) + 1
        jcount[ci] = jn
        pieces.append(_Piece(k=k, clip_idx=ci, grid=g, in_f=in_f, length=length, pos=pos,
                             plan_pos=plan_pos, p_in=in_s0, p_out=out_s0,
                             name=f"{escape(clips[ci][0].name)} {jn}"))
        pos += length
        plan_pos += seg.n * sd
    if past_end:
        warnings.append(ExportWarning(
            "past_media_end",
            f"{len(past_end)} piece(s) reached past the last video frame and were shortened",
            past_end))
    if shifted:
        warnings.append(ExportWarning(
            "transition_shift",
            f"{len(shifted)} piece(s) after a transition end before their planned cut (no in point "
            "near the transition lets a clip of another frame rate end on it): "
            + ", ".join(f"piece {k + 1} by {float(s) * 1000:.1f} ms" for k, s in shifted),
            [k for k, _s in shifted],
            [float(s) for _k, s in shifted]))

    # ── sound ──
    if rendered:
        _soundtrack_children(pieces, trans, sd, half, soundtrack)
    else:
        _clip_sound(pieces, seam_after, trans, sd, rate, options, warnings,
                    silent={i for i, (c, _src) in enumerate(clips) if c.audio_rate is None})

    # ── subtitles: on the timeline grid, on the piece that carries them ──
    if titles is not None:
        attached = _cue_titles(pieces, titles, seq_fd, use_title, plan_pos, warnings)
    else:
        attached = _segment_titles(pieces, clips, seq_fd, use_title)
    for i, pc in enumerate(pieces):
        # connected items after adjust-volume (DTD order), subtitles first
        vol = [c for c in pc.children if c.lstrip().startswith("<adjust-volume")]
        rest = [c for c in pc.children if not c.lstrip().startswith("<adjust-volume")]
        pc.children = vol + attached.get(i, []) + rest
    n_titles = sum(len(v) for v in attached.values())

    # ── transitions and swipe sounds ──
    sfx_src = fx._sfx_source() if options.transitions else None
    sfx_dur_str = sfx_rate = sfx_url = None
    if sfx_src is not None:
        sfx_meta = ffmpeg_utils.probe(sfx_src)
        sfx_rate = sfx_meta.get("audio_rate") or 44100
        sfx_dur_str = _tf(max(1, _to_frames(sfx_meta.get("duration") or 0.0, seq_fd)), seq_fd)
        sfx_url = "file://" + quote(str(sfx_src.resolve()))
    transition_before: dict[int, str] = {}
    used_transition = used_sfx = False
    for i in range(nseg - 1):
        if not trans[i]:
            continue
        transition_before[i + 1] = _render_transition(pieces[i + 1].pos - half, seq_fd)
        used_transition = True
        if sfx_src is not None:
            left = pieces[i]
            rec = {"t0": left.grid.t0, "in_frames": left.in_f, "fd": left.grid.fd, "len_frames": left.length}
            left.children.append(_render_sfx_child(rec, half, seq_fd, sfx_dur_str,
                                                   lane=SOUNDTRACK_LANE - 1 if rendered else -1))
            used_sfx = True

    spine_parts: list[str] = []
    for pc in pieces:
        if pc.k in transition_before:
            spine_parts.append(transition_before[pc.k])
        g = pc.grid
        open_tag = (
            f'          <asset-clip ref="a{pc.clip_idx}" name="{pc.name}" '
            f'offset="{_tf(pc.pos, seq_fd)}" start="{_tf(g.t0 + pc.in_f, g.fd)}" '
            f'duration="{_tf(pc.length, seq_fd)}" tcFormat="{g.tcfmt}"{pc.attrs}'
        )
        spine_parts.append(_render_asset_clip(open_tag, pc.children))

    # ── resources ──
    resources: list[str] = []
    for idx, ((clip, src), g) in enumerate(zip(clips, grids)):
        if clip.audio_rate is None:  # an original without a sound stream: no audio here either
            sound = f'hasAudio="0" format="f{idx}"'
        else:
            sound = (f'hasAudio="1" format="f{idx}" audioSources="1" audioChannels="2" '
                     f'audioRate="{clip.audio_rate or 48000}"')
        resources.append(
            f'    <format id="f{idx}" name="FFVideoFormatRateUndefined" '
            f'frameDuration="{g.fd[0]}/{g.fd[1]}s" width="{clip.width or 1920}" '
            f'height="{clip.height or 1080}" colorSpace="1-1-1 (Rec. 709)"/>\n'
            f'    <asset id="a{idx}" name="{escape(clip.name)}" start="{_tf(g.t0, g.fd)}" '
            f'duration="{_tf(g.n_frames, g.fd)}" hasVideo="1" {sound}>\n'
            f'      <media-rep kind="original-media" src="{"file://" + quote(str(src.resolve()))}"/>\n'
            "    </asset>\n"
        )
    if use_title and (titles is None or n_titles):
        resources.append(
            '    <effect id="r3" name="Basic Title" '
            'uid=".../Titles.localized/Bumper:Opener.localized/'
            'Basic Title.localized/Basic Title.moti"/>\n'
        )
    if used_transition:
        resources.append(
            f'    <effect id="rSlide" name="Slide" uid="{SLIDE_EFFECT_UID}"/>\n'
            f'    <effect id="rAudX" name="Audio Crossfade" uid="{AUDIO_XFADE_UID}"/>\n'
        )
    if used_sfx:
        resources.append(
            '    <format id="rSfxF" name="FFVideoFormatRateUndefined"/>\n'
            f'    <asset id="rSfx" name="Air Swipe 05" start="0s" '
            f'duration="{sfx_dur_str}" hasAudio="1" audioSources="1" '
            f'audioChannels="2" audioRate="{sfx_rate}">\n'
            f'      <media-rep kind="original-media" src="{sfx_url}"/>\n'
            "    </asset>\n"
        )
    if rendered:
        resources.append(_soundtrack_resource(soundtrack, plan_pos, warnings))

    seq_tcfmt = grids[0].tcfmt
    return PlanExport(
        xml=(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<!DOCTYPE fcpxml>\n"
            f'<fcpxml version="{escape(options.version)}">\n'
            "  <resources>\n"
            f"{''.join(resources)}"
            "  </resources>\n"
            "  <library>\n"
            '    <event name="kitcut">\n'
            f'      <project name="{escape(reel.name)} (kitcut)">\n'
            f'        <sequence format="f0" tcStart="0s" tcFormat="{seq_tcfmt}" '
            f'audioLayout="stereo" audioRate="{_seq_audio_rate(seq_audio_rate)}">\n'
            "          <spine>\n"
            f"{chr(10).join(spine_parts)}\n"
            "          </spine>\n"
            "        </sequence>\n"
            "      </project>\n"
            "    </event>\n"
            "  </library>\n"
            "</fcpxml>\n"
        ),
        warnings=warnings,
        titles=n_titles,
    )


def _segment_titles(pieces: list[_Piece], clips: list[tuple[Project, Path]], seq_fd: tuple[int, int],
                    use_title: bool) -> dict[int, list[str]]:
    """The older export's titles, by piece index: each transcript segment the
    piece's planned picture overlaps, clamped inside the piece."""
    sd = _frame_s(seq_fd)
    style_id = 0
    subs_by_clip: dict[int, _Subs] = {}
    out: dict[int, list[str]] = {}
    for i, pc in enumerate(pieces):
        clip = clips[pc.clip_idx][0]
        index = subs_by_clip.get(pc.clip_idx)
        if index is None:
            index = subs_by_clip[pc.clip_idx] = _Subs(clip)
        cd = _frame_s(pc.grid.fd)
        t0_s = pc.grid.t0 * cd
        lo = math.ceil((t0_s + pc.in_f * cd) / sd)
        hi = math.floor((t0_s + pc.in_f * cd + pc.length * sd) / sd)
        lang = clip.language or "en"
        subs = []
        for si in index.overlapping(pc.p_in, pc.p_out):
            sg = clip.segments[si]
            ov_s = max(Fraction(sg.start), pc.p_in)
            ov_e = min(Fraction(sg.end), pc.p_out)
            if ov_e <= ov_s:
                continue
            text = _segment_text(sg)
            if not text:
                continue
            a = max(_nearest((t0_s + ov_s) / sd), lo)
            b = min(_nearest((t0_s + ov_e) / sd), hi)
            if b <= a:
                continue
            style_id += 1
            subs.append(_subtitle_piece(use_title, lang, style_id, _tf(a, seq_fd), _tf(b - a, seq_fd), text))
        out[i] = subs
    return out


def _cue_titles(pieces: list[_Piece], track: TitleTrack, seq_fd: tuple[int, int], use_title: bool,
                plan_end: Fraction, warnings: list[ExportWarning]) -> dict[int, list[str]]:
    """One title per cue of ``track``, by the index of the piece it hangs off
    (see the module docstring). ``plan_end`` is the plan timeline's length."""
    sd = _frame_s(seq_fd)
    plan_starts = [pc.plan_pos for pc in pieces]
    starts = [pc.pos for pc in pieces]

    def frame(t: Fraction, end: bool) -> int:
        """The timeline frame where plan time ``t`` is shown, through the piece
        that shows it (for an end: the moment before it), on that piece."""
        t = min(max(t, Fraction(0)), plan_end)
        k = max(0, (bisect.bisect_left if end else bisect.bisect_right)(plan_starts, t) - 1)
        pc = pieces[k]
        x = pc.pos * sd + (pc.p_in - pc.in_f * _frame_s(pc.grid.fd)) + (t - pc.plan_pos)
        return min(max(_nearest(x / sd), pc.pos), pc.pos + pc.length)

    out: dict[int, list[str]] = {}
    written = no_text = trimmed = 0
    last_end = 0
    for cue in track.cues:
        lines = [ln.strip() for ln in cue.lines if ln.strip()]
        if not lines:
            no_text += 1
            continue
        a = max(frame(Fraction(cue.start), False), last_end)
        b = frame(Fraction(cue.end), True)
        if b <= a:
            trimmed += 1
            continue
        k = bisect.bisect_right(starts, a) - 1
        pc = pieces[k]
        local = (pc.grid.t0 + pc.in_f) * _frame_s(pc.grid.fd) + (a - pc.pos) * sd
        written += 1
        out.setdefault(k, []).append(_subtitle_lines(
            use_title, track.lang, written, _ts(local), _tf(b - a, seq_fd), " ".join(lines), "\n".join(lines),
            len(lines)))
        last_end = b
    if no_text:
        warnings.append(ExportWarning(
            "subtitles_without_text",
            f"{no_text} of {len(track.cues)} subtitles have no text yet (not translated) and were left out"))
    if trimmed:
        warnings.append(ExportWarning(
            "subtitles_on_trimmed_frames",
            f"{trimmed} subtitle(s) lie entirely on frames that transitions trim away and were left out"))
    return out


def _clip_sound(pieces: list[_Piece], seam_after: dict[int, tuple[int, P.Seam]], trans: list[bool],
                sd: Fraction, rate: int, options: ExportOptions, warnings: list[ExportWarning],
                silent: frozenset[int] | set[int] = frozenset()) -> None:
    """Fades and split edits for "clips" mode (see the module docstring).
    Pieces of the clips in ``silent`` (by index: originals without a sound
    stream) have no sound to fade or to move: they get neither."""
    nseg = len(pieces)
    min_fade = _ceil_to(MIN_FADE_S, rate)
    split, fades = options.split_edits, options.fades
    # split edits, per seam (by left segment): the rounded delta and half the overlap
    delta_q: dict[int, Fraction] = {}
    ext: dict[int, Fraction] = {}
    dropped: list[int] = []      # seams whose delta is not expressed
    clamped: set[int] = set()    # seams whose fades were shortened
    outside: list[int] = []      # pieces whose sound would reach outside the media
    for i in range(nseg - 1):
        j, m = seam_after[i]
        if trans[i]:
            continue  # the transition crossfades the sound itself
        if not split:
            if abs(m.delta) > DELTA_EPS:
                dropped.append(j)
            continue
        delta_q[i] = _round_to(Fraction(m.delta), rate)
        ext[i] = Fraction(0)
        if fades:
            e = max(_round_to(Fraction(m.xfade) / 2, rate), _ceil_to(min_fade / 2, rate))
            # a fade (twice the overlap) takes at most half of either piece
            cap = _floor_to(min(pieces[i].length, pieces[i + 1].length) * sd / 4, rate)
            if e > cap:
                e = cap
                clamped.add(j)
            ext[i] = e

    for pc in pieces:
        if pc.clip_idx in silent:
            continue
        k = pc.k
        g = pc.grid
        cd = _frame_s(g.fd)
        start = (g.t0 + pc.in_f) * cd  # local time of the first frame
        dur = pc.length * sd
        left = k > 0 and not trans[k - 1]
        right = k < nseg - 1 and not trans[k]
        fade_in = fade_out = Fraction(0)
        if split:
            a0 = start + (delta_q[k - 1] - ext[k - 1] if left else 0)
            a1 = start + dur + (delta_q[k] + ext[k] if right else 0)
            lo, hi = g.t0 * cd, (g.t0 + g.n_frames) * cd  # the media
            if a0 < lo or a1 > hi:
                a0, a1 = max(a0, lo), min(a1, hi)
                outside.append(k)
            if fades:
                fade_in = 2 * ext[k - 1] if left else Fraction(0)
                fade_out = 2 * ext[k] if right else Fraction(0)
                cap = _floor_to((a1 - a0) / 2, rate)
                if fade_in > cap:
                    fade_in = cap
                    clamped.add(seam_after[k - 1][0])
                if fade_out > cap:
                    fade_out = cap
                    clamped.add(seam_after[k][0])
            if (a0, a1) != (start, start + dur):
                pc.attrs = f' audioStart="{_ts(a0)}" audioDuration="{_ts(a1 - a0)}"'
        elif fades:
            cap = _floor_to(dur / 2, rate)
            if left:
                j, m = seam_after[k - 1]
                fade_in = max(_round_to(Fraction(m.xfade) / 2, rate), min_fade)
                if fade_in > cap:
                    fade_in = cap
                    clamped.add(j)
            if right:
                j, m = seam_after[k]
                fade_out = max(_round_to(Fraction(m.xfade) / 2, rate), min_fade)
                if fade_out > cap:
                    fade_out = cap
                    clamped.add(j)
        if fade_in > 0 or fade_out > 0:
            pc.children.append(_fade_xml(fade_in, fade_out))

    if dropped:
        warnings.append(ExportWarning(
            "delta_not_expressed",
            f"{len(dropped)} seam(s) have a sub-frame sound offset that this mode does not express; "
            "their sound is cut with the picture (export with split edits to keep it)",
            dropped))
    if clamped:
        warnings.append(ExportWarning(
            "fade_clamped",
            f"{len(clamped)} seam(s) had a crossfade longer than half a piece allows; shortened",
            sorted(clamped)))
    if outside:
        warnings.append(ExportWarning(
            "audio_past_media",
            f"{len(outside)} piece(s) would play sound from outside the media; cut at the media edge",
            outside))


def _soundtrack_children(pieces: list[_Piece], trans: list[bool], sd: Fraction, half: int,
                         soundtrack: Path) -> None:
    """Picture-only spine pieces, each carrying its stretch of the soundtrack."""
    nseg = len(pieces)
    name = escape(soundtrack.stem)
    for pc in pieces:
        k = pc.k
        g = pc.grid
        cd = _frame_s(g.fd)
        local_start = (g.t0 + pc.in_f) * cd
        dur = pc.length * sd
        fade_in = fade_out = Fraction(0)
        if k < nseg - 1 and trans[k]:
            # sound of the frames this picture still shows inside the transition
            dur += half * sd
            fade_out = half * sd
        if k > 0 and trans[k - 1]:
            fade_in = half * sd
        # The soundtrack plays the plan's timeline. Each piece's stretch ends
        # at the plan position of the segment's end (its cut, or the middle of
        # the transition after it), which is where the next piece's stretch
        # begins unless a transition trimmed that one's head; so the stretches
        # on both sides of every seam without a transition abut exactly. The
        # piece's picture ends there too (to within END_TOL; a
        # transition_shift warning names the exceptions), so this is also the
        # plan position of its first exported frame, (in_f - v_in) source
        # frames after the segment's.
        snd_start = pc.plan_pos + (pc.p_out - pc.p_in) - dur
        tag = (
            f'            <asset-clip ref="rSnd" lane="{SOUNDTRACK_LANE}" offset="{_ts(local_start)}" '
            f'name="{name} {k + 1}" start="{_ts(snd_start)}" duration="{_ts(dur)}" '
            'format="rSndF" audioRole="dialogue"'
        )
        if fade_in or fade_out:
            vol = "\n".join("  " + line for line in _fade_xml(fade_in, fade_out).split("\n"))
            pc.children.append(tag + ">\n" + vol + "\n            </asset-clip>")
        else:
            pc.children.append(tag + "/>")
        pc.attrs = ' srcEnable="video"'


def _soundtrack_resource(soundtrack: Path, total: Fraction, warnings: list[ExportWarning]) -> str:
    rate, channels, length = _soundtrack_meta(soundtrack)
    if length is None or abs(length - total) > Fraction(1, rate):
        got = "unknown" if length is None else f"{float(length):.6f} s"
        warnings.append(ExportWarning(
            "soundtrack_length",
            f"the soundtrack is {got} long but the timeline is {float(total):.6f} s", []))
    url = "file://" + quote(str(Path(soundtrack).resolve()))
    return (
        '    <format id="rSndF" name="FFVideoFormatRateUndefined"/>\n'
        f'    <asset id="rSnd" name="{escape(Path(soundtrack).stem)}" start="0s" '
        f'duration="{_ts(total)}" hasAudio="1" audioSources="1" '
        f'audioChannels="{channels}" audioRate="{rate}">\n'
        f'      <media-rep kind="original-media" src="{url}"/>\n'
        "    </asset>\n"
    )
