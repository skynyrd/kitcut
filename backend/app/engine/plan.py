"""The edit plan: where every cut really lands, for the picture and for the sound.

kitcut decides *what* to remove (silences, words). The planner turns that into
an edit plan that says *where* each cut lands so that it needs no fixing by
hand. The plan is the one description of the edit that the Final Cut exporter,
the soundtrack renderer and the review list all read.

Time bases
----------
* Every clip has its own frame grid: ``fd = (num, den)`` is one source frame in
  seconds as a fraction (30 fps: (1, 30); 29.97: (1001, 30000)). Source frame
  ``k`` starts at ``k * fd`` source seconds.
* The timeline has one frame grid for the whole reel, ``seq_fd`` (the first
  clip's). A clip with another frame rate is conformed by the editor: it plays
  in real time, but its cuts sit on the timeline's grid.
* Picture: a segment starts on source frame ``v_in`` and plays for ``n``
  timeline frames, so it shows the source seconds

      p_in = v_in * fd          p_out = p_in + n * seq_fd

  (for a clip at the timeline's own rate that is simply frames ``v_in`` to
  ``v_in + n``).
* Sound is cut anywhere: a segment's own sound runs from ``a_in`` to ``a_out``
  (source seconds, any precision).

Seams
-----
A seam joins ``segments[left]`` and ``segments[left + 1]``. The picture cuts on
the timeline's frame grid; the sound changes over ``delta`` seconds later
(earlier when negative), so the audio join can sit on the best sample instead
of on a frame boundary. Both sides shift by the same ``delta``:

    left.a_out  == p_out(left)  + delta
    right.a_in  == p_in(right)  + delta

No sound ever slides against its own picture; only the changeover point moves,
by at most half a frame (far below what lip sync can show). The sound of the
whole plan is therefore exactly as long as its picture.

Around the seam the two sounds are crossfaded over ``xfade`` seconds centred on
the seam: the left sound continues to ``a_out + xfade / 2`` while fading out,
the right one starts at ``a_in - xfade / 2`` fading in. The planner guarantees
that this extra material exists and is not removed speech.

The first segment's ``a_in`` and the last one's ``a_out`` equal their picture
edges (nothing to join there).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from fractions import Fraction

SEAM_KINDS = ("pause", "tight", "junction")
TOL_S = 1e-6  # tolerance for the time identities above, seconds

Fd = tuple[int, int]


class Feel(str, Enum):
    tight = "tight"        # short pauses everywhere
    balanced = "balanced"  # tight inside a sentence, a short natural pause between sentences
    natural = "natural"    # a little more air


@dataclass
class PlanParams:
    feel: Feel = Feel.balanced
    breaths: str = "remove"        # "remove" | "keep"
    subframe_audio: bool = True    # False: every audio seam sits exactly on the picture cut (delta == 0)
    max_delta_frames: float = 0.5  # largest |delta| allowed, in timeline frames
    review_below: float = 0.6      # seams scoring below this are listed for review

    def to_dict(self) -> dict:
        d = asdict(self)
        d["feel"] = self.feel.value
        return d


@dataclass
class Segment:
    """One kept piece of one clip, in playing order."""

    clip_id: str
    v_in: int         # first source frame shown (the clip's own frame grid)
    n: int            # how many timeline frames it plays (the timeline's frame grid)
    a_in: float       # source seconds: where this piece's sound takes over
    a_out: float      # source seconds: where this piece's sound hands over
    src_start: float  # the kept interval this piece came from, as given (reference only)
    src_end: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Seam:
    """The join between ``segments[left]`` and ``segments[left + 1]``."""

    left: int
    kind: str             # "pause": joined in silence | "tight": joined inside continuous speech | "junction": two different clips
    delta: float = 0.0    # seconds: audio seam minus picture cut
    xfade: float = 0.0    # seconds: crossfade length, centred on the audio seam
    pause: float = 0.0    # seconds of non-speech between the speech on either side, in the result
    target_pause: float = 0.0
    score: float = 1.0    # 0..1: confidence that the join sounds natural
    flags: list[str] = field(default_factory=list)
    removed_s: float = 0.0           # source time removed by this cut, seconds
    left_text: str | None = None     # a few words of context for the review list
    right_text: str | None = None
    removed_text: str | None = None
    key: str = ""                    # which cut this is (``cut_key`` / ``junction_key``): stable while the cut itself is unchanged

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SeamAdjust:
    """What the user changed about one seam after hearing it (stored by ``Seam.key``).

    The planner still places the seam itself and then applies these on top, so
    an adjustment survives a change of feel or of any other planner setting."""

    pause: float | None = None   # seconds: use this pause instead of the one derived from the speaker's rhythm
    left_frames: int = 0         # move the end of the left piece by this many timeline frames (+ later, - earlier)
    right_frames: int = 0        # move the start of the right piece by this many timeline frames (+ later, - earlier)
    breaths: str | None = None   # "keep" | "remove": overrides PlanParams.breaths for this seam

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SeamAdjust":
        return cls(pause=d.get("pause"), left_frames=int(d.get("left_frames", 0)),
                   right_frames=int(d.get("right_frames", 0)), breaths=d.get("breaths"))

    def is_empty(self) -> bool:
        return self.pause is None and not self.left_frames and not self.right_frames and self.breaths is None


@dataclass
class ClipPlan:
    """The plan of one clip on its own (``left`` indexes ``segments``)."""

    clip_id: str
    fd: Fd
    seq_fd: Fd
    segments: list[Segment]
    seams: list[Seam]
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"clip_id": self.clip_id, "fd": list(self.fd), "seq_fd": list(self.seq_fd),
                "segments": [s.to_dict() for s in self.segments],
                "seams": [s.to_dict() for s in self.seams], "stats": self.stats}


@dataclass
class EditPlan:
    """A whole reel: the segments of all clips in playing order."""

    segments: list[Segment]
    seams: list[Seam]        # including the junctions between clips
    fds: dict[str, Fd]       # source frame duration of every clip, by clip id
    seq_fd: Fd               # the timeline's frame duration
    params: PlanParams = field(default_factory=PlanParams)
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"segments": [s.to_dict() for s in self.segments],
                "seams": [s.to_dict() for s in self.seams],
                "fds": {k: list(v) for k, v in self.fds.items()},
                "seq_fd": list(self.seq_fd),
                "params": self.params.to_dict(), "stats": self.stats}


def frame_s(fd: Fd) -> float:
    """One frame in seconds."""
    return fd[0] / fd[1]


def frames_s(k: int, fd: Fd) -> float:
    """``k`` frames in seconds (exact to float precision)."""
    return float(Fraction(k * fd[0], fd[1]))


def cut_key(clip_id: str, start: float, end: float) -> str:
    """Identity of the cut that removed source seconds [start, end] of a clip, as
    given to the planner (to the millisecond). The same removal gets the same
    key whatever the planner's settings are."""
    return f"{clip_id}:{int(round(start * 1000))}-{int(round(end * 1000))}"


def junction_key(left_clip_id: str, right_clip_id: str) -> str:
    """Identity of the join between two clips of a reel."""
    return f"{left_clip_id}|{right_clip_id}"


def p_in(seg: Segment, fd: Fd) -> float:
    """Source second at which the segment's picture starts."""
    return frames_s(seg.v_in, fd)


def p_out(seg: Segment, fd: Fd, seq_fd: Fd) -> float:
    """Source second at which the segment's picture ends."""
    return float(Fraction(seg.v_in * fd[0], fd[1]) + Fraction(seg.n * seq_fd[0], seq_fd[1]))


def problems(segments: list[Segment], seams: list[Seam], fds: dict[str, Fd], seq_fd: Fd,
             params: PlanParams | None = None) -> list[str]:
    """Everything that breaks the plan's rules (an empty list: the plan is sound).

    Checked: picture and sound ranges are non-empty; a clip's segments run
    forward without overlapping; there is exactly one seam between neighbours,
    of a known kind, keeping the identities in the module docstring; |delta|
    stays within the allowed part of a timeline frame; crossfades are not
    negative; the outer edges carry no offset."""
    out: list[str] = []
    for i, s in enumerate(segments):
        if s.clip_id not in fds:
            out.append(f"segment {i}: unknown clip {s.clip_id!r}")
            continue
        if s.n <= 0:
            out.append(f"segment {i}: plays for {s.n} frames")
        if s.v_in < 0:
            out.append(f"segment {i}: negative frame {s.v_in}")
        if s.a_out <= s.a_in:
            out.append(f"segment {i}: empty sound range [{s.a_in}, {s.a_out}]")
        if i and segments[i - 1].clip_id == s.clip_id:
            prev = segments[i - 1]
            if p_in(s, fds[s.clip_id]) < p_out(prev, fds[s.clip_id], seq_fd) - TOL_S:
                out.append(f"segment {i}: overlaps or precedes segment {i - 1} of the same clip")
    limit = (params.max_delta_frames if params else 0.5) * frame_s(seq_fd)
    if params is not None and not params.subframe_audio:
        limit = 0.0
    seen: set[int] = set()
    for j, m in enumerate(seams):
        if not 0 <= m.left < len(segments) - 1:
            out.append(f"seam {j}: no segments {m.left} and {m.left + 1}")
            continue
        if m.left in seen:
            out.append(f"seam {j}: a second seam after segment {m.left}")
        seen.add(m.left)
        a, b = segments[m.left], segments[m.left + 1]
        if a.clip_id not in fds or b.clip_id not in fds:
            continue
        if m.kind not in SEAM_KINDS:
            out.append(f"seam {j}: unknown kind {m.kind!r}")
        if (m.kind == "junction") != (a.clip_id != b.clip_id):
            out.append(f"seam {j}: kind {m.kind!r} does not match its clips")
        if abs(a.a_out - (p_out(a, fds[a.clip_id], seq_fd) + m.delta)) > TOL_S:
            out.append(f"seam {j}: left sound end {a.a_out:.6f} is not picture end + delta")
        if abs(b.a_in - (p_in(b, fds[b.clip_id]) + m.delta)) > TOL_S:
            out.append(f"seam {j}: right sound start {b.a_in:.6f} is not picture start + delta")
        if abs(m.delta) > limit + TOL_S:
            out.append(f"seam {j}: |delta| {abs(m.delta):.6f} s exceeds {limit:.6f} s")
        if m.xfade < 0:
            out.append(f"seam {j}: negative crossfade")
        if not 0.0 <= m.score <= 1.0:
            out.append(f"seam {j}: score {m.score} outside 0..1")
    missing = sorted(set(range(max(0, len(segments) - 1))) - seen)
    if missing:
        out.append(f"no seam after segment(s) {missing[:5]}")
    if segments and segments[0].clip_id in fds and segments[-1].clip_id in fds:
        first, last = segments[0], segments[-1]
        if abs(first.a_in - p_in(first, fds[first.clip_id])) > TOL_S:
            out.append("first segment: sound does not start with its picture")
        if abs(last.a_out - p_out(last, fds[last.clip_id], seq_fd)) > TOL_S:
            out.append("last segment: sound does not end with its picture")
    return out
