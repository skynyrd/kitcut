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

Room tone
---------
A pause seam may carry ``patches`` (rendered sound only, ``PlanParams.room_tone``):
where removing a breath would leave the pause too short, the pause keeps its
length and the breath's sound is replaced by room tone, the clip's own sound
from a quiet stretch nearby. A patch replaces source seconds ``[start, end)``
of its clip, wherever that sound is played, by the sound from ``tone`` on
(the same length), fading over ``fade_in`` at the start and ``fade_out`` at
the end. Where no one quiet stretch is long enough the tone is read from up
to three in turn (``pieces``), each taking over from the one before over
``join`` seconds (see ``engine.render`` for the exact samples).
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

    # ---- Planner thresholds (engine/planner.py). Seconds unless named *_db (dB
    # relative to the local noise floor of the band concerned) or *_frames. ----
    # Pauses: targets come from the speaker's own rhythm in the clip (gaps between
    # consecutive kept words of each class, measured on the audio).
    pause_sentence_s: float = 0.45  # default target after . ? ! … (too few examples in the clip)
    pause_clause_s: float = 0.28    # default target after , ; :
    pause_phrase_s: float = 0.12    # default target inside a phrase
    pause_sentence_range: tuple[float, float] = (0.30, 0.75)  # clamp of the measured sentence target, s
    pause_clause_range: tuple[float, float] = (0.18, 0.50)    # ... clause target, s
    pause_phrase_range: tuple[float, float] = (0.08, 0.20)    # ... phrase target, s
    rhythm_min_gaps: int = 4        # fewer measured gaps of a class than this: use its default
    rhythm_pct: float = 50.0        # percentile of the measured gaps used as the target
    rhythm_pause_min_s: float = 0.04  # inside a phrase only gaps at least this long count (most words are joined)
    rhythm_max_gap_s: float = 3.0   # longer gaps are not pauses but breaks (ignored)
    feel_tight: float = 0.7         # Feel.tight multiplies every target by this
    feel_natural: float = 1.3       # Feel.natural multiplies every target by this
    tail_share: float = 0.5         # share of the pause placed after the left speech (rest before the right)
    tail_min_s: float = 0.04        # keep at least this much after the end of the left speech (decay, reverb)
    lead_min_s: float = 0.03        # keep at least this much before the start of the right speech (pre-roll)
    short_pause_frac: float = 0.5   # flag short_pause when the pause is under this fraction of its target
    # Breaths (atomic: a cut point never lies inside one)
    breath_keep_max: float = 1.6    # breaths="keep": keep an inhale before the right speech while the
    #                                 pause stays under target × this
    breath_direct_s: float = 0.30   # ... an inhale counts as "directly before" the speech within this
    split_quiet_db: float = 4.0     # a breath touching a word is parted from it by a dip: frames this close to
    split_rise_s: float = 0.02      # the floor (as quiet_db), within this of the breath's edge (the word's rise or
    #                                 decay may reach that far into it). Without such a dip they cannot be parted
    close_margin_s: float = 0.010   # a breath removed right next to a word (too close for the usual tail /
    #                                 lead plus obstacle_margin_s): the cut goes in the dip between them, this
    #                                 far from the breath (at most half the dip), the rest is the tail / lead.
    #                                 A cut 10 ms off a breath that is faint at its edge, with a crossfade that
    #                                 reaches neither, is clean; a longer margin would only shorten the pause
    close_edge_s: float = 0.002     # ... and never closer than this to either (when the frame grid forces a move)
    # Room tone (rendered sound only: preview, rendered export). A pause whose breaths are removed but
    # whose quiet is then shorter than its target (by more than 1.5 frames) keeps the time of breaths
    # instead and their sound is replaced by room tone from a quiet stretch of the same clip
    # (Seam.patches, flag room_tone). Off for the Final Cut export of the clips' own sound, which cannot
    # carry it (planning.plan_params). Breaths kept by breaths="keep" are never replaced; a seam told to
    # keep its breaths in a reel that removes them keeps at least the pause it has without that choice
    # (what else room tone replaced there stays replaced); a breath stuck to the speech that a seam is
    # told to remove keeps its time with room tone in place of its sound (cut off at the transition
    # only where no room tone is found for it: flag no_room_tone).
    room_tone: bool = True
    room_tone_fade_s: float = 0.015     # fade between the clip's sound and the tone at either end (equal
    #                                     power: the two are unrelated noise)
    room_tone_fade_min_s: float = 0.004  # ... never shorter; next to a word, a fade that does not fit in the
    #                                     dip reaches into the breath's faint edge, never into the word
    room_tone_pad_s: float = 0.010      # the tone replaces the breath fully from this far before its measured
    #                                     edges to this far after them (its faint edges reach further)
    room_tone_quiet_db: float = 3.0     # room tone comes from a stretch whose every frame is within this of
    room_tone_clear_s: float = 0.05     # the floor in both bands and not active, with no speech, breath or
    #                                     click (or anything active) within this of it
    room_tone_match_db: float = 1.5     # ... whose level is within this of the room around the breath, in
    #                                     both bands (the speech band and the HF band: level and colour)
    room_tone_search_s: float = 10.0    # ... taken from within this of the breath (room tone drifts)
    room_tone_pieces: int = 3           # without one stretch long enough: up to this many pieces of
    room_tone_piece_s: float = 0.1      # ... at least this long from different stretches, one after the
    #                                     other (handing over within room_tone_fade_s): nothing repeats
    # Speech proper, built per active run from the features
    core_above_floor_db: float = 12.0        # nucleus frames: this far above the floor ...
    core_voiced_above_floor_db: float = 6.0  # ... or voiced (voicing ≥ core_voicing) and this far above
    core_voicing: float = 0.6
    core_below_speech_db: float = 30.0  # ... and no further than this below the clip's speech level
    #                                     (quieter steady sound is noise, mouth sounds, a distant voice)
    core_min_s: float = 0.04        # nuclei shorter than this are not speech on their own (clicks, bursts)
    unit_merge_s: float = 0.15      # nuclei within one active run closer than this are one stretch of speech
    breathlike_voiced_frac: float = 0.1  # a stretch with fewer voiced frames than this ...
    breathlike_below_speech_db: float = 14.0  # ... peaking this far below the speech level is a breath
    #                                     the breath finder missed (atomic, not speech)
    breathlike_min_s: float = 0.10  # an unvoiced non-speech sound this long or longer (and up to
    breathlike_max_s: float = 1.0   # this long) rising transient_above_floor_db over the floor is also a
    #                                 breath-like obstacle (a faint breath in a loud room, a rustle)
    onset_above_floor_db: float = 8.0   # unvoiced onset hanging on a nucleus: frames this far above the
    onset_hf_above_floor_db: float = 8.0  # floor in the speech band or in the HF band (f, s, ş, h) ...
    onset_max_s: float = 0.25       # ... for at most this long
    tail_floor_db: float = 4.0      # a word tail ends where both bands are within this of their floors
    tail_max_s: float = 0.40        # ... or after this long (what follows is not the decay)
    stop_gap_max_s: float = 0.15    # a short strong run starting this soon after speech is its final
    burst_max_s: float = 0.08       # stop burst (closure + release: kitap, evet, yok): it belongs to the
    burst_above_floor_db: float = 12.0  # word. Bursts are at most burst_max_s long and this far above the floor
    ending_start_s: float = 0.030   # a longer sound starting that soon after a word is its ending (aspiration,
    ending_start_db: float = 7.0    # devoiced or whispered final sound, breathy decay) when its first
    ending_peak_db: float = 25.0    # ending_start_s are this far above the floor and at most ending_peak_db
    #                                 below its own peak (a breath rises out of the floor); see breaths.loud_start
    ending_rise_db: float = 12.0    # (measured from the foot of its first rise, after a closure or the
    #                                 word's decay: at most this far below its peak)
    ending_max_s: float = 0.45      # an ending is at most this long (of a longer sound, the part still above
    #                                 tail_floor_db)
    vad_pad_s: float = 0.03         # the voice detector's regions (speech_regions) carry this much padding ...
    vad_inside_frac: float = 0.5    # ... a "breath" this much inside them (padding taken off) is speech: part of
    #                                 the word within stop_gap_max_s of it (else a word of its own)
    vad_touch_s: float = 0.04       # ... and one starting within stop_gap_max_s of a word's end that they still
    #                                 cover for this long from its start (the word carries on into it)
    vad_audible_db: float = 3.0     # inside them a word's end / start reaches out to the last / first frame
    #                                 this far above the floor (a faint decay or onset the levels alone miss)
    transient_max_s: float = 0.06   # a non-speech, non-breath sound this short is a click / lip smack
    transient_above_floor_db: float = 9.0  # ... if it is this loud and does not touch speech or a breath
    # Where a cut may land
    quiet_db: float = 4.0           # floor-level: both bands within this of their floors
    cut_window_s: float = 0.025     # a cut point is judged by the loudest frame within ± this
    near_speech_cost_db: float = 20.0  # cost of having speech / a breath / a click within that window
    quiet_slope: float = 0.5        # below quiet_db the quieter moment is still preferred: cost per dB of level ...
    quiet_slope_min_db: float = -6.0  # ... counted down to this far below the floor
    obstacle_margin_s: float = 0.03  # keep cut points this far from breaths and clicks
    obstacle_join_s: float = 0.04   # breaths / clicks closer than this (or overlapping) are one obstacle
    glued_breath_max_s: float = 0.20  # a "breath" glued to the END of a word (closer than obstacle_margin_s) and
    #                                   shorter than this is more likely a devoiced final consonant (Turkish
    #                                   final r, ş) than an exhale: it stays with the word
    removed_margin_s: float = 0.035  # ... and this far from removed speech (less in a short gap: its middle)
    move_cost_db_per_s: float = 50.0   # moving a cut point 20 ms away from its ideal spot costs like 1 dB of noise
    gap_search_s: float = 0.15      # words: look this far from the hint midpoint for a gap between words
    silence_search_s: float = 0.30  # silence cuts: look this far from the given edge for the gap
    gap_min_s: float = 0.02         # shorter silences are not gaps
    tight_gap_s: float = 0.06       # a gap between kept and removed speech shorter than this leaves no room
    #                                 for a decay and a margin: the side is cut like continuous speech (tight)
    gap_len_bonus: float = 0.10     # among gaps near a hint prefer longer ones (s of distance per s of length, up to 0.3 s)
    valley_search_s: float = 0.12   # continuous speech: deepest level valley within ± this of the hint
    valley_min_db: float = 6.0      # ... shallower than this: flag no_valley
    tight_range_db: float = 3.0     # a tight cut may move within the valley while the level stays within this of its bottom
    nonspeech_search_s: float = 0.25  # edges of kept pieces without speech: quietest point within ± this of the given time
    nonspeech_move_db_per_s: float = 20.0  # ... moving away from the given time costs this much
    merge_nonspeech_max_s: float = 1.0  # a kept piece without speech shorter than this next to a cut is
    #                                     dropped (between two cuts they become one; at a clip's start or
    #                                     end the cut's padding goes: no flash frames)
    manual_tol_s: float = 0.001     # an edge within this of a manual cut's edge was placed by the user
    zc_radius_s: float = 0.002      # zero-crossing refinement of the exact side of a seam
    # Crossfades (centred on the audio seam)
    xfade_room_s: float = 0.024     # in room tone
    xfade_tight_s: float = 0.008    # inside continuous speech
    xfade_min_s: float = 0.004      # never shorter (except junctions without material)
    xfade_junction_s: float = 0.040  # between two clips (room tone differs)
    # Score (1 = clean pause seam in floor-level room tone on both sides)
    score_tight: float = 0.5        # × for a cut inside continuous speech
    score_no_valley: float = 0.5    # × more when even the valley is shallow
    edge_penalty_db: float = 24.0   # edge level above quiet_db costs 1/this per dB (up to 0.7)
    level_jump_db: float = 6.0      # the voice is more than this louder or softer after a seam than before
    #                                 it (a retake closer to the microphone, a clip recorded with another
    #                                 gain): flag level_jump, penalised. Its level on either side: the
    #                                 power mean of the speech frames (the loud vowels decide it: the
    #                                 decay at a sentence's end and the attack at the next one's start
    #                                 hardly move it) ...
    level_window_s: float = 2.0     # ... over this much of the audio kept next to the seam, counted from
    #                                 the speech nearest to it (never beyond the other end of its piece;
    #                                 at a junction through the clip's kept pieces) ...
    level_min_speech_s: float = 0.25  # ... holding at least this much speech; a side with less, or one
    #                                 without speech (a part without words), gives no verdict
    level_sure_speech_s: float = 0.5  # with less speech than this on a side (a word or two, as loud as
    level_jump_short_db: float = 12.0  # that word happens to be) the step must exceed this instead
    choppy_s: float = 0.4           # kept pieces shorter than this are choppy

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
class Patch:
    """Room tone in place of a stretch of a clip's sound (see "Room tone" above)."""

    clip_id: str
    start: float     # source seconds: the stretch whose sound is replaced, [start, end)
    end: float
    tone: float      # source seconds: where the room tone that replaces it starts (same clip, same length)
    fade_in: float   # seconds: from the clip's sound to the tone, at the start of the stretch
    fade_out: float  # seconds: back to the clip's sound, at its end
    pieces: list[list[float]] = field(default_factory=list)  # where no one quiet stretch is long enough:
    #                  more tone, [at, tone] each: from source second ``at`` of the stretch on, the tone is
    #                  read from source second ``tone`` on (another quiet stretch: never a loop) ...
    join: float = 0.0  # ... taking over from the piece before over this many seconds from ``at``

    def to_dict(self) -> dict:
        return asdict(self)

    def tone_spans(self) -> list[tuple[float, float]]:
        """Source seconds [from, to) of the clip each piece of the tone is read from."""
        ats = [self.start] + [float(a) for a, _ in self.pieces]
        tones = [self.tone] + [float(t) for _, t in self.pieces]
        ends = [a + self.join for a in ats[1:]] + [self.end]
        return [(t, t + (e - a)) for a, t, e in zip(ats, tones, ends)]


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
    patches: list[Patch] = field(default_factory=list)  # room tone in this seam's pause (rendered sound only)

    def __post_init__(self) -> None:
        self.patches = [p if isinstance(p, Patch) else Patch(**p) for p in self.patches]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SeamAdjust:
    """What the user changed about one seam after hearing it (stored by ``Seam.key``).

    The planner still places the seam itself and then applies these on top, so
    an adjustment survives a change of feel or of any other planner setting."""

    pause: float | None = None   # seconds: the pause this seam leaves (Seam.pause) instead of the one derived
    #                              from the speaker's rhythm, to the frame where the material allows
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


def _patch_problems(p: Patch, left: Segment, right: Segment) -> list[str]:
    out = []
    if p.clip_id != left.clip_id or p.clip_id != right.clip_id:
        out.append(f"clip {p.clip_id!r} is not the seam's")
    n = p.end - p.start
    if not n > 0:
        out.append(f"empty stretch [{p.start}, {p.end}]")
    if not (left.a_in - TOL_S <= p.start and p.end <= right.a_out + TOL_S):
        out.append(f"[{p.start:.6f}, {p.end:.6f}] is outside the seam's pieces")
    if p.fade_in < 0 or p.fade_out < 0 or p.fade_in + p.fade_out > n + TOL_S:
        out.append(f"fades {p.fade_in}, {p.fade_out} do not fit in {n:.6f} s")
    ats = [p.start] + [float(a) for a, _ in p.pieces]
    if p.join < 0 or any(a + p.join > b + TOL_S for a, b in zip(ats[1:], ats[2:] + [p.end])) \
            or (p.pieces and ats[1] < p.start + p.fade_in - TOL_S) \
            or (p.pieces and ats[-1] + p.join > p.end - p.fade_out + TOL_S):
        out.append("its tone pieces do not follow one another inside the stretch")
    spans = p.tone_spans()
    if min(t for t, _ in spans) < 0:
        out.append(f"tone before the clip's start ({p.tone})")
    if any(t0 < p.end and p.start < t1 for t0, t1 in spans):
        out.append("the tone overlaps the stretch it replaces")
    if any(a0 < b1 and b0 < a1 for k, (a0, a1) in enumerate(spans) for b0, b1 in spans[k + 1:]):
        out.append("two pieces of its tone overlap (a loop)")
    return out


def problems(segments: list[Segment], seams: list[Seam], fds: dict[str, Fd], seq_fd: Fd,
             params: PlanParams | None = None) -> list[str]:
    """Everything that breaks the plan's rules (an empty list: the plan is sound).

    Checked: picture and sound ranges are non-empty; a clip's segments run
    forward without overlapping; there is exactly one seam between neighbours,
    of a known kind, keeping the identities in the module docstring; |delta|
    stays within the allowed part of a timeline frame; crossfades are not
    negative; the outer edges carry no offset; room tone only where allowed,
    each patch inside its seam's two pieces, with its fades fitting, its tone
    elsewhere in the same clip, and no two patches of a clip overlapping."""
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
    patches: list[tuple[str, float, float, int]] = []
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
        if m.patches:
            if params is not None and not params.room_tone:
                out.append(f"seam {j}: room tone in a plan without room tone")
            if m.kind == "junction":
                out.append(f"seam {j}: room tone at a junction")
            for k, p in enumerate(m.patches):
                out += [f"seam {j} patch {k}: {e}" for e in _patch_problems(p, a, b)]
                patches.append((p.clip_id, p.start, p.end, j))
    patches.sort()
    for x, y in zip(patches, patches[1:]):
        if x[0] == y[0] and y[1] < x[2] - TOL_S:
            out.append(f"seams {x[3]} and {y[3]}: room tone patches overlap")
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
