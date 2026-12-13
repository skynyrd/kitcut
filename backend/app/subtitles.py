"""Subtitle cues in the time of the finished video (pure functions, no I/O).

Steps:
  1. `pieces_from_cuts`: where every kept stretch of every clip lands on the
     finished timeline, computed with exactly the arithmetic of the Final Cut
     exporter (`fcpxml.build_reel_fcpxml`): in points on the clip's own frame
     grid, lengths in whole timeline frames, pieces end to end without gaps.
     Summing float durations instead drifts by several frames over a few
     hundred cuts, so the subtitles would slide away from the voice.
  2. `output_words`: the words that are seen in the subtitles (not removed,
     not hidden) with their times moved onto the finished timeline.
  3. `build_cues`: groups the words into cues of one or two lines with a
     dynamic programme over the break positions (costs below), then times the
     cues (minimum and maximum duration, reading speed, gaps, frame grid).
  4. `wrap`, `to_srt`, `to_vtt`: line breaking of free text (translations) and
     the subtitle file formats.
  5. `words_by_ref`, `retime_cues`: cues built on one layout of the edit,
     timed on another (cuts a few frames elsewhere) without grouping them
     again.

Break costs (lower is better; every word boundary is either a cue break, a
line break inside a cue, or a plain space inside a line):
  * a sentence end is the best place to end a cue; leaving it in the middle of
    a line costs;
  * a pause in the finished video of `pause_s` or more (default 0.5 s) should
    end the cue: keeping it inside a cue costs a lot, more the longer it is.
    A shorter pause, a silence the cuts removed (the speaker did pause there)
    and the join between two clips make a break slightly cheaper;
  * then clause punctuation, then the position before a conjunction;
  * anywhere else is allowed but costs more, and some places cost a lot:
    between a number and its unit, before a Turkish particle that leans on the
    previous word (mı/mi/mu/mü and their endings, de/da, ki, ile, bile), after
    an English article, "to" or a preposition;
  * every cue has a fixed cost (fewer, fuller cues are preferred), one-word
    cues and very short cues cost extra, so do cues that cannot reach the
    minimum duration or the reading speed before the next cue must start;
  * inside a two-line cue: one-word lines cost extra and unbalanced lines
    cost in proportion to the difference, more when the top line is the
    longer one.
Hard limits: at most `max_lines` lines of `max_chars` characters and at most
`max_duration` seconds of speech per cue; only a single word that is too long
on its own may break them.
"""

from __future__ import annotations

import hashlib
import math
import re
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, field, fields
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from . import cuts as cutlib
from . import fcpxml
from .models import Project

if TYPE_CHECKING:
    from .engine.plan import EditPlan

# ---- timeline -----------------------------------------------------------------------


@dataclass
class Piece:
    """One kept stretch of one clip on the finished timeline. The clip plays
    in real time (clips at another frame rate are conformed), so source second
    `src_in + d` shows at `out_start + d`."""

    clip_id: str
    src_in: float  # source seconds
    src_out: float
    out_start: float  # seconds on the finished timeline

    @property
    def out_end(self) -> float:
        return self.out_start + (self.src_out - self.src_in)


ClipInput = tuple[Project, Path | None]


def _probe(clip: Project, src: Path | None) -> tuple[str | None, int | None]:
    """Start timecode and true frame count, as the exporter sees them. Without
    a source file only what an earlier probe cached on the clip is known."""
    if src is None:
        return clip.start_tc, clip.nb_frames
    return fcpxml._probe_meta(clip, src)


def sequence_frame(clips: Sequence[ClipInput]) -> tuple[int, int]:
    """The finished timeline's frame duration (num, den) in seconds: the first
    clip's rate, on the true 29.97/59.94 grid when its timecode is drop-frame
    (the exporter's rule)."""
    if not clips:
        return fcpxml._frame_duration(25.0)
    first, src = clips[0]
    fps = first.fps or 25.0
    seq_fd = fcpxml._frame_duration(fps)
    tc, _ = _probe(first, src)
    if tc and ";" in tc:
        seq_fd = (1001, 60000) if round(fps) >= 50 else (1001, 30000)
    return seq_fd


def pieces_from_cuts(clips: Sequence[ClipInput]) -> list[Piece]:
    """The kept pieces of every clip (today's cut model: `cuts.project_kept`),
    laid out exactly as `fcpxml.build_reel_fcpxml(..., transitions=False)`
    lays them out. Transitions are not modelled yet: with transitions on, the
    exporter trims a few frames of handle at each transition, which moves the
    later pieces by those frames.

    Per clip (in running order) and kept interval [s, e]:
      in point  = nearest frame of the clip's grid to s,
      length    = whole timeline frames putting the out point nearest to e,
                  clamped to the media end and to the next piece's in point,
      offset    = sum of the earlier lengths (pieces follow without gaps).
    Pieces that round to nothing are dropped. All arithmetic is exact
    (fractions) and only the results are turned into floats."""
    if not clips:
        return []
    seq_fd = sequence_frame(clips)
    sd = fcpxml._frame_s(seq_fd)
    out: list[Piece] = []
    pos = 0  # timeline position in timeline frames
    for clip, src in clips:
        fps = clip.fps or 25.0
        fd = fcpxml._frame_duration(fps)
        duration = clip.duration or 0.0
        tc, nb_frames = _probe(clip, src)
        drop = False
        if tc:
            _t0, drop = fcpxml._timecode_frames(tc, max(1, round(fps)))
        if drop:
            fd = (1001, 60000) if round(fps) >= 50 else (1001, 30000)
        asset_dur_frames = nb_frames or int(duration * fd[1] / fd[0])
        kept = cutlib.project_kept(clip) or [clip.window()]
        cd = fcpxml._frame_s(fd)
        asset_end = asset_dur_frames * cd
        ins = [fcpxml._to_frames(s, fd) for s, _ in kept]
        for j, (_s, e) in enumerate(kept):
            in_s = ins[j] * cd
            length = fcpxml._nearest((Fraction(e) - in_s) / sd)
            limit = asset_end if j + 1 == len(kept) else min(asset_end, ins[j + 1] * cd)
            length = min(length, math.floor((limit - in_s) / sd))
            if length <= 0:
                continue
            out.append(
                Piece(clip.id, float(in_s), float(in_s + length * sd), float(pos * sd))
            )
            pos += length
    return out


def pieces_from_plan(plan: "EditPlan", media_frames: dict[str, int] | None = None) -> list[Piece]:
    """The pieces of an edit plan (`engine.plan.EditPlan`), laid out as the
    plan export (`fcpxml_plan.export_reel_from_plan`) lays them out without
    transitions: segment k shows source seconds [p_in, p_in + n timeline
    frames) and starts at the sum of the earlier segments' n timeline frames,
    where p_in = v_in source frames of the clip's own grid.

    `media_frames` (clip id -> number of video frames of its source, on the
    clip's grid), when known, shortens a segment that would run past the last
    frame, as the export does (later pieces move up accordingly). Segments
    with nothing left are dropped. Exact arithmetic, floats only at the end."""
    sd = Fraction(*plan.seq_fd)
    out: list[Piece] = []
    pos = 0  # timeline frames
    for seg in plan.segments:
        cd = Fraction(*plan.fds[seg.clip_id])
        in_s = seg.v_in * cd
        n = seg.n
        if media_frames and seg.clip_id in media_frames:
            media_end = media_frames[seg.clip_id] * cd
            if in_s + n * sd > media_end:
                n = math.floor((media_end - in_s) / sd)
        if n <= 0:
            continue
        out.append(Piece(seg.clip_id, float(in_s), float(in_s + n * sd), float(pos * sd)))
        pos += n
    return out


@dataclass
class Timeline:
    """Where the kept pieces land in the finished video, when it is not the
    cut list's own layout (`pieces_from_cuts`), e.g. an edit plan's
    (`pieces_from_plan`). `frame` is the timeline's frame duration (num,
    den); `tag` is a short text that changes whenever the layout does (a
    hash of the plan, say): it is stored with the built subtitles so that a
    later check can tell they were made for another edit."""

    pieces: list[Piece]
    frame: tuple[int, int]
    tag: str


# ---- words on the finished timeline -----------------------------------------------------


@dataclass
class SubWord:
    """A word shown in the subtitles, with its time on the finished timeline."""

    text: str  # display text (no surrounding spaces)
    start: float  # finished-timeline seconds
    end: float
    clip_id: str = ""
    seg_id: int = 0
    word_idx: int = 0
    lang: str = ""  # the clip's language ("" = unknown)
    src_start: float = 0.0  # source seconds (inside its piece)
    src_end: float = 0.0
    piece: int = -1  # index of the piece it plays in

    @property
    def ref(self) -> str:
        return f"{self.clip_id}:{self.seg_id}:{self.word_idx}"


def _clip_of(c: Any) -> Project:
    return c[0] if isinstance(c, tuple) else c


def output_words(clips: Iterable[ClipInput | Project], pieces: Sequence[Piece]) -> list[SubWord]:
    """Words of the subtitles in playing order: not removed, not hidden, with
    text, and inside the finished video. A word belongs to a clip when its
    midpoint is inside the clip's window (the rule split and merge use), and
    to the piece it overlaps most (a word that touches no piece is not in the
    video). Its times are clamped to that piece and moved onto the timeline.
    Only `pieces` say what is kept, so any source of pieces works.

    Start times are made non-decreasing (speech recognition can return
    overlapping words) and every end is at least its start."""
    by_clip: dict[str, list[tuple[int, Piece]]] = {}
    for k, p in enumerate(pieces):
        by_clip.setdefault(p.clip_id, []).append((k, p))
    clip_order: dict[str, int] = {}
    projects: list[Project] = []
    for c in clips:
        p = _clip_of(c)
        if p.id not in clip_order:
            clip_order[p.id] = len(projects)
            projects.append(p)

    out: list[SubWord] = []
    for proj in projects:
        mine = by_clip.get(proj.id)
        if not mine:
            continue
        mine.sort(key=lambda kp: kp[1].src_in)
        ins = [p.src_in for _, p in mine]
        lo = proj.src_in if proj.src_in > 0 else float("-inf")
        hi = proj.src_out if proj.src_out is not None else float("inf")
        lang = (proj.language or "").lower()
        for seg in proj.segments:
            for wi, w in enumerate(seg.words):
                if w.removed or w.hidden:
                    continue
                text = " ".join(w.text.split())
                if not text:
                    continue
                mid = (w.start + w.end) / 2
                if not (lo <= mid < hi):
                    continue
                ws, we = min(w.start, w.end), max(w.start, w.end)
                best: tuple[float, int, Piece] | None = None
                k0 = max(0, bisect_right(ins, ws) - 1)
                for k in range(k0, len(mine)):
                    idx, p = mine[k]
                    if p.src_in > we:
                        break
                    if we > ws:
                        ov = min(we, p.src_out) - max(ws, p.src_in)
                        if ov <= 0:
                            continue
                    elif not (p.src_in <= ws <= p.src_out):
                        continue
                    else:
                        ov = 0.0
                    if best is None or ov > best[0]:
                        best = (ov, idx, p)
                if best is None:
                    continue
                _ov, idx, p = best
                s = min(max(ws, p.src_in), p.src_out)
                e = min(max(we, p.src_in), p.src_out)
                out.append(
                    SubWord(
                        text=text,
                        start=p.out_start + (s - p.src_in),
                        end=p.out_start + (e - p.src_in),
                        clip_id=proj.id,
                        seg_id=seg.id,
                        word_idx=wi,
                        lang=lang,
                        src_start=s,
                        src_end=e,
                        piece=idx,
                    )
                )
    # words come in transcript order per clip; keep times monotonic
    prev = float("-inf")
    for w in out:
        if w.start < prev:
            w.start = prev
        if w.end < w.start:
            w.end = w.start
        prev = w.start
    return out


def words_by_ref(
    clips: Iterable[ClipInput | Project], pieces: Sequence[Piece], refs: Iterable[str]
) -> dict[str, SubWord]:
    """The words named by `refs` (`SubWord.ref`: "clip:segment:word") on the
    timeline of `pieces`, as `output_words` places them. A word that no piece
    shows (another layout of the same edit cuts a few frames elsewhere, and
    those frames were all that was left of it) is put where the pieces cut it
    out: with no length, on the edge of its clip's piece that lies nearest to
    it in the clip's own time. Refs that name no word, or a word of a clip
    without pieces, are left out."""
    clips = list(clips)
    wanted = set(refs)
    found = {w.ref: w for w in output_words(clips, pieces) if w.ref in wanted}
    projects: dict[str, Project] = {}
    for c in clips:
        projects.setdefault(_clip_of(c).id, _clip_of(c))
    by_clip: dict[str, list[tuple[int, Piece]]] = {}
    for k, p in enumerate(pieces):
        by_clip.setdefault(p.clip_id, []).append((k, p))
    for ref in sorted(wanted - found.keys()):
        try:
            cid, seg_s, idx_s = ref.rsplit(":", 2)
            seg_id, idx = int(seg_s), int(idx_s)
        except ValueError:
            continue
        proj, mine = projects.get(cid), by_clip.get(cid)
        seg = next((s for s in proj.segments if s.id == seg_id), None) if proj is not None else None
        if seg is None or not mine or not 0 <= idx < len(seg.words):
            continue
        w = seg.words[idx]
        ws, we = min(w.start, w.end), max(w.start, w.end)
        k, p = min(mine, key=lambda kp: max(kp[1].src_in - we, ws - kp[1].src_out, 0.0))
        s = min(max(ws, p.src_in), p.src_out)
        t = p.out_start + (s - p.src_in)
        found[ref] = SubWord(text=" ".join(w.text.split()), start=t, end=t, clip_id=cid, seg_id=seg_id,
                             word_idx=idx, lang=(proj.language or "").lower(), src_start=s, src_end=s, piece=k)
    return found


# ---- rules ------------------------------------------------------------------------------


@dataclass
class CueRules:
    """How cues look and how long they stay. All adjustable per reel."""

    max_lines: int = 2
    max_chars: int = 42  # per line
    min_duration: float = 1.0  # s on screen, unless the next cue must start sooner
    max_duration: float = 6.0  # s on screen
    max_cps: float = 17.0  # reading speed, characters (spaces included) per second
    min_gap_frames: int = 2  # blank frames between two cues
    lead_s: float = 0.08  # a cue appears at most this long before its first word
    linger_s: float = 0.3  # stays this long after its last word ...
    chain_gap_s: float = 0.25  # ... and closes a shorter gap to the next cue
    pause_s: float = 0.5  # a pause this long in the finished video ends the cue

    LIMITS = {
        "max_lines": (1, 3),
        "max_chars": (16, 80),
        "min_duration": (0.3, 3.0),
        "max_duration": (2.0, 12.0),
        "max_cps": (8.0, 40.0),
        "min_gap_frames": (0, 12),
        "lead_s": (0.0, 0.5),
        "linger_s": (0.0, 2.0),
        "chain_gap_s": (0.0, 2.0),
        "pause_s": (0.2, 3.0),
    }

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None, base: "CueRules | None" = None) -> "CueRules":
        """Rules from a (partial) dict over `base` (default: the defaults).
        Raises ValueError with a readable message for unknown keys or values
        out of range."""
        cur = asdict(base or cls())
        names = {f.name: f for f in fields(cls)}
        for k, v in (data or {}).items():
            if k not in names:
                raise ValueError(f"unknown subtitle rule {k!r}")
            lo, hi = cls.LIMITS[k]
            integer = names[k].type in ("int", int)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{k} must be a number")
            if integer and not float(v).is_integer():
                raise ValueError(f"{k} must be a whole number")
            if not lo <= v <= hi:
                raise ValueError(f"{k} must be between {lo} and {hi}")
            cur[k] = int(v) if integer else float(v)
        if cur["min_duration"] >= cur["max_duration"]:
            raise ValueError("min_duration must be shorter than max_duration")
        return cls(**cur)


DEFAULT_FRAME_S = 1 / 25  # gap unit when no frame grid is known


# ---- language rules ---------------------------------------------------------------------

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_CLOSERS = "\"'”’»)]}"
_SENT_END_RE = re.compile(r"(?:[.!?…]+|\.\.\.)[" + re.escape(_CLOSERS) + r"]*$")
_CLAUSE_RE = re.compile(r"[,;:–—][" + re.escape(_CLOSERS) + r"]*$")
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")
_PUNCT_ONLY = re.compile(r"^[\W_]+$")
_NUMBER_RE = re.compile(r"^[-+]?[$€£₺]?\d[\d.,:/]*(?:['’][^\W\d_]+)?%?$")
_ABBREV = {
    "dr", "prof", "doç", "yrd", "vb", "vs", "örn", "bkz", "mr", "mrs", "ms", "st",
    "no", "sn", "av", "op", "yy", "e.g", "i.e", "etc", "approx", "vol",
}

# Turkish particles written as a separate word that lean on the word before
# (the question particle with its person/tense endings, de/da, ki, ile, bile)
_TR_QUESTION = re.compile(
    r"^m[ıiuü](?:y[ıiuü]m|s[ıiuü]n(?:[ıiuü]z)?|y[ıiuü]z|d[ıiuü]r(?:lar|ler)?|"
    r"yd[ıiuü](?:m|n|k|n[ıiuü]z|lar|ler)?|ym[ıiuü]ş|ys[ae]|l[ae]r)?$"
)
_TR_LEANING = {"de", "da", "ki", "ile", "bile"}
# postpositions also follow the word they govern ("sizin için", "benim gibi");
# the long ones less strictly ("bir marka / tarafından desteklenmiyor" is fine)
_TR_POSTPOS = {"için", "gibi", "kadar", "göre", "ait", "dair", "üzere", "beri"}
_TR_POSTPOS_WEAK = {
    "sonra", "önce", "karşı", "doğru", "değil", "rağmen", "dolayı", "boyunca",
    "itibaren", "tarafından", "sayesinde", "yüzünden",
}
# after these a clause usually ends ("... edebildiğiniz için / çok da ...")
_TR_CLAUSE_POSTPOS = {"için", "rağmen", "dolayı", "sayesinde", "yüzünden"}
_TR_CONJ = {
    "ve", "ama", "çünkü", "fakat", "ancak", "veya", "veyahut", "yoksa", "oysa",
    "oysaki", "halbuki", "lakin", "eğer",
}
# determiners never end a line (like English articles); adverbs better not
_TR_DET = {"bir", "bu", "şu", "her", "herhangi", "hiçbir", "birkaç", "bazı", "bütün", "tüm"}
_TR_FORWARD = {"en", "daha", "çok", "pek", "gayet", "hiç", "şöyle", "böyle", "öyle", "hem"}
# Turkish marks most clause ends with a suffix instead of a comma: conditional
# (-sa/-se after a tense), -ken, -ınca, -ıp, -arak, -dığında, -madan
_TR_CLAUSE_SUFFIX = re.compile(
    r"(?:(?:yor|[aeıiuü]r|[dt][ıiuü]|m[ıiuü]ş|[ae]c[ae]k)y?s[ae](?:m|n|k|n[ıiuü]z|l[ae]r)?"
    r"|(?:yor|[aeıiuü]r|m[ıiuü]ş|[ae]c[ae]k)ken"
    r"|[^ü]y?[ıiuü]nc[ae]"
    r"|[ıiuü]p"
    r"|y?[ae]r[ae]k"
    r"|[dt][ıiuü]ğ[ıiuü]nd[ae]"
    r"|m[ae]d[ae]n)$"
)
_TR_CLAUSE_EXCEPT = {"gerek", "grup", "kulüp", "tip", "ip", "düşünce", "ince", "yürek", "kip"}
_EN_STRONG = {"a", "an", "the", "to"}
_EN_PREP = {
    "of", "in", "on", "at", "for", "with", "from", "by", "about", "into", "onto",
    "over", "under", "between", "through", "without", "within", "after", "before",
    "during", "across", "against", "among", "around", "behind", "below", "beneath",
    "beside", "beyond", "inside", "near", "outside", "toward", "towards", "upon",
    "via", "per", "than", "like",
}
_EN_DET = {
    "my", "your", "his", "her", "its", "our", "their", "this", "these", "those",
    "some", "any", "every", "each", "very", "more", "most", "not", "no",
}
# subjects and auxiliaries better stay with the verb that follows
_EN_AUX = {
    "i", "we", "they", "he", "she", "have", "has", "had", "will", "would", "can",
    "could", "should", "must", "might", "may", "shall", "do", "does", "did", "am",
    "is", "are", "was", "were", "be", "been", "being", "i'm", "i've", "i'll",
    "it's", "we're", "you're", "they're", "don't", "can't", "won't", "didn't",
}
_EN_DEGREE = {"very", "much", "more", "most", "less", "least", "too", "quite", "rather", "pretty"}
_EN_CONJ = {
    "and", "but", "or", "because", "so", "although", "though", "while", "if",
    "when", "whereas", "unless", "until", "which", "who", "where", "nor", "that",
}
_NUM_WORDS = {
    "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on",
    "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan", "yüz",
    "bin", "milyon", "milyar", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty", "thirty",
    "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
    "thousand", "million", "billion",
}
# units after a number; Turkish ones also with a case suffix ("saatte", "kiloluk")
_UNIT_STEMS = (
    "lira", "dolar", "euro", "avro", "kuruş", "kilo", "gram", "metre", "santim",
    "milimetre", "kilometre", "saniye", "dakika", "saat", "gün", "hafta", "yıl",
    "sene", "kişi", "tane", "adet", "kere", "defa", "sefer", "derece", "piksel",
    "megapiksel", "bin", "milyon", "milyar", "inç", "volt", "watt", "frame",
    "kare", "stop", "percent", "dollar", "pound", "year", "month", "week", "day",
    "hour", "minute", "second", "time", "people", "degree", "pixel", "megapixel",
    "inch", "meter", "metre", "kilometer", "mile", "gig", "episode",
)
_UNIT_SHORT = {
    "tl", "$", "€", "₺", "£", "kg", "g", "km", "m", "cm", "mm", "sn", "dk", "ay",
    "%", "gb", "mb", "tb", "kb", "mah", "fps", "k", "p", "hz", "khz", "mhz", "ghz",
    "w", "v", "mp", "x", "kat", "bit", "°", "kez", "f", "iso", "mbps", "ms",
}
_UNIT_BEFORE = {"yüzde", "%", "$", "€", "₺", "£", "no", "numara", "sayı", "iso", "f"}


def _lower(text: str, lang: str) -> str:
    if lang == "tr":
        return text.translate(_TR_LOWER).lower()
    return text.lower()


def _norm(text: str, lang: str) -> str:
    return _EDGE_PUNCT.sub("", _lower(text.strip(), lang))


def _is_punct_only(text: str) -> bool:
    return bool(_PUNCT_ONLY.match(text))


def _is_number(norm: str) -> bool:
    return bool(_NUMBER_RE.match(norm)) or norm in _NUM_WORDS


def _is_unit(norm: str) -> bool:
    if not norm:
        return False
    base = re.split(r"['’]", norm, maxsplit=1)[0]
    if base in _UNIT_SHORT:
        return True
    return any(base.startswith(stem) for stem in _UNIT_STEMS)


def _starts_upper(text: str) -> bool:
    for ch in text:
        if ch.isalpha():
            return ch.isupper()
        if ch.isdigit():
            return True
    return False


def _sentence_end(prev: str, nxt: str | None, lang: str) -> bool:
    """`prev` ends a sentence: final . ! ? … and the next word starts a new
    one (a capital or a digit; nothing follows). A Turkish ordinal ("3. bölüm"),
    an ellipsis trailing into lowercase text and an abbreviation do not."""
    if not _SENT_END_RE.search(prev):
        return False
    bare = prev.rstrip(_CLOSERS)
    if bare.endswith(".") and not bare.endswith(".."):
        stem = _lower(bare[:-1], lang).lstrip("\"'“‘«([{")
        if stem in _ABBREV:
            return False
    return nxt is None or _starts_upper(nxt)


def ends_sentence(text: str) -> bool:
    """`text` ends with sentence-final punctuation (not an abbreviation)."""
    toks = text.split()
    return bool(toks) and _sentence_end(toks[-1], None, "tr")


def _clause_end(prev: str) -> bool:
    return bool(_CLAUSE_RE.search(prev)) or bool(_SENT_END_RE.search(prev))


@dataclass
class _Boundary:
    """What lies between two words (index k: between word k-1 and word k)."""

    sentence: bool = False
    clause: bool = False
    conj: bool = False  # the next word is a conjunction that likes to start a line
    soft: bool = False  # a clause ends without punctuation (Turkish suffixes)
    glue: int = 0  # 0 none, 1 better not, 2 keep together, 3 never (punctuation token)
    pause: float = 0.0  # seconds of silence in the finished video
    cut_pause: bool = False  # a silence was cut here, or two clips meet


def _glue(a: str, b: str, na: str, nb: str, la: str, lb: str) -> int:
    """How strongly words a and b belong together (a line or cue should not
    break between them)."""
    if _is_punct_only(b):
        return 3
    if _is_number(na) and (_is_unit(nb) or _is_number(nb)) and not _clause_end(a):
        return 2
    if na in _UNIT_BEFORE and _is_number(nb):
        return 2
    if _is_number(na) and nb[:1].isalpha() and not _clause_end(a):
        return 1  # a number and what it counts ("400 photos", "iki hafta")
    if lb == "tr" and not _clause_end(a):
        if nb in _TR_LEANING or nb in _TR_POSTPOS or _TR_QUESTION.match(nb):
            return 2
        if nb in _TR_POSTPOS_WEAK:
            return 1
    if la == "en" and not _clause_end(a):
        if na in _EN_STRONG:
            return 2
        if na in _EN_PREP or na in _EN_DET or na in _EN_AUX or na in _EN_DEGREE:
            return 1
    if la == "tr" and not _clause_end(a):
        if na in _TR_DET:
            return 2
        if na in _TR_FORWARD:
            return 1
    # a name and its number ("iPhone 15", "Sony A7")
    if _starts_upper(a) and (_is_number(nb) or re.match(r"^[A-Z]+\d", b)) and not _clause_end(a):
        return 1
    return 0


def _conj(nb: str, nxt_norm: str | None, lang: str, recent: Sequence[str]) -> bool:
    if lang == "tr":
        if nb in _TR_CONJ:
            return True
        if nb == "ya" and nxt_norm in ("da", "de"):
            return True
        # "hem ... hem (de)", "ne ... ne", "ya ... ya": the first one starts the
        # pair; the second one must stay with it
        if nb in ("hem", "ne", "ya") and nb in recent:
            return nxt_norm in ("de", "da")  # "hem X hem de Y" may break before "hem de"
        return nb in ("hem", "ne", "ya")
    return nb in _EN_CONJ


def _soft_clause(na: str, lang: str, before: str = "") -> bool:
    """A Turkish clause ends after `na` (`before` is the word in front of it)."""
    if lang != "tr" or len(na) < 3 or na in _TR_CLAUSE_EXCEPT:
        return False
    if na in _TR_CLAUSE_POSTPOS:
        return True
    if na in ("sonra", "önce"):  # "aldıktan sonra", "gelmeden önce"
        return before.endswith(("tan", "ten", "dan", "den"))
    return len(na) >= 4 and bool(_TR_CLAUSE_SUFFIX.search(na))


def classify_boundaries(
    texts: Sequence[str],
    langs: Sequence[str],
    pauses: Sequence[float] | None = None,
    cut_pauses: Sequence[bool] | None = None,
) -> list[_Boundary]:
    """One `_Boundary` per position k in 1..n-1 (index 0 is unused)."""
    n = len(texts)
    norms = [_norm(t, lg) for t, lg in zip(texts, langs)]
    out = [_Boundary() for _ in range(n)]
    for k in range(1, n):
        a, b = texts[k - 1], texts[k]
        bd = out[k]
        bd.sentence = _sentence_end(a, b, langs[k - 1])
        bd.clause = not bd.sentence and _clause_end(a)
        bd.glue = _glue(a, b, norms[k - 1], norms[k], langs[k - 1], langs[k])
        nxt = norms[k + 1] if k + 1 < n else None
        bd.conj = not bd.sentence and _conj(norms[k], nxt, langs[k], norms[max(0, k - 5) : k])
        # a clause-final suffix, or one followed by a leaning particle ("çekerken bile")
        bd.soft = not bd.sentence and not bd.clause and (
            _soft_clause(norms[k - 1], langs[k - 1], norms[k - 2] if k >= 2 else "")
            or (
                k >= 2
                and norms[k - 1] in _TR_LEANING
                and not _clause_end(texts[k - 2])
                and _soft_clause(norms[k - 2], langs[k - 2])
            )
        )
        if pauses is not None:
            bd.pause = max(0.0, pauses[k])
        if cut_pauses is not None:
            bd.cut_pause = bool(cut_pauses[k])
    return out


# costs (see the module docstring)
CUE_BASE = 4.0  # every cue
CB_PLAIN, LB_PLAIN = 16.0, 6.0  # break between two ordinary words: cue / line
CB_SENT, LB_SENT, IB_SENT = 0.0, 4.5, 7.0  # sentence end: cue / line / inside a line
CB_CLAUSE, LB_CLAUSE, IB_CLAUSE = 2.0, 0.0, 3.0
CB_CONJ, LB_CONJ = 4.0, 0.5
CB_SOFT, LB_SOFT = 5.0, 1.5
GLUE_CB = {0: 0.0, 1: 6.0, 2: 40.0, 3: 200.0}
GLUE_LB = {0: 0.0, 1: 4.0, 2: 30.0, 3: 200.0}
ONE_WORD_CUE = 12.0
SHORT_CUE_CHARS, SHORT_CUE_COST = 16, 0.3  # per character below
ONE_WORD_LINE = 6.0
BALANCE, TOP_HEAVY = 0.15, 0.1  # per character of difference
READING = 2.0  # per character/second over the limit
TOO_SHORT = 30.0  # per second below the minimum duration
OVERFLOW = 1000.0  # per character over a line (only when nothing else is possible)


def _boundary_costs(bds: list[_Boundary], pause_s: float) -> tuple[list[float], list[float], list[float]]:
    """(cue break, line break, inside a line) cost of every boundary."""
    n = len(bds)
    cb = [0.0] * (n + 1)
    lb = [0.0] * (n + 1)
    ib = [0.0] * (n + 1)
    for k in range(1, n):
        bd = bds[k]
        if bd.sentence:
            c, l, i = CB_SENT, LB_SENT, IB_SENT
        elif bd.clause:
            c, l, i = CB_CLAUSE, LB_CLAUSE, IB_CLAUSE
        else:
            c, l, i = CB_PLAIN, LB_PLAIN, 0.0
        if bd.conj:
            c, l = min(c, CB_CONJ), min(l, LB_CONJ)
        if bd.soft:
            c, l = min(c, CB_SOFT), min(l, LB_SOFT)
        g = bd.glue
        if bd.pause >= pause_s and g == 1:
            # the speaker stopped: the pause outweighs a mild preference, but
            # not a number and its unit, a particle or an article
            g = 0
        c += GLUE_CB[g]
        l += GLUE_LB[g]
        p = bd.pause
        if p >= pause_s:
            extra = min(p, 3.0)
            c -= 2.0 + extra
            l += 10.0 + 5.0 * extra
            i += 25.0 + 15.0 * extra
        elif p >= pause_s / 2 or bd.cut_pause:
            c -= 2.0
            l -= 0.5
            i += 2.0
        cb[k], lb[k], ib[k] = c, max(l, 0.0), i
    return cb, lb, ib


# ---- line splitting -------------------------------------------------------------------------


def _split_lines(
    lens: Sequence[int],
    seps: Sequence[int],
    lb: Sequence[float],
    ib: Sequence[float],
    max_lines: int,
    max_chars: int,
) -> tuple[list[int], float]:
    """Best split of tokens 0..n-1 into at most `max_lines` lines. `lens[k]`
    is the length of token k, `seps[k]` the space before it (1/0),
    `lb[k]`/`ib[k]` the line-break/inside cost of the boundary before token
    k. Returns (line start indices, cost relative to one line); lines over
    `max_chars` are allowed only at a heavy cost (`OVERFLOW` per character).

    Dynamic programme whose state is the last line (start, end), so the
    balance between neighbouring lines is part of the cost; a line never runs
    on past `max_chars` by more than one token, which keeps it small."""
    n = len(lens)
    P = [0] * (n + 1)
    for k in range(n):
        P[k + 1] = P[k] + lens[k] + (seps[k] if k else 0)

    def width(a: int, b: int) -> int:
        return P[b] - P[a] - (seps[a] if a else 0)

    total = width(0, n)
    if total <= max_chars or max_lines <= 1 or n <= 1:
        return [0], OVERFLOW * max(0, total - max_chars)

    def line_cost(a: int, b: int) -> float | None:
        w = width(a, b)
        over = max(0, w - max_chars)
        if over and b > a + 1 and w - lens[b - 1] - seps[b - 1] > max_chars:
            return None  # over even without its last token: longer only gets worse
        return OVERFLOW * over + (ONE_WORD_LINE if b - a == 1 and n >= 3 else 0.0)

    INF = float("inf")
    best_cost, best_starts = INF, None
    # (start, end) of the last line -> (cost so far, line starts)
    states: dict[tuple[int, int], tuple[float, list[int]]] = {}
    for b in range(1, n):
        c = line_cost(0, b)
        if c is None:
            break
        states[(0, b)] = (c, [0])
    for m in range(2, max_lines + 1):
        nxt: dict[tuple[int, int], tuple[float, list[int]]] = {}
        for (a, b), (ca, starts) in states.items():
            wa = width(a, b)
            for e in range(b + 1, n + 1):
                lc = line_cost(b, e)
                if lc is None:
                    break
                if m == max_lines and e < n:
                    continue
                wb = width(b, e)
                c = ca + lc + lb[b] - ib[b] + BALANCE * abs(wa - wb)
                if wa > wb:
                    c += TOP_HEAVY * (wa - wb)
                if (b, e) not in nxt or c < nxt[(b, e)][0]:
                    nxt[(b, e)] = (c, starts + [b])
        for (_b, e), (c, starts) in nxt.items():
            if e == n and c + 5.0 * (m - 2) < best_cost:
                best_cost, best_starts = c + 5.0 * (m - 2), starts
        states = {k: v for k, v in nxt.items() if k[1] < n}
        if not states:
            break
    if best_starts is None:
        # far too long for the lines: spread it evenly over all of them
        m = min(max_lines, n)
        best_starts = [0]
        for k in range(1, m):
            b = bisect_left(P, total * k / m, best_starts[-1] + 1, n)
            best_starts.append(min(max(b, best_starts[-1] + 1), n - (m - k)))
        ends = best_starts[1:] + [n]
        best_cost = OVERFLOW * sum(max(0, width(a, b) - max_chars) for a, b in zip(best_starts, ends))
    return best_starts, best_cost


def _tokens(text: str) -> list[str]:
    return text.split()


def _join(tokens: Sequence[str]) -> str:
    out = ""
    for t in tokens:
        if out and not _is_punct_only(t):
            out += " "
        out += t
    return out


def wrap(text: str, rules: CueRules | None = None, lang: str = "tr") -> list[str]:
    """Break free text (a translation, a hand edit) into at most
    `rules.max_lines` lines of `rules.max_chars`, with the same preferences
    as the cue builder (punctuation, conjunctions, words that belong
    together, balanced lines with the longer one at the bottom). Text that
    cannot fit is still broken as well as possible (lines may then be too
    long; see `fits`)."""
    rules = rules or CueRules()
    toks = _tokens(text)
    if not toks:
        return []
    langs = [lang] * len(toks)
    bds = classify_boundaries(toks, langs)
    _cb, lb, ib = _boundary_costs(bds, rules.pause_s)
    lens = [len(t) for t in toks]
    seps = [0] + [0 if _is_punct_only(t) else 1 for t in toks[1:]]
    starts, _cost = _split_lines(lens, seps, lb, ib, rules.max_lines, rules.max_chars)
    ends = starts[1:] + [len(toks)]
    return [_join(toks[s:e]) for s, e in zip(starts, ends)]


def fits(lines: Sequence[str], rules: CueRules) -> bool:
    return 0 < len(lines) <= rules.max_lines and all(len(x) <= rules.max_chars for x in lines)


# ---- cues ----------------------------------------------------------------------------------------


@dataclass
class Cue:
    start: float  # finished-timeline seconds
    end: float
    lines: list[str]
    first: int  # index of its first word in the word list
    last: int  # one past its last word
    id: str = ""
    lang: str = ""
    slot_end: float = 0.0  # the latest it may end (next cue, maximum duration)
    flags: list[str] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)  # "clip:segment:word" of its words

    @property
    def text(self) -> str:
        return " ".join(self.lines)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "start": round(self.start, 4),
            "end": round(self.end, 4),
            "lines": list(self.lines),
            "text": self.text,
            "lang": self.lang,
            "slot_end": round(self.slot_end, 4),
            "flags": list(self.flags),
            "refs": list(self.refs),
        }


def cue_id(first_ref: str, last_ref: str) -> str:
    """Stable id from the cue's first and last word, so a cue keeps its id
    across rebuilds while its words stay the same."""
    return "c" + hashlib.sha1(f"{first_ref}|{last_ref}".encode()).hexdigest()[:10]


def _majority(values: Sequence[str], default: str) -> str:
    counts: dict[str, int] = {}
    for v in values:
        if v:
            counts[v] = counts.get(v, 0) + 1
    if not counts:
        return default
    return max(sorted(counts), key=lambda v: counts[v])


def build_cues(
    words: Sequence[SubWord],
    rules: CueRules | None = None,
    lang: str = "tr",
    *,
    frame_s: float | None = None,
    timeline_end: float | None = None,
) -> list[Cue]:
    """Group the words into cues and time them. `lang` is used for words
    without a language of their own. With `frame_s` (the timeline's frame
    duration), cue times sit on that frame grid and the minimum gap is
    `min_gap_frames` of it; `timeline_end` (the end of the finished video)
    keeps the last cue inside the video. Deterministic; linear in the number
    of words."""
    rules = rules or CueRules()
    n = len(words)
    if n == 0:
        return []
    texts = [w.text for w in words]
    langs = [(w.lang or lang) for w in words]
    st = [w.start for w in words]
    en = [w.end for w in words]
    pauses = [0.0] + [max(0.0, st[k] - en[k - 1]) for k in range(1, n)]
    cut_pauses = [False] * n
    for k in range(1, n):
        a, b = words[k - 1], words[k]
        if a.clip_id != b.clip_id:
            cut_pauses[k] = True
        elif a.piece != b.piece and b.src_start - a.src_end >= rules.pause_s:
            cut_pauses[k] = True  # the cuts removed a real pause here
    bds = classify_boundaries(texts, langs, pauses, cut_pauses)
    cb, lb, ib = _boundary_costs(bds, rules.pause_s)
    IB = [0.0] * (n + 1)
    for k in range(1, n):
        IB[k] = IB[k - 1] + ib[k]
    IB[n] = IB[n - 1]
    lens = [len(t) for t in texts]
    seps = [0] + [0 if _is_punct_only(t) else 1 for t in texts[1:]]
    P = [0] * (n + 1)
    for k in range(n):
        P[k + 1] = P[k] + lens[k] + seps[k]

    max_lines, maxc = rules.max_lines, rules.max_chars
    cap = maxc * max_lines + (max_lines - 1)
    fs = frame_s or DEFAULT_FRAME_S
    gap = rules.min_gap_frames * fs
    lead, max_dur, min_dur, cps = rules.lead_s, rules.max_duration, rules.min_duration, rules.max_cps
    INF = float("inf")

    best = [INF] * (n + 1)
    back = [0] * (n + 1)
    split: list[list[int] | None] = [None] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        we = en[j - 1]
        nxt = st[j] - lead if j < n else INF
        cbj = cb[j] if j < n else 0.0
        ibj = IB[j - 1]
        bj, kj, sj = INF, j - 1, None
        for i in range(j - 1, -1, -1):
            nw = j - i
            C = P[j] - P[i] - seps[i]
            s0 = st[i] - lead
            if nw > 1 and (C > cap or we - s0 > max_dur):
                break
            cost = best[i] + CUE_BASE + cbj + (ibj - IB[i])
            starts = None
            if C > maxc:
                if nw == 1 or max_lines == 1:
                    if nw > 1:
                        break
                    cost += OVERFLOW * (C - maxc)  # one word longer than a line
                elif max_lines == 2:
                    # line break at k: first line i..k-1, second k..j-1
                    lo_k = bisect_left(P, P[j] - maxc - 1, i + 1, j)
                    hi_k = bisect_right(P, P[i] + seps[i] + maxc, i + 1, j)
                    bs, bk = INF, -1
                    for k in range(max(lo_k - 1, i + 1), min(hi_k + 1, j)):
                        l1 = P[k] - P[i] - seps[i]
                        l2 = P[j] - P[k] - seps[k]
                        if l1 > maxc or l2 > maxc:
                            continue
                        c = lb[k] - ib[k] + BALANCE * abs(l1 - l2)
                        if l1 > l2:
                            c += TOP_HEAVY * (l1 - l2)
                        if nw >= 3 and (k - i == 1 or j - k == 1):
                            c += ONE_WORD_LINE
                        if c < bs:
                            bs, bk = c, k
                    if bk < 0:
                        break  # cannot fit; adding words in front never helps
                    cost += bs
                    starts = [0, bk - i]
                else:
                    st_rel, c = _split_lines(
                        lens[i:j], [0] + seps[i + 1 : j], [0.0] + lb[i + 1 : j],
                        [0.0] + ib[i + 1 : j], max_lines, maxc,
                    )
                    if c >= OVERFLOW:
                        break
                    cost += c
                    starts = st_rel
            # time on screen before the next cue has to start
            avail = min(nxt - gap, s0 + max_dur) - s0
            if C > cps * avail:
                cost += READING * (C / max(avail, 0.2) - cps)
            if avail < min_dur:
                cost += TOO_SHORT * (min_dur - max(avail, 0.0))
            if nw == 1:
                cost += ONE_WORD_CUE
            if C < SHORT_CUE_CHARS:
                cost += SHORT_CUE_COST * (SHORT_CUE_CHARS - C)
            if cost < bj:
                bj, kj, sj = cost, i, starts
        best[j], back[j], split[j] = bj, kj, sj

    spans: list[tuple[int, int, list[int] | None]] = []
    j = n
    while j > 0:
        i = back[j]
        spans.append((i, j, split[j]))
        j = i
    spans.reverse()

    cues: list[Cue] = []
    for i, j, starts in spans:
        toks = texts[i:j]
        if starts is None:
            if P[j] - P[i] - seps[i] <= maxc or j - i == 1:
                starts = [0]
            else:
                starts, _c = _split_lines(
                    lens[i:j], [0] + seps[i + 1 : j], [0.0] + lb[i + 1 : j],
                    [0.0] + ib[i + 1 : j], max_lines, maxc,
                )
        ends = starts[1:] + [j - i]
        lines = [_join(toks[a:b]) for a, b in zip(starts, ends)]
        refs = [words[k].ref for k in range(i, j)]
        cues.append(
            Cue(
                start=0.0,
                end=0.0,
                lines=lines,
                first=i,
                last=j,
                id=cue_id(refs[0], refs[-1]),
                lang=_majority(langs[i:j], lang),
                refs=refs,
            )
        )
    time_cues(cues, words, rules, frame_s=frame_s, timeline_end=timeline_end)
    return cues


def time_cues(
    cues: list[Cue],
    words: Sequence[SubWord],
    rules: CueRules,
    *,
    frame_s: float | None = None,
    timeline_end: float | None = None,
) -> None:
    """Set start/end/slot_end and timing flags of cues whose words are known.

    start: `lead_s` before the first word (on the frame grid: the first frame
    at or after that), never before the previous cue's end plus the gap.
    end: the latest of (last word + linger, start + minimum duration, start +
    reading time at `max_cps`), but never past the slot: the next cue's start
    minus the gap, or start + maximum duration. A gap to the next cue shorter
    than `chain_gap_s` is closed down to the minimum gap. A cue is on screen
    for at least one frame (the next one waits if it must)."""
    if not cues:
        return
    unit = frame_s or None
    gap_units = rules.min_gap_frames if unit else rules.min_gap_frames * DEFAULT_FRAME_S

    def to_u(t: float) -> float:
        return t / unit if unit else t

    def from_u(x: float) -> float:
        return x * unit if unit else x

    def ceil_u(x: float) -> float:
        return float(math.ceil(x - 1e-6)) if unit else x

    def round_u(x: float) -> float:
        return float(math.floor(x + 0.5)) if unit else x

    def floor_u(x: float) -> float:
        return float(math.floor(x + 1e-6)) if unit else x

    min_vis = 1.0 if unit else DEFAULT_FRAME_S
    nominal = [
        ceil_u(to_u(max(0.0, words[c.first].start - rules.lead_s))) for c in cues
    ]
    prev_end = -math.inf
    for idx, c in enumerate(cues):
        s = max(nominal[idx], prev_end + gap_units)
        chars = sum(len(x) for x in c.lines) + max(0, len(c.lines) - 1)
        we = to_u(words[c.last - 1].end)
        desired = max(
            we + to_u(rules.linger_s),
            s + to_u(rules.min_duration),
            s + to_u(chars / rules.max_cps),
        )
        slot = s + floor_u(to_u(rules.max_duration))
        if idx + 1 < len(cues):
            slot = min(slot, nominal[idx + 1] - gap_units)
        elif timeline_end is not None:
            slot = min(slot, floor_u(to_u(timeline_end)))
        e = min(round_u(desired), slot)
        if 0 < slot - e < to_u(rules.chain_gap_s):
            e = slot
        if e < s + min_vis:
            e = s + min_vis
            slot = max(slot, e)
        c.start, c.end, c.slot_end = from_u(s), from_u(e), from_u(max(slot, e))
        prev_end = e
        flags = [f for f in c.flags if f not in ("fast", "short", "long", "long_line")]
        dur = c.end - c.start
        if dur > 0 and chars / dur > rules.max_cps + 0.5:
            flags.append("fast")
        if dur < rules.min_duration - 1e-6:
            flags.append("short")
        if words[c.last - 1].end - words[c.first].start > rules.max_duration + 1e-6:
            flags.append("long")
        if any(len(x) > rules.max_chars for x in c.lines) or len(c.lines) > rules.max_lines:
            flags.append("long_line")
        c.flags = flags


def retime_cues(
    cues: Sequence[dict],
    words: dict[str, SubWord],
    rules: CueRules | None = None,
    *,
    frame_s: float | None = None,
    timeline_end: float | None = None,
) -> list[Cue]:
    """Built cues (`Cue.to_dict`, with their refs) timed again on another
    timeline, where `words` (by ref, see `words_by_ref`) lie on it: the same
    cues with the same lines, timed by `time_cues` as `build_cues` times the
    cues it makes. So each cue keeps its relation to its words (on the
    timeline it was built on it gets back exactly the times it has), never
    overlaps the next and keeps its place in the order. A cue goes by the
    first and the last of its words that `words` has; a cue with none of them
    follows the one before it (from where that one's last word ends)."""
    rules = rules or CueRules()
    out: list[Cue] = []
    spans: list[SubWord] = []  # one per cue: from its first word's start to its last word's end
    prev_start = prev_end = 0.0
    for i, c in enumerate(cues):
        mine = [words[r] for r in c.get("refs") or [] if r in words]
        s, e = (mine[0].start, mine[-1].end) if mine else (prev_end, prev_end)
        s = max(s, prev_start)  # (as `output_words` keeps them: starts never go back)
        e = max(e, s)
        prev_start, prev_end = s, e
        spans.append(SubWord(text=c.get("text") or "", start=s, end=e))
        out.append(Cue(start=0.0, end=0.0, lines=list(c.get("lines") or []), first=i, last=i + 1,
                       id=c.get("id") or "", lang=c.get("lang") or "", flags=list(c.get("flags") or []),
                       refs=list(c.get("refs") or [])))
    time_cues(out, spans, rules, frame_s=frame_s, timeline_end=timeline_end)
    return out


def reading_end(start: float, slot_end: float, end: float, text_len: int, rules: CueRules) -> float:
    """End time for a cue whose text changed (a translation): at least its
    current end, longer when the new text needs more reading time, never past
    its slot."""
    want = start + text_len / rules.max_cps
    return max(end, min(want, slot_end))


# ---- subtitle files ---------------------------------------------------------------------------------


def _get(c: Any, key: str):
    return c[key] if isinstance(c, dict) else getattr(c, key)


def _ms(t: float) -> int:
    return max(0, int(math.floor(t * 1000 + 0.5)))


def _stamp(t: float, sep: str) -> str:
    ms = _ms(t)
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _clean_lines(c: Any) -> list[str]:
    lines = [" ".join(str(x).split()) for x in (_get(c, "lines") or [])]
    lines = [x.replace("-->", "->") for x in lines if x]
    return lines


def _file_cues(cues: Iterable[Any]) -> list[tuple[int, int, list[str]]]:
    """(start ms, end ms, lines) of the cues that have text, in time order,
    each at least 1 ms long and never overlapping the next: a cue ends where
    the next one starts, and a cue that starts in the same millisecond as
    the one before (or inside its first millisecond) starts where that one
    ends."""
    rows = []
    for c in cues:
        lines = _clean_lines(c)
        if not lines:
            continue
        rows.append([_ms(_get(c, "start")), _ms(_get(c, "end")), lines])
    rows.sort(key=lambda r: r[0])
    for k, r in enumerate(rows):
        if k:
            r[0] = max(r[0], rows[k - 1][1])
        if k + 1 < len(rows):
            r[1] = min(r[1], rows[k + 1][0])
        r[1] = max(r[1], r[0] + 1)
    return [tuple(r) for r in rows]  # type: ignore[misc]


def to_srt(cues: Iterable[Any]) -> str:
    """SubRip: numbered from 1, `HH:MM:SS,mmm --> HH:MM:SS,mmm`, one or two
    text lines, a blank line after each cue. Cues without text are left out."""
    out: list[str] = []
    for n, (s, e, lines) in enumerate(_file_cues(cues), start=1):
        out.append(f"{n}\n{_stamp(s / 1000, ',')} --> {_stamp(e / 1000, ',')}\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


def _vtt_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_vtt(cues: Iterable[Any]) -> str:
    """WebVTT: `WEBVTT` header, `HH:MM:SS.mmm --> HH:MM:SS.mmm`, escaped text."""
    out = ["WEBVTT\n"]
    for s, e, lines in _file_cues(cues):
        out.append(
            f"{_stamp(s / 1000, '.')} --> {_stamp(e / 1000, '.')}\n"
            + "\n".join(_vtt_escape(x) for x in lines)
            + "\n"
        )
    return "\n".join(out)
