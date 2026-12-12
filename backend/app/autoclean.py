"""Automatic language-level clean-up of a reel: repeated takes, false starts
and filler sounds.

Pipeline (`analyze_reel`):
  1. Collect the words of every clip in running order. A word belongs to a
     clip when its midpoint lies inside the clip's source window (the same
     rule split/merge uses). Live (not yet removed) words get one global index.
  2. A deterministic pass (no model): a small lexicon of pure hesitation sounds
     and immediate word repeats, each with a confidence.
  3. Unless disabled, the reel is cut into chunks of about MAX_CHUNK_WORDS at
     clip boundaries and each chunk is sent to Claude (`llm.run_json`) as a
     numbered transcript with clip headers, pause markers and read-only context
     from the neighbouring clips.
  4. The model's answer is validated strictly, merged with the deterministic
     hits, split at clip boundaries and turned into suggestions that map back
     to (segment_id, word_index) pairs.
  5. The result is stored as a sidecar `media/reels/<reel_id>.autoclean.json`,
     together with still-valid applied suggestions of the previous run and,
     for words Claude did not read this time (a failed part, Claude not
     used), what Claude suggested or the user rejected there before.
     Nothing in the clips changes until `apply_suggestions`; each applied
     suggestion records the words it flipped, so `revert_suggestions` can undo
     exactly that.

The transcript, chunking, model runner and sidecar helpers are shared with
`proofread` and live in `reeltext`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any, Callable

from . import reeltext, storage
from .models import Project, Word
from .reeltext import (  # noqa: F401 - re-exported: autoclean.build_transcript etc.
    CHUNK_TIMEOUT_S,
    CONTEXT_WORDS,
    MAX_CHUNK_WORDS,
    PAUSE_S,
    Cancelled,
    Chunk,
    ClipWords,
    Piece,
    ProgressFn,
    Transcript,
    WordEdit,
    WordRef,
    as_int,
    build_transcript,
    clip_word_refs,
    fmt_pause,
    make_chunks,
    normalize,
    plain_text,
)
from .reeltext import split_long as _split_long  # noqa: F401

log = logging.getLogger("kitcut.autoclean")

OVER_REMOVAL_FRACTION = 0.6  # flag suggestions that would remove more of a clip
DEFAULT_MIN_CONFIDENCE = 0.7  # threshold for "apply all"
KINDS = ("retake", "false_start", "filler")
RESULT_VERSION = 1


# ---- prompt ---------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an experienced video editor. You clean up the transcript of a talking-head YouTube video. The speaker talks mostly Turkish, sometimes English. They record several clips per video and often say a sentence again and again until it comes out right. Choose the words to CUT so that the final video contains only the clean, final version of everything said. Cutting words cuts the video, so a wrong cut destroys content.

INPUT
- Every word carries its index: [57]bugün. Refer to words only by these indices.
- "### Clip k of n" starts a recorded clip. Clips play in the order shown, so one passage can continue from one clip into the next.
- "(pause 1.4s)" is silence between words. A pause followed by the same idea again is strong evidence of a restart.
- "(already cut)" marks words the editor removed earlier. They are not in the video and cannot be chosen.
- Text under READ-ONLY CONTEXT has no indices and cannot be cut. Use it only to understand what comes before or after.
- The text comes from speech recognition. Expect misspellings, wrong word boundaries, odd punctuation and missed or invented short words. Judge by meaning and sound, not by exact spelling.

WHAT TO CUT
1. retake: the speaker says the same sentence or passage more than once, often after a pause and sometimes with different wording. Cut every earlier attempt and keep the LAST complete one. If the last attempt breaks off and an earlier attempt is complete, keep the complete one and cut the others. Cut an earlier attempt from its first word up to the word just before the kept attempt starts, including fillers between them. A retake can be several sentences long and can cross a clip boundary: if a clip starts by redoing the end of the previous clip, cut the earlier version at the end of the previous clip. If an attempt that the following READ-ONLY CONTEXT redoes is at the end of your text, cut it.
2. false_start: an abandoned beginning or a stumble inside a sentence. Examples: "Bugün size… bugün sizlere yeni bir kamera" (cut "Bugün size"); "ben ben gittim" (cut one "ben"); "sizl- sizlere" (cut the broken word); "salı, pardon, çarşamba günü" (cut "salı, pardon," when the second word replaces the first). Cut only the abandoned part, so that the remaining words read as one clean sentence.
Short remarks the speaker makes to themselves about a failed attempt ("pardon", "bir daha", "baştan alıyorum", "olmadı", "neyse" right after giving up on a sentence) belong to that mistake: cut them together with it, with the same kind.
3. filler: hesitation sounds with no meaning, such as ııı, ıı, eee, ee, ööö, hmm, hım, ıhm, mmm, uh, um, erm. "şey" is a filler only when it is a pure hesitation sound (for example "bu lensin, şey, odak uzaklığı"); keep it whenever it means "thing" or "something" ("bir şey", "her şey", "o şey", "şeyler"). Keep discourse words that carry meaning or tone, such as yani, işte, aslında, hani, bakın, tamam, evet, so, well, like: the video should keep the speaker's natural voice.

WHAT NOT TO CUT
- Never cut content that is not said again later. Whatever you cut as a retake must appear in the attempt you keep.
- Repetition on purpose is not a mistake: emphasis ("çok çok önemli", "asla, ama asla"), Turkish reduplication ("yavaş yavaş", "tek tek", "güle güle", "koşa koşa"), a rhetorical repeat, or a summary that restates earlier points at the end.
- Do not cut anything that is not one of the three kinds above: no asides, jokes, digressions or weak sentences, and nothing because it is informal, ungrammatical or could be phrased better.
- When you are unsure, give a lower confidence instead of guessing. When you are very unsure, leave the words in.

After your cuts, the remaining words must read as natural, complete sentences, with nothing missing and nothing said twice.

OUTPUT
Return "removals", a list of ranges {start, end, kind, confidence, note}:
- start and end: inclusive word indices of one continuous run of words. Use separate ranges for separate problems.
- kind: "retake", "false_start" or "filler".
- confidence: 0 to 1, how sure you are that the cut is right and safe. Around 0.9 or more: obvious. 0.6 to 0.8: likely. Below 0.5: doubtful.
- note: a few words in English saying what is cut, for example "earlier take of the intro".
Return an empty list when nothing needs cutting."""

TASK_PROMPT = """\
This is part {part} of {parts} of the video. Find every repeated take, false start and filler in the transcript below and return the removals. Use only word indices from {lo} to {hi}."""

SCHEMA: dict = {
    "type": "object",
    "properties": {
        "removals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "integer", "minimum": 0},
                    "end": {"type": "integer", "minimum": 0},
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "note": {"type": "string"},
                },
                "required": ["start", "end", "kind", "confidence", "note"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["removals"],
    "additionalProperties": False,
}


# ---- transcript ----------------------------------------------------------------------------


def numbered_lines(words: list[WordRef]) -> list[str]:
    """Words as `[gidx]text`, a new line at every pause ≥ PAUSE_S (with a
    pause marker) and at ASR segment changes; runs of removed words collapse
    into one "(already cut)" marker."""
    lines: list[str] = []
    cur: list[str] = []
    prev: WordRef | None = None
    in_cut = False
    for w in words:
        if prev is not None:
            gap = w.start - prev.end
            if gap >= PAUSE_S:
                if cur:
                    lines.append(" ".join(cur))
                    cur = []
                lines.append(fmt_pause(gap))
                in_cut = False
            elif w.seg_id != prev.seg_id and cur:
                lines.append(" ".join(cur))
                cur = []
                in_cut = False
        if w.removed:
            if not in_cut:
                cur.append("(already cut)")
                in_cut = True
        else:
            in_cut = False
            cur.append(f"[{w.gidx}]{w.text.strip()}")
        prev = w
    if cur:
        lines.append(" ".join(cur))
    return lines


def render_chunk(ch: Chunk, n_clips: int) -> str:
    out: list[str] = []
    if ch.before:
        out.append(
            "READ-ONLY CONTEXT: the end of the previous clip "
            "(edited separately; nothing here can be cut):"
        )
        out.append(plain_text(ch.before))
        out.append("")
    for pc in ch.pieces:
        header = f"### Clip {pc.clip_pos + 1} of {n_clips}"
        out.append(header + (" (continued)" if pc.continued else ""))
        out.extend(numbered_lines(pc.words))
        out.append("")
    if ch.after:
        out.append(
            "READ-ONLY CONTEXT: the start of the next clip "
            "(edited separately; nothing here can be cut):"
        )
        out.append(plain_text(ch.after))
    return "\n".join(out).rstrip() + "\n"


# ---- ranges -----------------------------------------------------------------------


@dataclass
class Range:
    start: int  # inclusive global indices of live words
    end: int
    kind: str
    confidence: float
    note: str
    source: str  # "claude" | "lexicon" | "claude+lexicon"
    strong: bool = True  # lexicon only: a high-precision hit


def validate_removals(data: Any, lo: int, hi: int) -> tuple[list[Range], list[str]]:
    """Strictly check the model's answer against the chunk's editable range
    [lo, hi]. Returns the accepted ranges and a note per rejected item."""
    if not isinstance(data, dict) or not isinstance(data.get("removals"), list):
        return [], ["answer had no 'removals' list"]
    ok: list[Range] = []
    bad: list[str] = []
    for item in data["removals"]:
        if not isinstance(item, dict):
            bad.append("non-object item")
            continue
        s, e = as_int(item.get("start")), as_int(item.get("end"))
        kind = item.get("kind")
        conf = item.get("confidence")
        if s is None or e is None:
            bad.append(f"non-integer range {item.get('start')!r}-{item.get('end')!r}")
            continue
        if s > e:
            bad.append(f"reversed range {s}-{e}")
            continue
        if s < lo or e > hi:
            bad.append(f"range {s}-{e} outside {lo}-{hi}")
            continue
        if kind not in KINDS:
            bad.append(f"unknown kind {kind!r}")
            continue
        if isinstance(conf, bool) or not isinstance(conf, (int, float)):
            bad.append(f"bad confidence {conf!r}")
            continue
        note = " ".join(str(item.get("note") or "").split())[:160]
        ok.append(Range(s, e, kind, min(1.0, max(0.0, float(conf))), note, "claude"))
    return ok, bad


def _sources(rs: list[Range]) -> str:
    return "+".join(sorted({part for r in rs for part in r.source.split("+")}))


def merge_ranges(ranges: list[Range]) -> list[Range]:
    """Combine overlapping ranges without letting an uncertain range swallow a
    more certain one, so the result may contain ranges that share words:
    - identical spans merge (kind and note from the model's range if there is
      one; the highest confidence wins, e.g. model and lexicon agreeing);
    - a range inside a larger one of the same kind and at least the same
      confidence is absorbed (applying the larger one removes it anyway);
    - overlapping ranges of the same kind and confidence are joined;
    - everything else stays separate: a sure "ııı" inside an uncertain retake
      keeps its own suggestion, so neither "apply all" nor rejecting the
      retake loses it."""
    by_span: dict[tuple[int, int], list[Range]] = {}
    for r in ranges:
        by_span.setdefault((r.start, r.end), []).append(r)
    items: list[Range] = []
    for (start, end), group in by_span.items():
        best = max(group, key=lambda r: (r.source == "claude", r.confidence))
        conf = max(r.confidence for r in group)
        items.append(Range(start, end, best.kind, conf, best.note, _sources(group), best.strong))

    def size(r: Range) -> int:
        return r.end - r.start

    changed = True
    while changed:
        changed = False
        items.sort(key=lambda r: (r.start, -r.end, r.kind))
        for a in items:
            for b in items:
                if a is b or a.kind != b.kind or b.start > a.end or a.start > b.end:
                    continue
                if a.start <= b.start and b.end <= a.end and a.confidence >= b.confidence:
                    a.source = _sources([a, b])  # b lies inside a: absorbed
                elif abs(a.confidence - b.confidence) < 1e-9:
                    big = a if size(a) >= size(b) else b
                    a.start, a.end = min(a.start, b.start), max(a.end, b.end)
                    a.note, a.source = big.note, _sources([a, b])
                else:
                    continue
                items.remove(b)
                changed = True
                break
            if changed:
                break
    items.sort(key=lambda r: (r.start, -r.end, r.kind))
    return items


# ---- deterministic pre-pass ---------------------------------------------------------

_SENTENCE_END = re.compile(r"[.!?…:;]\W*$")

# (pattern on the normalised token, confidence, strong). "strong" hits stay
# even when the model did not confirm them.
_FILLERS: list[tuple[re.Pattern, float, bool]] = [
    (re.compile(p), c, s)
    for p, c, s in (
        (r"ı{2,}h*", 0.9, True),  # ıı, ııı
        (r"ı+h+ı*m+", 0.85, True),  # ıhm, ıhım
        (r"e{3,}h*", 0.85, True),  # eee
        (r"e{2}h?", 0.7, False),  # ee: can also be a meaningful "Ee?" ("so?")
        (r"ö{2,}h*", 0.85, True),  # ööö
        (r"h+m+", 0.85, True),  # hm, hmm
        (r"h+ı+m+", 0.8, True),  # hım, hımm
        (r"m{2,}", 0.6, False),  # mm, mmm: can be agreement
        (r"u+h+", 0.85, True),  # uh
        (r"u+h*m+", 0.85, True),  # um, umm, uhm
        (r"e+r+m+", 0.8, True),  # erm
    )
]

# Words whose immediate repetition is usually deliberate (emphasis or Turkish
# reduplication): never flagged.
_REDUPLICATION_OK = {
    "çok", "yavaş", "sık", "tek", "bol", "yeni", "ağır", "derin", "uzun", "kısa",
    "parça", "adım", "gün", "yer", "ayrı", "teker", "birer", "ikişer", "güzel",
    "hızlı", "sıcak", "soğuk", "ara", "kat", "sıra", "hayır", "evet", "tamam",
    "peki", "hadi", "haydi", "bak", "gel", "dur", "güle", "seve", "bile", "koşa",
    "gide", "döne", "ağlaya", "dans", "ha", "he", "hah", "haha", "very", "really",
    "so", "no", "yes", "yeah", "bye", "had", "is", "ok", "okay", "go", "now",
}
# Function words whose immediate repetition is almost always a stumble.
_STUTTER_PRONE = {
    "ben", "sen", "o", "biz", "siz", "onlar", "bu", "şu", "ve", "ama", "ile", "de",
    "da", "ki", "için", "gibi", "ne", "şimdi", "the", "a", "an", "i", "and", "to",
    "of", "in", "it", "we", "you", "this", "my",
}


def filler_hit(text: str) -> tuple[float, bool] | None:
    n = normalize(text)
    if not n:
        return None
    for pat, conf, strong in _FILLERS:
        if pat.fullmatch(n):
            return conf, strong
    return None


def lexicon_pass(t: Transcript) -> list[Range]:
    """Filler sounds and immediate repeats, per clip, over live words only."""
    out: list[Range] = []
    for c in t.clips:
        live = c.live
        for w in live:
            hit = filler_hit(w.text)
            if hit is not None:
                conf, strong = hit
                out.append(
                    Range(w.gidx, w.gidx, "filler", conf, "hesitation sound", "lexicon", strong)
                )
        i = 0
        while i < len(live):
            n = normalize(live[i].text)
            j = i
            # a run of the same word; a sentence end ("netleme. Netleme") breaks it
            while (
                j + 1 < len(live)
                and n
                and not _SENTENCE_END.search(live[j].text)
                and normalize(live[j + 1].text) == n
            ):
                j += 1
            if j > i and filler_hit(live[i].text) is None and not n.isdigit():
                if n not in _REDUPLICATION_OK:
                    conf = 0.75 if n in _STUTTER_PRONE else 0.55
                    if any(live[k + 1].start - live[k].end >= PAUSE_S for k in range(i, j)):
                        conf = round(min(0.85, conf + 0.15), 2)
                    # keep the last occurrence, cut the earlier ones
                    out.append(
                        Range(
                            live[i].gidx, live[j - 1].gidx, "false_start", conf,
                            "repeated word", "lexicon", False,
                        )
                    )
            i = j + 1
    return out


# ---- suggestions ---------------------------------------------------------------------


def _suggestion_id(clip_id: str, kind: str, refs: list[list[int]]) -> str:
    raw = json.dumps([clip_id, kind, refs], separators=(",", ":"))
    return "ac_" + hashlib.sha1(raw.encode()).hexdigest()[:12]


def to_suggestions(ranges: list[Range], t: Transcript, context: int = 6) -> list[dict]:
    """Split each range at clip boundaries and map it back to
    (segment_id, word_index) pairs, with a little surrounding text."""
    clip_live = {c.pos: c.live for c in t.clips}
    out: list[dict] = []
    for r in ranges:
        words = [w for w in t.live[r.start : r.end + 1] if not w.removed]
        for pos, grp in groupby(words, key=lambda w: w.clip_pos):
            grp = list(grp)
            if not grp:
                continue
            live = clip_live[pos]
            first = grp[0].gidx - live[0].gidx  # live indices are contiguous per clip
            last = first + len(grp) - 1
            refs = [[w.seg_id, w.word_idx] for w in grp]
            out.append(
                {
                    "id": _suggestion_id(grp[0].clip_id, r.kind, refs),
                    "clip_id": grp[0].clip_id,
                    "clip_index": pos,
                    "words": refs,
                    "word_texts": [w.text for w in grp],
                    "kind": r.kind,
                    "confidence": round(r.confidence, 2),
                    "note": r.note,
                    "source": r.source,
                    "text": reeltext.join_words(grp),
                    "before": reeltext.join_words(live[max(0, first - context) : first]),
                    "after": reeltext.join_words(live[last + 1 : last + 1 + context]),
                    "start": round(grp[0].start, 3),
                    "end": round(grp[-1].end, 3),
                    "status": "suggested",
                    "flagged": False,
                    "flag_reason": None,
                }
            )
    # Two ranges can leave the same words of a clip (one across a clip
    # boundary, a surer one of the same kind inside it): one suggestion per
    # id, the surer one wins.
    best: dict[str, dict] = {}
    for s in out:
        if s["id"] not in best or s["confidence"] > best[s["id"]]["confidence"]:
            best[s["id"]] = s
    return list(best.values())


def flag_over_removal(
    suggestions: list[dict], t: Transcript, limit: float = OVER_REMOVAL_FRACTION
) -> list[dict]:
    """Per-clip removal fractions; suggestions in a clip that would lose more
    than `limit` of its live words are flagged (excluded from "apply all").
    Suggestions may share words, so distinct words are counted."""
    stats: list[dict] = []
    for c in t.clips:
        n_live = len(c.live)
        mine = [s for s in suggestions if s["clip_id"] == c.clip_id and s["clip_index"] == c.pos]
        n_cut = len({tuple(ref) for s in mine for ref in s["words"]})
        frac = n_cut / n_live if n_live else 0.0
        flagged = n_live > 0 and frac > limit
        if flagged:
            reason = (
                f"would remove {round(frac * 100)}% of clip {c.pos + 1}; "
                "check that this whole clip is really a failed take"
            )
            for s in mine:
                s["flagged"] = True
                s["flag_reason"] = reason
        stats.append(
            {
                "clip_id": c.clip_id,
                "clip_index": c.pos,
                "words": n_live,
                "suggested_words": n_cut,
                "fraction": round(frac, 3),
                "flagged": flagged,
            }
        )
    return stats


# ---- persistence ------------------------------------------------------------------------

_LOCK = reeltext.LOCK  # shared with proofread


def result_path(reel_id: str) -> Path:
    """`media/reels/<reel_id>.autoclean.json` (see `reeltext.sidecar_path`)."""
    return reeltext.sidecar_path(reel_id, "autoclean")


def load_result(reel_id: str) -> dict | None:
    data = reeltext.read_json(result_path(reel_id))
    if not isinstance(data, dict):
        return None
    data["counts"] = status_counts(data)
    return data


def status_counts(result: dict) -> dict:
    """Per-status counts for the UI ("23 removed, 4 to check"); `flagged`
    counts the still-suggested ones that are flagged."""
    counts = {"suggested": 0, "applied": 0, "rejected": 0, "flagged": 0}
    for s in result.get("suggestions", []):
        st = s.get("status")
        if st in counts:
            counts[st] += 1
        if st == "suggested" and s.get("flagged"):
            counts["flagged"] += 1
    counts["total"] = len(result.get("suggestions", []))
    return counts


def save_result(reel_id: str, result: dict) -> None:
    result.pop("name", None)
    result.pop("id", None)
    result["counts"] = status_counts(result)
    reeltext.write_json_atomic(result_path(reel_id), result)


# ---- analysis ----------------------------------------------------------------------------


def _run_model(
    chunks: list[Chunk],
    t: Transcript,
    progress: ProgressFn,
    cancelled: Callable[[], bool],
) -> tuple[list[Range], set[int], dict]:
    """Send chunks to Claude. Returns the validated ranges, the indices of the
    chunks that succeeded, and a report."""
    payloads, info = reeltext.run_chunks(
        chunks,
        request=lambda i, ch: (
            TASK_PROMPT.format(part=i + 1, parts=len(chunks), lo=ch.lo, hi=ch.hi),
            render_chunk(ch, t.n_clips),
        ),
        system=SYSTEM_PROMPT,
        schema=SCHEMA,
        validate=lambda data, ch: validate_removals(data, ch.lo, ch.hi),
        progress=progress,
        cancelled=cancelled,
        name="autoclean",
    )
    ranges = [r for i in sorted(payloads) for r in payloads[i]]
    return ranges, set(payloads), info


def analyze_reel(
    reel_id: str,
    *,
    use_llm: bool = True,
    progress: ProgressFn | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    max_chunk_words: int = MAX_CHUNK_WORDS,
) -> dict:
    """Analyse a reel and store the suggestions (clips are not changed).
    Returns a short summary; the full result is in the sidecar."""
    progress = progress or (lambda v, m="": None)
    cancelled = is_cancelled or (lambda: False)

    def check() -> None:
        if cancelled():
            raise Cancelled("autoclean cancelled")

    check()
    progress(0.02, "reading transcripts")
    read_at = time.time()
    clips = reeltext.load_clips(reel_id)
    shapes = {p.id: reeltext.clip_shape(p) for p in clips}
    t = build_transcript(clips)
    lex = lexicon_pass(t)
    check()

    model_ranges: list[Range] = []
    llm_info: dict[str, Any] = {"used": False, "error": None, "skipped": not use_llm}
    chunks: list[Chunk] = []
    ok_chunks: set[int] = set()
    if use_llm and t.live:
        chunks = make_chunks(t, max_words=max_chunk_words)
        model_ranges, ok_chunks, llm_info = _run_model(chunks, t, progress, cancelled)
        llm_info["skipped"] = False
        # A weak lexicon hit (a repeated word, "ee", "mm") that the model saw and
        # did not confirm is usually deliberate ("görüşürüz, görüşürüz!"): drop
        # it. Strong filler hits (ııı, hmm, um) stay either way.
        def keep(r: Range) -> bool:
            if r.strong:
                return True
            seen = any(chunks[i].lo <= r.start <= chunks[i].hi for i in ok_chunks)
            confirmed = any(m.start <= r.end and r.start <= m.end for m in model_ranges)
            return confirmed or not seen

        lex = [r for r in lex if keep(r)]
    check()

    merged = merge_ranges(model_ranges + lex)
    suggestions = to_suggestions(merged, t)
    clip_stats = flag_over_removal(suggestions, t)

    warnings: list[str] = []
    if not t.live:
        warnings.append("No transcribed words to analyse. Transcribe the clips first.")
    if use_llm and t.live and not llm_info.get("used"):
        reason = llm_info.get("error") or "no answer"
        warnings.append(
            f"Claude was not used ({reason}). Only filler sounds and repeated "
            "words were checked; repeated takes and false starts need Claude."
        )
    elif llm_info.get("chunks_failed"):
        warnings.append(
            f"{llm_info['chunks_failed']} of {llm_info['chunks']} parts failed; "
            "those parts only got the filler/repeat check (what Claude found there "
            "before is kept)."
        )
    for cs in clip_stats:
        if cs["flagged"]:
            warnings.append(
                f"Clip {cs['clip_index'] + 1}: suggestions would remove "
                f"{round(cs['fraction'] * 100)}% of it; they are flagged and not "
                "included in 'apply all'."
            )

    result = {
        "version": RESULT_VERSION,
        "reel_id": reel_id,
        "created_at": time.time(),
        "read_at": read_at,  # the words as they were then (a clip transcribed since is new to it)
        "engine": "claude" if llm_info.get("used") else "lexicon",
        "llm": llm_info,
        "parts": len(chunks),
        "words": len(t.live),
        "clips": clip_stats,
        "warnings": warnings,
        "min_confidence_default": DEFAULT_MIN_CONFIDENCE,
        "suggestions": suggestions,
    }
    check()
    with _LOCK:
        previous = load_result(reel_id) or {}
        # a clip whose words were split or joined (proofread) during the
        # analysis has shifted refs: its new suggestions would hit wrong words
        now = reeltext.load_clips(reel_id)
        changed = {p.id for p in now if p.id in shapes and reeltext.clip_shape(p) != shapes[p.id]}
        if changed:
            suggestions = [s for s in suggestions if s["clip_id"] not in changed]
            warnings.append(
                f"{len(changed)} clip(s) changed during the analysis and were skipped; "
                "run it again."
            )
        order = {p.id: i for i, p in enumerate(now)}
        # Words Claude did not read in this run (a failed part, no Claude at
        # all, a clip that changed meanwhile) keep what Claude said about them
        # before, rejections included; the lexicon pass ran either way, and
        # where it found the same suggestion the new one is listed instead.
        unread = (reeltext.unread_words(t, chunks, ok_chunks) if chunks
                  else reeltext.word_keys(t))
        numbered = reeltext.word_keys(build_transcript(now))
        new_keys = {s["id"] for s in suggestions}
        kept = [
            s for s in previous.get("suggestions", [])
            if s.get("status") in ("suggested", "rejected")
            and "claude" in str(s.get("source", "")).split("+")
            and reeltext.about_unread(s, unread, changed, numbered)
            and _suggestion_id(s["clip_id"], s["kind"], s["words"]) not in new_keys
        ]
        for s in kept:
            s["clip_index"] = order[s["clip_id"]]
        # matched on the words as they are now: proofreading may have moved
        # their refs since (ids are given once and never change)
        rejected = {
            _suggestion_id(s["clip_id"], s["kind"], s["words"]): s["id"]
            for s in previous.get("suggestions", [])
            if s.get("status") == "rejected" and s.get("clip_id") and s.get("words")
        }
        # likewise what the user applied and then undid: found again, it stays undone
        undone = {
            _suggestion_id(s["clip_id"], s["kind"], s["words"])
            for s in previous.get("suggestions", [])
            if s.get("undone") and s.get("clip_id") and s.get("words")
        }
        for s in suggestions:
            if s["id"] in undone:
                s["undone"] = True
            if s["id"] in rejected:
                s["id"], s["status"] = rejected[s["id"]], "rejected"
        carried = _carry_applied(previous, now)
        # an old id whose refs have moved since: a new suggestion never takes it
        rejected_again = [s for s in suggestions if s["status"] == "rejected"]
        reeltext.unique_ids(
            [s for s in suggestions if s["status"] != "rejected"],
            {s["id"] for s in carried + kept + rejected_again},
            lambda s: _suggestion_id(s["id"], s["kind"], s["words"]),
        )
        result["suggestions"] = sorted(
            carried + kept + suggestions,
            key=lambda s: (s["clip_index"], s["start"], -s["end"]),
        )
        save_result(reel_id, result)
    progress(1.0, f"{len(suggestions)} suggestions")
    return {
        "suggestions": len(suggestions),
        "kept": len(kept),
        "applied_before": len(carried),
        "engine": result["engine"],
        "warnings": warnings,
    }


def _carry_applied(previous: dict, clips: list[Project]) -> list[dict]:
    """Applied suggestions of the previous result stay listed (and revertable)
    while all their words still exist unchanged and are still removed; the
    others are dropped silently."""
    projects = {p.id: p for p in clips}
    order = {p.id: i for i, p in enumerate(clips)}
    out: list[dict] = []
    for s in previous.get("suggestions", []):
        if s.get("status") != "applied" or s.get("clip_id") not in projects:
            continue
        words = _resolve_words(projects[s["clip_id"]], s)
        if words is None or not all(w.removed for w in words):
            continue
        s["clip_index"] = order[s["clip_id"]]
        out.append(s)
    return out


def make_work(
    reel_id: str,
    use_llm: bool = True,
    auto_apply: bool = False,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
):
    """A `jobs.run` work function: (progress, is_cancelled) -> summary. With
    `auto_apply`, every unflagged suggestion at or above `min_confidence` is
    applied right after the analysis (the rules of apply "all"), except those
    the user applied and undid before."""

    def work(progress: ProgressFn, is_cancelled: Callable[[], bool]) -> dict:
        summary = analyze_reel(
            reel_id, use_llm=use_llm, progress=progress, is_cancelled=is_cancelled
        )
        if auto_apply:
            out = apply_suggestions(reel_id, "all", min_confidence, automatic=True)
            summary["applied"] = len(out["applied"])
            progress(
                1.0, f"{summary['suggestions']} suggestions, {summary['applied']} applied"
            )
        return summary

    return work


# ---- apply / reject / revert ------------------------------------------------------------------------


_STALE = "transcript changed since the analysis"


def _resolve_words(project: Project, s: dict) -> list[Word] | None:
    """The suggestion's words in the clip, or None when any of them no longer
    exists or no longer reads as the word it was at analysis time. Texts are
    compared after `normalize` (case and edge punctuation ignored): a comma or
    a capital letter added by proofreading or by hand is still the same word,
    and removing it is still right."""
    segs = {seg.id: seg for seg in project.segments}
    texts = s.get("word_texts") or [None] * len(s["words"])
    out: list[Word] = []
    for (seg_id, wi), txt in zip(s["words"], texts):
        seg = segs.get(seg_id)
        if seg is None or not (0 <= wi < len(seg.words)):
            return None
        if txt is not None and normalize(seg.words[wi].text) != normalize(txt):
            return None
        out.append(seg.words[wi])
    return out if len(out) == len(s["words"]) else None


# ---- following text corrections (proofread) --------------------------------------------------

_REF_KEYS = ("words", "changed_words")


def blocks_edit(result: dict | None, edit: WordEdit) -> bool:
    """True when changing the number of words in `edit` would leave a stored
    suggestion covering only part of them (proofread then refuses the split
    or join: the suggestion could no longer say which part it meant)."""
    if not result or edit.delta == 0:
        return False
    return reeltext.covers_part(result.get("suggestions", []), edit, _REF_KEYS)


def follow_edit(result: dict | None, edit: WordEdit) -> bool:
    """Keep the stored suggestions on the same words after proofread changed
    word texts or split/joined words (see `reeltext.follow_edit`): refs move
    with the words and word_texts take the new texts (so the stale check
    stays meaningful after a spelling fix). Ids do not change. Returns True
    when anything changed."""
    if not result:
        return False
    changed = reeltext.follow_edit(result.get("suggestions", []), edit, keys=_REF_KEYS)
    for s in changed:
        s["text"] = " ".join((t or "").strip() for t in s.get("word_texts") or [])
    return bool(changed)


def _select(suggestions: list[dict], ids: list[str] | str, min_confidence: float,
            skip_undone: bool = False) -> tuple[list[dict], list[str]]:
    if ids == "all":
        chosen = [
            s for s in suggestions
            if s.get("status") == "suggested"
            and float(s.get("confidence", 0)) >= min_confidence
            and not s.get("flagged")
            and not (skip_undone and s.get("undone"))
        ]
        return chosen, []
    wanted = list(dict.fromkeys(ids))
    by_id = {s["id"]: s for s in suggestions}
    return [by_id[i] for i in wanted if i in by_id], [i for i in wanted if i not in by_id]


def apply_suggestions(
    reel_id: str, ids: list[str] | str, min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    automatic: bool = False,
) -> dict:
    """Mark the chosen suggestions' words `removed` (added to the existing
    removed set; nothing is ever un-removed), save the clips and mark the
    suggestions applied. `ids="all"` takes every still-suggested, unflagged
    suggestion with confidence ≥ min_confidence. With `automatic` (nobody
    asked for this particular application: it follows an analysis by itself)
    "all" leaves out what the user applied and then undid
    (`revert_suggestions`): their decision stands. A suggestion whose words no
    longer match the transcript (re-transcribed, edited) is skipped."""
    with _LOCK:
        result = load_result(reel_id)
        if result is None:
            raise KeyError("no autoclean result for this reel")
        reel = storage.load_reel(reel_id)
        chosen, unknown = _select(result.get("suggestions", []), ids, min_confidence, skip_undone=automatic)
        applied: list[str] = []
        skipped: list[dict] = [
            {"id": s["id"], "reason": "already applied"}
            for s in chosen
            if s.get("status") == "applied"
        ]
        chosen = [s for s in chosen if s.get("status") != "applied"]
        by_clip: dict[str, list[dict]] = {}
        for s in chosen:
            by_clip.setdefault(s["clip_id"], []).append(s)
        for clip_id, group in by_clip.items():
            project = storage.load_project(clip_id)
            if project is None or (reel is not None and clip_id not in reel.clip_ids):
                skipped += [{"id": s["id"], "reason": "clip is no longer in the reel"} for s in group]
                continue
            changed = False
            for s in group:
                targets = _resolve_words(project, s)
                if targets is None:
                    skipped.append({"id": s["id"], "reason": _STALE})
                    continue
                # record exactly the words this suggestion flipped, for revert
                flipped: list[list[int]] = []
                for ref, w in zip(s["words"], targets):
                    if not w.removed:
                        w.removed = True
                        flipped.append(list(ref))
                changed |= bool(flipped)
                s["status"] = "applied"
                s["applied_at"] = time.time()
                s["changed_words"] = flipped
                s.pop("undone", None)
                applied.append(s["id"])
            if changed:
                storage.save_project(project)
        save_result(reel_id, result)
        return {"applied": applied, "skipped": skipped, "unknown": unknown}


def revert_suggestions(reel_id: str, ids: list[str] | str) -> dict:
    """Undo applied suggestions (`"all"`: every applied one): restore exactly
    the words each one flipped, except words another applied suggestion
    still removes (that one takes them over, so reverting it later restores
    them), and set the status back to "suggested", marked `undone`: an
    application nobody asked for (the one a processing run makes after its
    analysis) leaves an undone suggestion alone from then on, also after a new
    analysis finds it again. Applying it on request still works."""
    with _LOCK:
        result = load_result(reel_id)
        if result is None:
            raise KeyError("no autoclean result for this reel")
        reel = storage.load_reel(reel_id)
        suggestions = result.get("suggestions", [])
        if ids == "all":
            chosen = [s for s in suggestions if s.get("status") == "applied"]
            unknown: list[str] = []
        else:
            chosen, unknown = _select(suggestions, ids, 0.0)
        skipped = [
            {"id": s["id"], "reason": "not applied"}
            for s in chosen
            if s.get("status") != "applied"
        ]
        chosen = [s for s in chosen if s.get("status") == "applied"]
        reverting = {s["id"] for s in chosen}
        keepers = [
            s for s in suggestions
            if s.get("status") == "applied" and s["id"] not in reverting
        ]
        reverted: list[str] = []
        by_clip: dict[str, list[dict]] = {}
        for s in chosen:
            by_clip.setdefault(s["clip_id"], []).append(s)
        for clip_id, group in by_clip.items():
            project = storage.load_project(clip_id)
            if project is None or (reel is not None and clip_id not in reel.clip_ids):
                skipped += [{"id": s["id"], "reason": "clip is no longer in the reel"} for s in group]
                continue
            changed = False
            for s in group:
                words = _resolve_words(project, s)
                if words is None:
                    skipped.append({"id": s["id"], "reason": _STALE})
                    continue
                by_ref = {tuple(ref): w for ref, w in zip(s["words"], words)}
                for ref in s.get("changed_words", []):
                    w = by_ref.get(tuple(ref))
                    if w is None:
                        continue
                    holder = next(
                        (k for k in keepers if k["clip_id"] == clip_id and list(ref) in k["words"]),
                        None,
                    )
                    if holder is not None:
                        holder.setdefault("changed_words", []).append(list(ref))
                    elif w.removed:
                        w.removed = False
                        changed = True
                s["status"] = "suggested"
                s["undone"] = True
                s.pop("changed_words", None)
                s.pop("applied_at", None)
                reverted.append(s["id"])
            if changed:
                storage.save_project(project)
        save_result(reel_id, result)
        return {"reverted": reverted, "skipped": skipped, "unknown": unknown}


def reject_suggestions(reel_id: str, ids: list[str] | str) -> dict:
    """Mark suggestions rejected (`"all"`: every one still suggested). Applied
    suggestions keep their status: rejecting never restores words."""
    with _LOCK:
        result = load_result(reel_id)
        if result is None:
            raise KeyError("no autoclean result for this reel")
        if ids == "all":
            chosen = [s for s in result.get("suggestions", []) if s.get("status") == "suggested"]
            unknown: list[str] = []
        else:
            chosen, unknown = _select(result.get("suggestions", []), ids, 0.0)
        rejected = []
        for s in chosen:
            if s.get("status") != "applied":
                s["status"] = "rejected"
                rejected.append(s["id"])
        save_result(reel_id, result)
        return {"rejected": rejected, "unknown": unknown}
